//! サンプラ: MeanFlow(`meanflow.py::sample_euler_meanflow`)と RF + CFG(`rf.py::sample_euler_rf_cfg`)、
//! PDD の蒸留版(DeNA のモデルカードの `sample_pdd`)、
//! 潜在の後処理(`unpatchify_latent`、`find_flattening_point`)。

use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use rand::{Rng, SeedableRng, rngs::StdRng};
use rand_distr::StandardNormal;

use crate::dit::{Conditions, Dit, Prepared};

/// 標準正規の初期ノイズ `[batch, seq_len, dim]`(自前 RNG。PyTorch の乱数列とは一致しない)
pub fn initial_noise(batch: usize, seq_len: usize, dim: usize, seed: u64, device: &Device) -> Tensor<3> {
    let mut rng = StdRng::seed_from_u64(seed);
    normal(&mut rng, [batch, seq_len, dim], device)
}

fn normal(rng: &mut StdRng, shape: [usize; 3], device: &Device) -> Tensor<3> {
    let n = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| rng.sample::<f32, _>(StandardNormal)).collect();
    Tensor::<3>::from_data(TensorData::new(data, shape.to_vec()), device)
}

/// `torch.linspace(1, 0, steps + 1)`(fp32、torch と同じく前半は始点から、後半は終点から数える)
pub fn meanflow_schedule(steps: usize) -> Vec<f32> {
    let n = steps + 1;
    let (start, end) = (1.0f32, 0.0f32);
    let step = (end - start) / steps as f32;
    (0..n)
        .map(|i| if i < n / 2 { start + step * i as f32 } else { end - step * (n - 1 - i) as f32 })
        .collect()
}

/// Euler サンプラ(時刻 1 → 0、`x += v * (next - t)`)。
///
/// `noise` が `Some` ならそれを初期値に使う(`[B, seq_len, dim]`)。`None` なら `seed` の RNG で生成する。
/// 戻り値はパッチ化された潜在 `[B, seq_len, latent_dim * latent_patch_size]`。
pub fn sample_euler_meanflow(
    dit: &Dit,
    cond: &Conditions,
    seq_len: usize,
    steps: usize,
    noise: Option<Tensor<3>>,
    seed: u64,
) -> Result<Tensor<3>> {
    sample_euler_meanflow_padded(dit, cond, seq_len, seq_len, steps, noise, seed)
}

/// [`sample_euler_meanflow`] を、系列を `padded_len` に零詰めして実行する版。有効なのは先頭 `seq_len` 位置で、
/// パディング位置は自己注意から除外されるので、有効位置の結果は零詰め無しと同じ。戻り値は `[B, padded_len, dim]`。
pub fn sample_euler_meanflow_padded(
    dit: &Dit,
    cond: &Conditions,
    seq_len: usize,
    padded_len: usize,
    steps: usize,
    noise: Option<Tensor<3>>,
    seed: u64,
) -> Result<Tensor<3>> {
    ensure!(steps > 0, "MeanFlow steps must be positive");
    ensure!(padded_len >= seq_len, "padded_len < seq_len");
    let batch = cond.batch();
    let dim = dit.cfg.patched_latent_dim();
    let dev = dit.device();
    let mut x = match noise {
        Some(n) => {
            ensure!(n.dims() == [batch, seq_len, dim], "noise shape {:?} != {:?}", n.dims(), [batch, seq_len, dim]);
            n
        }
        None => initial_noise(batch, seq_len, dim, seed, dev),
    };
    if padded_len > seq_len {
        x = Tensor::cat(vec![x, Tensor::<3>::zeros([batch, padded_len - seq_len, dim], dev)], 1);
    }
    let prepared = dit.prepare(cond, padded_len, seq_len)?;
    let sched = meanflow_schedule(steps);
    let dts: Vec<f32> = (0..steps).map(|i| sched[i] - sched[i + 1]).collect();
    let mods = dit.modulations(&sched[..steps], Some(&dts))?;
    for i in 0..steps {
        let (t, next) = (sched[i], sched[i + 1]);
        let v = dit.forward_step(x.clone(), &mods, i, &prepared)?;
        x = x.add(v.mul_scalar(next - t));
    }
    Ok(x)
}

/// PDD の時刻の列(DeNA のモデルカードの `pdd_schedule`)。学習で使った cosine 配分で、ノイズ(t=1)から音声(t=0)へ進む:
/// `cos(πk/256)`(k = 0..=128、f64 で計算して f32 に。両端は 1 と 0 ちょうど)を `128 / steps` おきに取る
pub fn pdd_schedule(steps: usize) -> Result<Vec<f32>> {
    ensure!(steps > 0 && 128 % steps == 0, "PDD steps must divide 128, got {steps}");
    let grid: Vec<f32> = (0..=128)
        .map(|k| match k {
            0 => 1.0,
            128 => 0.0,
            _ => (k as f64 * std::f64::consts::PI / 256.0).cos() as f32,
        })
        .collect();
    Ok(grid.into_iter().step_by(128 / steps).collect())
}

/// PDD の Euler サンプラ(モデルカードの `sample_pdd`)。誘導は重みに蒸留済みなので、各ステップは条件付きの
/// 順伝播 1 回で、出力に並んだ速度のうちそのステップの head を使う(`x += v_i * (t_{i+1} - t_i)`)。
/// ステップ数はチェックポイントで決まる([`Dit::pdd_steps`])。系列の零詰めは [`sample_euler_meanflow_padded`] と同じ。
pub fn sample_euler_pdd_padded(dit: &Dit, cond: &Conditions, seq_len: usize, padded_len: usize, noise: Option<Tensor<3>>, seed: u64) -> Result<Tensor<3>> {
    let steps = dit.pdd_steps().context("sample_euler_pdd needs a PDD-distilled checkpoint")?;
    ensure!(padded_len >= seq_len, "padded_len < seq_len");
    let batch = cond.batch();
    let dim = dit.cfg.patched_latent_dim();
    let dev = dit.device();
    let mut x = match noise {
        Some(n) => {
            ensure!(n.dims() == [batch, seq_len, dim], "noise shape {:?} != {:?}", n.dims(), [batch, seq_len, dim]);
            n
        }
        None => initial_noise(batch, seq_len, dim, seed, dev),
    };
    if padded_len > seq_len {
        x = Tensor::cat(vec![x, Tensor::<3>::zeros([batch, padded_len - seq_len, dim], dev)], 1);
    }
    let prepared = dit.prepare(cond, padded_len, seq_len)?;
    let sched = pdd_schedule(steps)?;
    let mods = dit.modulations(&sched[..steps], None)?;
    for i in 0..steps {
        let v = dit.forward_step(x.clone(), &mods, i, &prepared)?.reshape([batch, padded_len, steps, dim]).narrow(2, i, 1).reshape([batch, padded_len, dim]);
        x = x.add(v.mul_scalar(sched[i + 1] - sched[i]));
    }
    Ok(x)
}

/// CFG のかけ方(原典の `cfg_guidance_mode`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CfgGuidanceMode {
    /// 条件ごとに外した版を同じバッチで計算して足し合わせる(既定。1 ステップの計算量は 1 + 有効な CFG の数)
    Independent,
    /// 全部外した 1 本との差(有効な倍率がすべて同じであること)
    Joint,
    /// ステップごとに 1 つの条件を順番に外す
    Alternating,
}

impl CfgGuidanceMode {
    pub const NAMES: [&str; 3] = ["independent", "joint", "alternating"];

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "independent" => Some(Self::Independent),
            "joint" => Some(Self::Joint),
            "alternating" => Some(Self::Alternating),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Independent => "independent",
            Self::Joint => "joint",
            Self::Alternating => "alternating",
        }
    }
}

/// 話者条件を「外した」ときの中身(原典の `speaker_uncond_mode`)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeakerUncondMode {
    /// 全無効マスク(既定)
    Mask,
    /// 話者状態と同じ標準偏差のノイズ(マスクは全有効)
    Noise,
}

impl SpeakerUncondMode {
    pub const NAMES: [&str; 2] = ["mask", "noise"];

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mask" => Some(Self::Mask),
            "noise" => Some(Self::Noise),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Mask => "mask",
            Self::Noise => "noise",
        }
    }
}

/// RF の時刻の刻み方(原典の `t_schedule_mode` と `sway_coeff`)
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TSchedule {
    Linear,
    /// F5-TTS の Sway Sampling。係数が負だとノイズ側(序盤)を細かく刻む
    Sway(f32),
}

/// 話者 K/V の強調(原典の `speaker_kv_scale` / `speaker_kv_max_layers` / `speaker_kv_min_t`)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpeakerKvScale {
    pub scale: f32,
    /// 先頭から何層に掛けるか(None = 全層)
    pub max_layers: Option<usize>,
    /// 時刻がこれを下回ったら強調をやめる
    pub min_t: f32,
}

/// RF サンプラの指定(原典 `sample_euler_rf_cfg` の引数。倍率は `resolve_cfg_scales` で整理済みのもの)
#[derive(Debug, Clone, PartialEq)]
pub struct RfOptions {
    pub steps: usize,
    pub cfg_scale_text: f32,
    pub cfg_scale_caption: f32,
    pub cfg_scale_speaker: f32,
    pub mode: CfgGuidanceMode,
    /// CFG をかける時刻の範囲(両端を含む)
    pub cfg_min_t: f64,
    pub cfg_max_t: f64,
    pub truncation_factor: Option<f32>,
    /// Temporal score rescaling の (k, sigma)
    pub rescale: Option<(f32, f32)>,
    pub speaker_kv: Option<SpeakerKvScale>,
    pub speaker_uncond: SpeakerUncondMode,
    pub schedule: TSchedule,
}

impl Default for RfOptions {
    fn default() -> Self {
        Self {
            steps: 40,
            cfg_scale_text: 3.0,
            cfg_scale_caption: 3.0,
            cfg_scale_speaker: 5.0,
            mode: CfgGuidanceMode::Independent,
            cfg_min_t: 0.5,
            cfg_max_t: 1.0,
            truncation_factor: None,
            rescale: None,
            speaker_kv: None,
            speaker_uncond: SpeakerUncondMode::Mask,
            schedule: TSchedule::Linear,
        }
    }
}

/// `torch.linspace(start, end, steps + 1)`(fp32、torch と同じく前半は始点から、後半は終点から数える)
fn linspace(start: f32, end: f32, steps: usize) -> Vec<f32> {
    let n = steps + 1;
    let step = (end - start) / steps as f32;
    (0..n).map(|i| if i < n / 2 { start + step * i as f32 } else { end - step * (n - 1 - i) as f32 }).collect()
}

/// RF の時刻列(1 → 0 に向かって狭義単調減少。`init_scale` = 0.999)
pub fn rf_schedule(steps: usize, schedule: TSchedule) -> Result<Vec<f32>> {
    ensure!(steps > 0, "num_steps must be > 0");
    let mut u = linspace(0.0, 1.0, steps);
    if let TSchedule::Sway(c) = schedule {
        ensure!(c.is_finite(), "sway_coeff must be finite, got {c}");
        for x in &mut u {
            *x = (*x + c * ((0.5 * std::f32::consts::PI * *x).cos() + *x - 1.0)).clamp(0.0, 1.0);
        }
    }
    let t: Vec<f32> = u.iter().map(|&x| (1.0 - x) * 0.999).collect();
    ensure!(t.windows(2).all(|w| w[0] > w[1]), "t_schedule must be strictly decreasing; adjust num_steps or sway_coeff.");
    Ok(t)
}

/// Temporal score rescaling(https://arxiv.org/pdf/2510.01184、原典 `temporal_score_rescale`)
fn temporal_score_rescale(v: Tensor<3>, x: &Tensor<3>, t: f32, k: f32, sigma: f32) -> Tensor<3> {
    let t = f64::from(t);
    if t >= 1.0 {
        return v;
    }
    let omt = 1.0 - t;
    let snr = (omt * omt) / (t * t);
    let s2 = f64::from(sigma) * f64::from(sigma);
    let ratio = (snr * s2 + 1.0) / (snr * s2 / f64::from(k) + 1.0);
    v.mul_scalar(omt as f32).add(x.clone()).mul_scalar(ratio as f32).sub(x.clone()).div_scalar(omt as f32)
}

/// 外す条件
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Guided {
    Text,
    Speaker,
    Caption,
}

/// 条件を外した版(text と caption は 0 + 全無効、話者は `speaker_uncond` に従う)
fn drop_condition(cond: &Conditions, which: &[Guided], speaker_uncond: &Option<(Tensor<3>, Tensor<2>)>) -> Conditions {
    let zeros3 = |t: &Tensor<3>| t.zeros_like();
    let zeros2 = |t: &Tensor<2>| t.zeros_like();
    let (mut ts, mut tm) = (cond.text_state.clone(), cond.text_mask.clone());
    let (mut ss, mut sm) = (cond.speaker_state.clone(), cond.speaker_mask.clone());
    let (mut cs, mut cm) = (cond.caption_state.clone(), cond.caption_mask.clone());
    for w in which {
        match w {
            Guided::Text => (ts, tm) = (zeros3(&ts), zeros2(&tm)),
            Guided::Speaker => {
                if let Some((s, m)) = speaker_uncond {
                    (ss, sm) = (Some(s.clone()), Some(m.clone()));
                }
            }
            Guided::Caption => {
                cs = cs.as_ref().map(zeros3);
                cm = cm.as_ref().map(zeros2);
            }
        }
    }
    Conditions { text_state: ts, text_mask: tm, speaker_state: ss, speaker_mask: sm, caption_state: cs, caption_mask: cm, ..cond.clone() }
}

/// 条件をバッチ方向に連結する(各条件の有無と系列長はすべて同じであること。直前の音声は位置も同じ)
pub(crate) fn cat_conditions(cs: &[Conditions]) -> Conditions {
    let cat3 = |f: &dyn Fn(&Conditions) -> Option<Tensor<3>>| cs.iter().map(f).collect::<Option<Vec<_>>>().map(|v| Tensor::cat(v, 0));
    let cat2 = |f: &dyn Fn(&Conditions) -> Option<Tensor<2>>| cs.iter().map(f).collect::<Option<Vec<_>>>().map(|v| Tensor::cat(v, 0));
    let prefix = cs[0].prefix.as_ref().map(|p| crate::dit::PrefixCondition {
        state: Tensor::cat(cs.iter().filter_map(|c| c.prefix.as_ref().map(|p| p.state.clone())).collect(), 0),
        mask: Tensor::cat(cs.iter().filter_map(|c| c.prefix.as_ref().map(|p| p.mask.clone())).collect(), 0),
        positions: p.positions.clone(),
        frames: p.frames,
    });
    Conditions {
        text_state: Tensor::cat(cs.iter().map(|c| c.text_state.clone()).collect(), 0),
        text_mask: Tensor::cat(cs.iter().map(|c| c.text_mask.clone()).collect(), 0),
        speaker_state: cat3(&|c| c.speaker_state.clone()),
        speaker_mask: cat2(&|c| c.speaker_mask.clone()),
        caption_state: cat3(&|c| c.caption_state.clone()),
        caption_mask: cat2(&|c| c.caption_mask.clone()),
        style_state: cat3(&|c| c.style_state.clone()),
        style_mask: cat2(&|c| c.style_mask.clone()),
        prefix,
    }
}

/// 話者状態の標本標準偏差(`torch.std`、不偏)
fn std_all(t: &Tensor<3>) -> Result<f32> {
    let v: Vec<f32> = t
        .clone()
        .try_into_data()
        .map_err(|e| anyhow::anyhow!("GPU からの読み戻しに失敗しました: {e:?}"))?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("{e:?}"))?;
    let n = v.len() as f64;
    if n < 2.0 {
        return Ok(0.0);
    }
    let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
    let var = v.iter().map(|&x| (f64::from(x) - mean).powi(2)).sum::<f64>() / (n - 1.0);
    Ok(var.sqrt() as f32)
}

/// RF + CFG のオイラーサンプラ(原典 `sample_euler_rf_cfg`)。系列を `padded_len` に零詰めして実行する
/// (パディング位置は自己注意から除外されるので、有効な先頭 `seq_len` 位置の結果は零詰め無しと同じ)。
///
/// `cond` は条件ありの状態。話者・キャプションが None ならその条件は使わず、CFG も掛けない。
/// `noise` が `Some` なら初期ノイズに使う(`truncation_factor` を掛ける前の標準正規)。戻り値は `[B, padded_len, dim]`。
#[allow(clippy::too_many_arguments)]
pub fn sample_euler_rf_cfg_padded(
    dit: &Dit,
    cond: &Conditions,
    seq_len: usize,
    padded_len: usize,
    opts: &RfOptions,
    noise: Option<Tensor<3>>,
    seed: u64,
) -> Result<Tensor<3>> {
    ensure!(!dit.is_meanflow(), "sample_euler_rf_cfg needs an RF checkpoint (this one is MeanFlow)");
    ensure!(dit.pdd_steps().is_none(), "sample_euler_rf_cfg needs an RF checkpoint (this one is PDD-distilled)");
    ensure!(padded_len >= seq_len, "padded_len < seq_len");
    let batch = cond.batch();
    let dim = dit.cfg.patched_latent_dim();
    let dev = dit.device().clone();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = match noise {
        Some(n) => {
            ensure!(n.dims() == [batch, seq_len, dim], "noise shape {:?} != {:?}", n.dims(), [batch, seq_len, dim]);
            // 乱数列は注入しないときと同じ位置から続ける(話者のノイズ用)
            let _ = normal(&mut rng, [batch, seq_len, dim], &dev);
            n
        }
        None => normal(&mut rng, [batch, seq_len, dim], &dev),
    };
    if let Some(f) = opts.truncation_factor {
        x = x.mul_scalar(f);
    }
    if padded_len > seq_len {
        x = Tensor::cat(vec![x, Tensor::<3>::zeros([batch, padded_len - seq_len, dim], &dev)], 1);
    }
    let sched = rf_schedule(opts.steps, opts.schedule)?;

    // 話者条件を外した版
    let speaker_uncond = match (&cond.speaker_state, &cond.speaker_mask) {
        (Some(s), Some(m)) => Some(match opts.speaker_uncond {
            SpeakerUncondMode::Mask => (s.zeros_like(), m.zeros_like()),
            SpeakerUncondMode::Noise => {
                let std = std_all(s)?.max(1e-6);
                (normal(&mut rng, s.dims(), &dev).mul_scalar(std), m.ones_like())
            }
        }),
        _ => None,
    };

    // 有効な CFG(原典と同じ順: text, speaker, caption)
    let mut guided: Vec<(Guided, f32)> = Vec::new();
    if opts.cfg_scale_text > 0.0 {
        guided.push((Guided::Text, opts.cfg_scale_text));
    }
    if opts.cfg_scale_speaker > 0.0 && speaker_uncond.is_some() {
        guided.push((Guided::Speaker, opts.cfg_scale_speaker));
    }
    if opts.cfg_scale_caption > 0.0 && cond.caption_state.is_some() {
        guided.push((Guided::Caption, opts.cfg_scale_caption));
    }
    if opts.mode == CfgGuidanceMode::Joint && guided.len() > 1 {
        let (lo, hi) = guided.iter().fold((f32::MAX, f32::MIN), |(lo, hi), &(_, s)| (lo.min(s), hi.max(s)));
        if hi - lo > 1e-6 {
            bail!("cfg_guidance_mode='joint' expects equal enabled guidance scales; set matching text/speaker/caption scales or use cfg_scale.");
        }
    }

    let prep = |c: &Conditions| -> Result<Prepared> {
        let mut p = dit.prepare(c, padded_len, seq_len)?;
        if let Some(kv) = &opts.speaker_kv {
            p.kv.scale_speaker(kv.scale, kv.max_layers);
        }
        Ok(p)
    };
    let mut cond_p = prep(cond)?;
    // CFG 用。independent と joint は、原典と同じく条件ありと外した版(independent は外す条件ごと、joint は全部外した
    // 1 本)を 1 バッチにまとめて 1 回の forward にする(各サンプルは独立に計算されるので、別々に回すのと同じ結果)。
    // alternating はステップごとに外す条件が替わるので、外した版を条件ごとに持って 2 回に分けて回す。
    let mut guided_p: Vec<Prepared> = Vec::new();
    let mut batched_p: Option<Prepared> = None;
    if !guided.is_empty() {
        match opts.mode {
            CfgGuidanceMode::Independent => {
                let mut passes = vec![cond.clone()];
                passes.extend(guided.iter().map(|(g, _)| drop_condition(cond, &[*g], &speaker_uncond)));
                batched_p = Some(prep(&cat_conditions(&passes))?);
            }
            CfgGuidanceMode::Joint => {
                let all: Vec<Guided> = guided.iter().map(|(g, _)| *g).collect();
                batched_p = Some(prep(&cat_conditions(&[cond.clone(), drop_condition(cond, &all, &speaker_uncond)]))?);
            }
            CfgGuidanceMode::Alternating => {
                for (g, _) in &guided {
                    guided_p.push(prep(&drop_condition(cond, &[*g], &speaker_uncond))?);
                }
            }
        }
    }
    let mut speaker_kv_active = opts.speaker_kv.is_some();
    // 時刻だけで決まる adaLN の変調は全ステップ分をまとめて作る(CFG の各パスでも共有)
    let mods = dit.modulations(&sched[..opts.steps], None)?;

    // IRODORI_TRACE: ステップごとの時間(読み戻して実行を完了させるので、計測時だけ)
    let trace = std::env::var_os("IRODORI_TRACE").is_some();
    for i in 0..opts.steps {
        let (t, next) = (sched[i], sched[i + 1]);
        let use_cfg = !guided.is_empty() && (opts.cfg_min_t..=opts.cfg_max_t).contains(&f64::from(t));
        let t_step = std::time::Instant::now();
        let mut v = if !use_cfg {
            dit.forward_step(x.clone(), &mods, i, &cond_p)?
        } else {
            match (opts.mode, &batched_p) {
                (CfgGuidanceMode::Independent, Some(bp)) => {
                    let v_all = dit.forward_step(Tensor::cat(vec![x.clone(); guided.len() + 1], 0), &mods, i, bp)?;
                    let v_cond = v_all.clone().narrow(0, 0, batch);
                    let mut v = v_cond.clone();
                    for (g, (_, scale)) in guided.iter().enumerate() {
                        let v_g = v_all.clone().narrow(0, (g + 1) * batch, batch);
                        v = v.add(v_cond.clone().sub(v_g).mul_scalar(*scale));
                    }
                    v
                }
                (CfgGuidanceMode::Joint, Some(bp)) => {
                    let v_all = dit.forward_step(Tensor::cat(vec![x.clone(); 2], 0), &mods, i, bp)?;
                    let v_cond = v_all.clone().narrow(0, 0, batch);
                    let v_uncond = v_all.narrow(0, batch, batch);
                    v_cond.clone().add(v_cond.sub(v_uncond).mul_scalar(guided[0].1))
                }
                (CfgGuidanceMode::Independent | CfgGuidanceMode::Joint, None) => unreachable!("CFG batch is prepared when guidance is enabled"),
                (CfgGuidanceMode::Alternating, _) => {
                    let k = i % guided.len();
                    let v_cond = dit.forward_step(x.clone(), &mods, i, &cond_p)?;
                    let v_uncond = dit.forward_step(x.clone(), &mods, i, &guided_p[k])?;
                    v_cond.clone().add(v_cond.sub(v_uncond).mul_scalar(guided[k].1))
                }
            }
        };
        if let Some((k, sigma)) = opts.rescale {
            v = temporal_score_rescale(v, &x, t, k, sigma);
        }
        if let Some(kv) = opts.speaker_kv.filter(|_| speaker_kv_active)
            && next < kv.min_t
            && t >= kv.min_t
        {
            let inv = 1.0 / kv.scale;
            cond_p.kv.scale_speaker(inv, kv.max_layers);
            for p in guided_p.iter_mut().chain(batched_p.as_mut()) {
                p.kv.scale_speaker(inv, kv.max_layers);
            }
            speaker_kv_active = false;
        }
        x = x.add(v.mul_scalar(next - t));
        if trace {
            let _ = x.clone().slice([0..1, 0..1, 0..1]).into_data();
            eprintln!("[irodori]   rf step {i}: {:.1}ms (cfg {use_cfg})", t_step.elapsed().as_secs_f64() * 1000.0);
        }
    }
    Ok(x)
}

/// v5 の RF サンプラの指定(原典 `CfgGuidance` と `sample_euler_rf_cfg` の引数)。
///
/// 条件は `min_t <= t <= max_t` の間だけ CFG を掛ける(t = 1 がノイズ)。効きの弱い条件(声・話し方の caption、タグ)は
/// 始まりが遅い専用の `min_t_*` を持つ。タグはテキストの一部で、テキストの CFG `scale_text * (全部 − なし)` を
/// 言葉 `(タグなし − なし)` とタグ `(全部 − タグなし)` に分け、タグの分に `scale_tag` を自分の区間で掛ける。
#[derive(Debug, Clone, PartialEq)]
pub struct GuidedRfOptions {
    pub steps: usize,
    pub scale_text: f32,
    pub scale_speaker: f32,
    pub scale_voice: f32,
    pub scale_style: f32,
    pub scale_tag: f32,
    pub min_t: f64,
    pub max_t: f64,
    pub min_t_voice: f64,
    pub min_t_style: f64,
    pub min_t_tag: f64,
    /// `Independent` か `Alternating`(v5 に joint は無い)
    pub mode: CfgGuidanceMode,
    pub truncation_factor: Option<f32>,
    /// Temporal score rescaling の (k, sigma)
    pub rescale: Option<(f32, f32)>,
    pub speaker_kv: Option<SpeakerKvScale>,
    pub speaker_uncond: SpeakerUncondMode,
    pub schedule: TSchedule,
}

impl Default for GuidedRfOptions {
    fn default() -> Self {
        Self {
            steps: 40,
            scale_text: 3.0,
            scale_speaker: 5.0,
            scale_voice: 3.0,
            scale_style: 5.0,
            scale_tag: 5.0,
            min_t: 0.5,
            max_t: 1.0,
            min_t_voice: 0.7,
            min_t_style: 0.7,
            min_t_tag: 0.7,
            mode: CfgGuidanceMode::Independent,
            truncation_factor: None,
            rescale: None,
            speaker_kv: None,
            speaker_uncond: SpeakerUncondMode::Mask,
            schedule: TSchedule::Linear,
        }
    }
}

impl GuidedRfOptions {
    /// タグ専用の枝(タグを外したテキスト)が要るか(原典 `CfgGuidance.needs_tag_branch`): タグの倍率がテキストと違うか、
    /// タグの区間がテキストより遅く始まるとき。そうでなければタグはテキストの CFG にそのまま従う。
    pub fn needs_tag_branch(&self) -> bool {
        let text = self.scale_text.max(0.0);
        self.scale_tag != text || (text > 0.0 && self.min_t_tag > self.min_t)
    }
}

/// サンプラの各ステップを覗く関数([`sample_euler_rf_guided_padded`] の `observer`)
pub type StepObserver<'a> = &'a mut dyn FnMut(usize, Tensor<3>) -> Tensor<3>;

/// v5 で CFG を掛ける条件(この順に足し込む)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Branch {
    Text,
    Speaker,
    Voice,
    Style,
    Tag,
}

/// v5 の RF + CFG のオイラーサンプラ(原典 v5 の `sample_euler_rf_cfg`)。系列を `padded_len` に零詰めして実行する。
///
/// `cond` は条件ありの状態(None の条件は使わず、CFG も掛けない)。`untagged` はタグを外したテキストの状態とマスク
/// (`cond.text_state` と同じ形)で、渡すとタグを自分の倍率と区間で導く。independent は、ステップごとに有効な条件の
/// 組(条件あり + 外した版)を 1 バッチにまとめて 1 回の forward にする(区間の外の条件は計算しない)。
/// alternating は有効な条件を 1 ステップに 1 つずつ順番に外す(タグはテキストの番に同乗する)。
///
/// `observer` は各ステップの前に (ステップ番号, その時点の潜在 `[B, seq_len, dim]`) で呼ばれ、返した潜在でそのステップを
/// 進める(最後に、ステップ数と最終の潜在でもう一度呼ぶ)。参照との突き合わせ用: 誤差を増幅する設定でも、ステップごとに
/// 参照の入力を与えれば 1 ステップぶんの一致を確かめられる。
#[allow(clippy::too_many_arguments)]
pub fn sample_euler_rf_guided_padded(
    dit: &Dit,
    cond: &Conditions,
    untagged: Option<(Tensor<3>, Tensor<2>)>,
    seq_len: usize,
    padded_len: usize,
    opts: &GuidedRfOptions,
    noise: Option<Tensor<3>>,
    seed: u64,
    mut observer: Option<StepObserver>,
) -> Result<Tensor<3>> {
    ensure!(!dit.is_meanflow(), "sample_euler_rf_cfg needs an RF checkpoint (this one is MeanFlow)");
    ensure!(dit.pdd_steps().is_none(), "sample_euler_rf_cfg needs an RF checkpoint (this one is PDD-distilled)");
    ensure!(padded_len >= seq_len, "padded_len < seq_len");
    ensure!(opts.mode != CfgGuidanceMode::Joint, "Unsupported cfg_guidance_mode='joint'. Expected one of: independent, alternating.");
    for (name, v) in [("min_t", opts.min_t), ("max_t", opts.max_t), ("min_t_voice", opts.min_t_voice), ("min_t_style", opts.min_t_style), ("min_t_tag", opts.min_t_tag)] {
        ensure!(v.is_finite(), "cfg_{name} must be finite, got {v}");
    }
    let batch = cond.batch();
    let dim = dit.cfg.patched_latent_dim();
    let dev = dit.device().clone();
    let mut rng = StdRng::seed_from_u64(seed);
    let mut x = match noise {
        Some(n) => {
            ensure!(n.dims() == [batch, seq_len, dim], "noise shape {:?} != {:?}", n.dims(), [batch, seq_len, dim]);
            let _ = normal(&mut rng, [batch, seq_len, dim], &dev);
            n
        }
        None => normal(&mut rng, [batch, seq_len, dim], &dev),
    };
    if let Some(f) = opts.truncation_factor {
        x = x.mul_scalar(f);
    }
    if padded_len > seq_len {
        x = Tensor::cat(vec![x, Tensor::<3>::zeros([batch, padded_len - seq_len, dim], &dev)], 1);
    }
    let sched = rf_schedule(opts.steps, opts.schedule)?;
    let times: Vec<f64> = sched[..opts.steps].iter().map(|&t| f64::from(t)).collect();

    // 導く条件と倍率(原典と同じ順: text, speaker, voice, style。倍率が正で、その条件があるものだけ)
    let mut scales: Vec<(Branch, f32)> = Vec::new();
    if opts.scale_text > 0.0 {
        scales.push((Branch::Text, opts.scale_text));
    }
    if opts.scale_speaker > 0.0 && cond.speaker_state.is_some() {
        scales.push((Branch::Speaker, opts.scale_speaker));
    }
    if opts.scale_voice > 0.0 && cond.caption_state.is_some() {
        scales.push((Branch::Voice, opts.scale_voice));
    }
    if opts.scale_style > 0.0 && cond.style_state.is_some() {
        scales.push((Branch::Style, opts.scale_style));
    }
    // タグの差 (全部 − タグなし) に掛ける係数。text*(全部−なし) + (tag_t − text_t)*(全部−タグなし) で、
    // 言葉とタグを別々の倍率・区間にする
    let text_scale = scales.iter().find(|(b, _)| *b == Branch::Text).map_or(0.0, |(_, s)| *s);
    let tag_start = opts.min_t_tag.max(opts.min_t);
    let tag_coefs: Vec<f32> = times
        .iter()
        .map(|&t| {
            (if tag_start <= t && t <= opts.max_t { opts.scale_tag } else { 0.0 }) - (if opts.min_t <= t && t <= opts.max_t { text_scale } else { 0.0 })
        })
        .collect();
    let untagged = untagged.filter(|_| tag_coefs.iter().any(|&c| c != 0.0));
    if let Some((state, mask)) = &untagged {
        ensure!(
            state.dims() == cond.text_state.dims() && mask.dims() == cond.text_mask.dims(),
            "untagged text shape {:?} != text shape {:?}",
            state.dims(),
            cond.text_state.dims()
        );
        scales.push((Branch::Tag, opts.scale_tag));
    }

    // 条件を外した版(マスクを全無効にする。話者の noise は状態をノイズに替えてマスクはそのまま)
    let speaker_noise = match (&cond.speaker_state, opts.speaker_uncond) {
        (Some(s), SpeakerUncondMode::Noise) => Some(normal(&mut rng, s.dims(), &dev).mul_scalar(std_all(s)?.max(1e-6))),
        _ => None,
    };
    let dropped = |b: Branch| -> Conditions {
        let mut c = cond.clone();
        match b {
            Branch::Text => c.text_mask = c.text_mask.zeros_like(),
            Branch::Speaker => match &speaker_noise {
                Some(n) => c.speaker_state = Some(n.clone()),
                None => c.speaker_mask = c.speaker_mask.map(|m| m.zeros_like()),
            },
            Branch::Voice => c.caption_mask = c.caption_mask.map(|m| m.zeros_like()),
            Branch::Style => c.style_mask = c.style_mask.map(|m| m.zeros_like()),
            Branch::Tag => {
                if let Some((state, mask)) = &untagged {
                    c.text_state = state.clone();
                    c.text_mask = mask.clone();
                }
            }
        }
        c
    };

    // ステップごとに有効な条件(タグは係数が 0 でないとき)
    let active_per_step: Vec<Vec<Branch>> = times
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            scales
                .iter()
                .map(|(b, _)| *b)
                .filter(|b| match b {
                    Branch::Tag => tag_coefs[i] != 0.0,
                    Branch::Voice => opts.min_t_voice <= t && t <= opts.max_t,
                    Branch::Style => opts.min_t_style <= t && t <= opts.max_t,
                    Branch::Text | Branch::Speaker => opts.min_t <= t && t <= opts.max_t,
                })
                .collect()
        })
        .collect();
    let scale_of = |b: Branch, i: usize| -> f32 {
        if b == Branch::Tag { tag_coefs[i] } else { scales.iter().find(|(x, _)| *x == b).map_or(0.0, |(_, s)| *s) }
    };

    let prep = |c: &Conditions| -> Result<Prepared> {
        let mut p = dit.prepare(c, padded_len, seq_len)?;
        if let Some(kv) = &opts.speaker_kv {
            p.kv.scale_speaker(kv.scale, kv.max_layers);
        }
        Ok(p)
    };
    let independent = opts.mode == CfgGuidanceMode::Independent;
    // 条件あり単独は、CFG の無いステップか alternating で使う
    let mut cond_p = if !independent || active_per_step.iter().any(Vec::is_empty) { Some(prep(cond)?) } else { None };
    // independent: 有効な条件の組ごとに 1 つ。alternating: 外す条件ごとに 1 つ
    let mut prepared: std::collections::HashMap<Vec<Branch>, Prepared> = std::collections::HashMap::new();
    if independent {
        for names in &active_per_step {
            if !names.is_empty() && !prepared.contains_key(names) {
                let mut parts = vec![cond.clone()];
                parts.extend(names.iter().map(|b| dropped(*b)));
                prepared.insert(names.clone(), prep(&cat_conditions(&parts))?);
            }
        }
    } else {
        for (b, _) in &scales {
            prepared.insert(vec![*b], prep(&dropped(*b))?);
        }
    }
    // alternating の順番に入る条件(タグがあればテキストの番を必ず作る)
    let has_tag = scales.iter().any(|(b, _)| *b == Branch::Tag);
    let alternating: Vec<Branch> = [Branch::Text, Branch::Speaker, Branch::Voice, Branch::Style]
        .into_iter()
        .filter(|b| scales.iter().any(|(x, _)| x == b) || (*b == Branch::Text && has_tag))
        .collect();

    let mut speaker_kv_active = opts.speaker_kv.is_some();
    let mods = dit.modulations(&sched[..opts.steps], None)?;
    let trace = std::env::var_os("IRODORI_TRACE").is_some();
    for i in 0..opts.steps {
        let (t, next) = (sched[i], sched[i + 1]);
        let active = &active_per_step[i];
        if let Some(f) = observer.as_mut() {
            let valid = f(i, x.clone().narrow(1, 0, seq_len));
            ensure!(valid.dims() == [batch, seq_len, dim], "step observer returned shape {:?}", valid.dims());
            x = if padded_len > seq_len { Tensor::cat(vec![valid, Tensor::<3>::zeros([batch, padded_len - seq_len, dim], &dev)], 1) } else { valid };
        }
        let t_step = std::time::Instant::now();
        let cond_only = |x: &Tensor<3>| -> Result<Tensor<3>> { dit.forward_step(x.clone(), &mods, i, cond_p.as_ref().context("conditioned branch was not prepared")?) };
        let mut v = if active.is_empty() {
            cond_only(&x)?
        } else if independent {
            let pack = prepared.get(active).context("guidance branches were not prepared")?;
            let v_all = dit.forward_step(Tensor::cat(vec![x.clone(); active.len() + 1], 0), &mods, i, pack)?;
            let full = v_all.clone().narrow(0, 0, batch);
            let mut v = full.clone();
            for (g, b) in active.iter().enumerate() {
                let v_drop = v_all.clone().narrow(0, (g + 1) * batch, batch);
                v = v.add(full.clone().sub(v_drop).mul_scalar(scale_of(*b, i)));
            }
            v
        } else {
            let full = cond_only(&x)?;
            let mut v = full.clone();
            let tag_active = active.contains(&Branch::Tag);
            // 区間の外の条件に番を渡さないよう、このステップで有効な条件だけで順番を回す
            let turns: Vec<Branch> = alternating.iter().copied().filter(|b| active.contains(b) || (*b == Branch::Text && tag_active)).collect();
            let turn = turns[i % turns.len()];
            let guide = |b: Branch, v: Tensor<3>| -> Result<Tensor<3>> {
                let p = prepared.get(&vec![b]).context("guidance branch was not prepared")?;
                let v_drop = dit.forward_step(x.clone(), &mods, i, p)?;
                Ok(v.add(full.clone().sub(v_drop).mul_scalar(scale_of(b, i))))
            };
            if active.contains(&turn) {
                v = guide(turn, v)?;
            }
            if turn == Branch::Text && tag_active {
                v = guide(Branch::Tag, v)?;
            }
            v
        };
        if let Some((k, sigma)) = opts.rescale {
            v = temporal_score_rescale(v, &x, t, k, sigma);
        }
        if let Some(kv) = opts.speaker_kv.filter(|_| speaker_kv_active)
            && next < kv.min_t
            && t >= kv.min_t
        {
            let inv = 1.0 / kv.scale;
            for p in prepared.values_mut().chain(cond_p.as_mut()) {
                p.kv.scale_speaker(inv, kv.max_layers);
            }
            speaker_kv_active = false;
        }
        x = x.add(v.mul_scalar(next - t));
        if trace {
            let _ = x.clone().slice([0..1, 0..1, 0..1]).into_data();
            eprintln!("[irodori]   rf step {i}: {:.1}ms (guided {active:?})", t_step.elapsed().as_secs_f64() * 1000.0);
        }
    }
    if let Some(f) = observer.as_mut() {
        f(opts.steps, x.clone().narrow(1, 0, seq_len));
    }
    Ok(x)
}

/// `[B, T_p, D*patch]` → `[B, T_p*patch, D]`
pub fn unpatchify_latent(patched: Tensor<3>, patch_size: usize, latent_dim: usize) -> Tensor<3> {
    if patch_size <= 1 {
        return patched;
    }
    let [b, t, _] = patched.dims();
    patched.reshape([b, t * patch_size, latent_dim])
}

/// 末尾が平坦(ほぼ無音)になる最初のフレーム。`latent` は `[T, D]` の行優先。
/// 戻り値は `[0, T]`(見つからなければ T)。既定値: window 20, std 0.05, mean 0.1。
pub fn find_flattening_point(
    latent: &[f32],
    frames: usize,
    dim: usize,
    window: usize,
    std_threshold: f32,
    mean_threshold: f32,
) -> usize {
    assert_eq!(latent.len(), frames * dim);
    if frames == 0 || window == 0 {
        return frames;
    }
    // 末尾に window 行のゼロを足したものとして扱う
    let at = |r: usize, c: usize| -> f64 { if r < frames { latent[r * dim + c] as f64 } else { 0.0 } };
    let n = (window * dim) as f64;
    for i in 0..frames {
        let mut sum = 0f64;
        for r in i..i + window {
            for c in 0..dim {
                sum += at(r, c);
            }
        }
        let mean = sum / n;
        let mut var = 0f64;
        for r in i..i + window {
            for c in 0..dim {
                let d = at(r, c) - mean;
                var += d * d;
            }
        }
        let std = (var / n).sqrt();
        if std < std_threshold as f64 && mean.abs() < mean_threshold as f64 {
            return i;
        }
    }
    frames
}

/// [`find_flattening_point`] の既定値版
pub fn find_flattening_point_default(latent: &[f32], frames: usize, dim: usize) -> usize {
    find_flattening_point(latent, frames, dim, 20, 0.05, 0.1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pdd_schedule_takes_every_nth_point_of_the_cosine_grid() {
        let c = |k: f64| (k * std::f64::consts::PI / 256.0).cos() as f32;
        assert_eq!(pdd_schedule(4).unwrap(), vec![1.0, c(32.0), c(64.0), c(96.0), 0.0]);
        assert_eq!(pdd_schedule(2).unwrap(), vec![1.0, c(64.0), 0.0]);
        assert_eq!(pdd_schedule(1).unwrap(), vec![1.0, 0.0]);
        for bad in [0, 3, 256] {
            assert!(pdd_schedule(bad).is_err(), "{bad}");
        }
    }
}
