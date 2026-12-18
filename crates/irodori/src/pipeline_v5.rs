//! v5 の合成の流れ(原典 v5 の `InferenceRuntime.synthesize`: 計画 → 準備 → 生成 → 仕上げ)。
//!
//! v4 系との違い:
//! - テキストにタグを書ける。正規化はタグを保ち、トークナイズは切り詰めない(上限を超えたらエラー)。
//! - caption は声(`voice_caption`)と話し方(`style_caption`)の 2 つで、`"Voice: "` / `"Style: "` を前に付けて
//!   caption 専用のバックボーンに通す。声の caption は参照音声と同時に使えない。
//! - 参照音声は複数本をつなげる。話者は参照音声があるときだけ使う。
//! - 続きの生成: 直前の音声とその文を渡すと、その続きとして `text` の分だけを生成する。
//! - 長さ予測はタグを数え、1 回に生成できるのは学習時のクリップ長(60 秒)まで。
//! - CFG は条件ごとに区間を持ち、タグはタグを外したテキストとの差で導く。

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{Tensor, TensorData};
use rand::RngCore;
use sttts_i18n::trf;

use crate::codec::DEFAULT_NORMALIZE_DB;
use crate::dit::Conditions;
use crate::duration::{DurationInputsV5, frames_from_log};
use crate::pipeline::{DECODE_CONTEXT, DECODE_WINDOW, SamplingRequest, SynthResult, Trace, Tts, bucket, load_audio, mask_tensor, to_host};
use crate::sampler::{
    CfgGuidanceMode, GuidedRfOptions, find_flattening_point, sample_euler_meanflow_padded, sample_euler_pdd_padded, sample_euler_rf_guided_padded,
};
use crate::text::{normalize_text_v5, tag_dropout_text};
use crate::watermark::IRODORI_PAYLOAD;

/// 潜在の 1 秒ぶんのフレーム数(原典 `codec.FRAMES_PER_SECOND`)。続きの生成の復号で左の文脈に付ける長さ
const FRAMES_PER_SECOND: usize = 25;

fn filled(s: &Option<String>) -> bool {
    s.as_deref().is_some_and(|c| !c.trim().is_empty())
}

/// 右をパディングして 1 行のバッチにする(ID とマスク)
fn padded_row(ids: &[i64], width: usize, pad: i64) -> (Vec<Vec<i64>>, Vec<Vec<bool>>) {
    let mut row = ids.to_vec();
    row.resize(width, pad);
    let mut mask = vec![true; ids.len()];
    mask.resize(width, false);
    (vec![row], vec![mask])
}

impl SamplingRequest {
    /// v5 の RF サンプラの指定(原典 `resolve_guidance` と `CfgGuidance`)。話者がいなければ話者の CFG を切る
    fn guided_rf_options(&self, steps: usize, has_speaker: bool, messages: &mut Vec<String>) -> Result<GuidedRfOptions> {
        ensure!(
            self.cfg_guidance_mode != CfgGuidanceMode::Joint,
            "Unsupported cfg_guidance_mode='joint' for v5 models. Expected one of: independent, alternating."
        );
        ensure!(self.cfg_scale.is_none(), "cfg_scale is not available for v5 models; set cfg_scale_text / cfg_scale_speaker / cfg_scale_voice / cfg_scale_style / cfg_scale_tag.");
        let mut speaker = self.cfg_scale_speaker;
        if !has_speaker {
            if speaker > 0.0 {
                messages.push(trf!(
                    "info: speaker conditioning is disabled for this checkpoint or request; ignoring cfg_scale_speaker.",
                    "情報: このモデルか指定では話者の条件付けが無効なので、cfg_scale_speaker は使いません。",
                    "信息:此模型或请求未启用说话人条件,忽略 cfg_scale_speaker。"
                ));
            }
            speaker = 0.0;
        }
        if let Some(f) = self.truncation_factor {
            ensure!(f > 0.0, "truncation_factor must be > 0, got {f}");
        }
        ensure!(self.rescale_k.is_some() == self.rescale_sigma.is_some(), "rescale_k and rescale_sigma must be set together.");
        if let Some((k, sigma)) = self.rescale_k.zip(self.rescale_sigma) {
            ensure!(k > 0.0 && sigma > 0.0, "rescale_k and rescale_sigma must be > 0, got {k} and {sigma}");
        }
        Ok(GuidedRfOptions {
            steps,
            scale_text: self.cfg_scale_text as f32,
            scale_speaker: speaker as f32,
            scale_voice: self.cfg_scale_voice as f32,
            scale_style: self.cfg_scale_style as f32,
            scale_tag: self.cfg_scale_tag as f32,
            min_t: self.cfg_min_t,
            max_t: self.cfg_max_t,
            min_t_voice: self.cfg_min_t_voice,
            min_t_style: self.cfg_min_t_style,
            min_t_tag: self.cfg_min_t_tag,
            mode: self.cfg_guidance_mode,
            truncation_factor: self.truncation_factor.map(|f| f as f32),
            rescale: self.rescale_k.zip(self.rescale_sigma).map(|(k, s)| (k as f32, s as f32)),
            speaker_kv: self.speaker_kv(has_speaker, messages)?,
            speaker_uncond: self.speaker_uncond_mode,
            schedule: self.schedule(),
        })
    }

    /// 参照音声のパス(`ref_wav` か `ref_wavs`。同時には指定できない)
    fn reference_wavs(&self) -> Result<Vec<PathBuf>> {
        ensure!(self.ref_wav.is_none() || self.ref_wavs.is_empty(), "ref_wav and ref_wavs cannot be used together.");
        Ok(self.ref_wav.iter().cloned().chain(self.ref_wavs.iter().cloned()).collect())
    }
}

impl Tts {
    /// 1 回に生成できる最長の秒数(v5 は学習時のクリップ長。v4 系は None)
    pub fn clip_seconds(&self) -> Option<f64> {
        let clip = self.cfg.clip_limits()?;
        Some((clip.max_clip_frames * self.codec.hop) as f64 / self.codec.sample_rate as f64)
    }

    pub(crate) fn synthesize_v5(&self, req: &SamplingRequest, noise: Option<Tensor<3>>, mut trace: Option<&mut Trace>) -> Result<SynthResult> {
        let mut messages = Vec::new();
        let mut timings: Vec<(String, f64)> = Vec::new();
        let trace_stages = std::env::var_os("IRODORI_TRACE").is_some();
        let mut lap = |name: &str, t0: &mut Instant| {
            let sec = t0.elapsed().as_secs_f64();
            if trace_stages {
                eprintln!("[irodori] {name}: {sec:.3}s");
            }
            timings.push((name.to_string(), sec));
            *t0 = Instant::now();
        };
        let mut t0 = Instant::now();
        let clip = self.cfg.clip_limits().context("not a v5 checkpoint")?;
        let (hop, sr) = (self.codec.hop, self.codec.sample_rate);
        let frames_to_seconds = |frames: usize| (frames * hop) as f64 / f64::from(sr);
        let meanflow = self.cfg.is_meanflow();
        // PDD の蒸留版: 構造は RF と同じ(声の caption も使える)で、誘導は重みに蒸留済み、ステップ数は固定
        let pdd_steps = self.dit.pdd_steps();

        // --- 指定の検査(原典 `check_condition_inputs` と `_plan_request`)
        ensure!(
            !filled(&req.caption),
            "caption is not used by Irodori-TTS v5 models: describe the voice in voice_caption and the delivery in style_caption."
        );
        let ref_wavs = req.reference_wavs()?;
        ensure!(ref_wavs.is_empty() || req.ref_latent.is_none(), "Waveform and latent reference inputs cannot be mixed.");
        let uses_speaker = !req.no_ref && (req.ref_latent.is_some() || !ref_wavs.is_empty());
        let (has_voice, has_style) = (filled(&req.voice_caption), filled(&req.style_caption));
        ensure!(!(uses_speaker && has_voice), "voice_caption cannot be combined with a speaker reference (reference audio); choose one");
        ensure!(!(meanflow && has_voice), "This MeanFlow model was distilled without voice captions; use a speaker reference or no speaker condition");
        ensure!(req.cfg_scale_tag.is_finite() && req.cfg_scale_tag >= 0.0, "cfg_scale_tag must be finite and nonnegative");
        ensure!(req.continuation_wav.is_none() || req.continuation_latent.is_none(), "Specify one continuation audio source");
        let continuation = req.continuation_wav.is_some() || req.continuation_latent.is_some();
        ensure!(continuation == filled(&req.original_text), "Continuation requires original_text and original audio");
        let steps = match pdd_steps {
            Some(n) => n,
            None => req.num_steps.unwrap_or_else(|| self.cfg.default_num_steps()),
        };
        ensure!(steps > 0, "num_steps must be > 0");
        ensure!(req.duration_scale.is_finite() && req.duration_scale > 0.0, "duration_scale must be > 0");
        ensure!(req.min_seconds.is_finite() && req.min_seconds > 0.0, "min_seconds must be > 0, got {}", req.min_seconds);
        // 1 回で生成するので、学習時のクリップ長を超えない
        let clip_seconds = frames_to_seconds(clip.max_clip_frames);
        let mut max_seconds = req.max_seconds.map_or(clip_seconds, |m| m.min(clip_seconds));
        ensure!(max_seconds >= req.min_seconds, "max_seconds must be >= min_seconds, got min={} max={max_seconds}", req.min_seconds);
        let guidance = if meanflow || pdd_steps.is_some() { None } else { Some(req.guided_rf_options(steps, uses_speaker, &mut messages)?) };

        // --- テキストと caption のトークナイズ(切り詰めない)
        let normalized = normalize_text_v5(&req.text);
        ensure!(!normalized.trim().is_empty(), "text became empty after normalization.");
        let new_text = normalized.trim().to_string();
        // モデルの条件は「直前の文 + 新しい文」。長さ予測は新しい文だけを読む
        let cond_text = match &req.original_text {
            Some(o) if !o.is_empty() => format!("{}{normalized}", normalize_text_v5(o)).trim().to_string(),
            _ => new_text.clone(),
        };
        let add_bos = self.cfg.text_add_bos;
        let max_text_len = req.max_text_len.unwrap_or(self.cfg.max_text_len);
        let limit = |requested: Option<usize>, default: Option<usize>| requested.or(default).unwrap_or(256);
        let text_ids = self.tokenizer.encode_strict(&cond_text, max_text_len, add_bos, "text")?;
        let new_ids = if cond_text == new_text { text_ids.clone() } else { self.tokenizer.encode_strict(&new_text, max_text_len, add_bos, "text")? };
        // タグを外したテキスト(タグの CFG の「タグなし」の枝)。タグが無いか、枝が要らない指定なら作らない
        let untagged_ids = match &guidance {
            Some(g) if g.needs_tag_branch() => match tag_dropout_text(&cond_text) {
                Some(plain) => Some(self.tokenizer.encode_strict(&plain, max_text_len, add_bos, "untagged text")?),
                None => None,
            },
            _ => None,
        };
        let caption_ids = |name: &str, caption: &Option<String>, max: usize| -> Result<Vec<i64>> {
            let title = if name == "voice" { "Voice" } else { "Style" };
            self.tokenizer.encode_strict(&format!("{title}: {}", caption.as_deref().unwrap_or("")), max, add_bos, name)
        };
        let voice_ids = if has_voice { Some(caption_ids("voice", &req.voice_caption, limit(req.max_voice_len, self.cfg.max_voice_len))?) } else { None };
        let style_ids = if has_style { Some(caption_ids("style", &req.style_caption, limit(req.max_style_len, self.cfg.max_style_len))?) } else { None };
        lap("tokenize_text", &mut t0);

        // --- テキスト条件。長さは段階(バケット)に揃えて右をパディングする(無効なトークンは注意から除かれるので
        // 結果は同じで、GPU のカーネルが発話ごとに作り直されない)。タグなしの枝と同じバッチにするので幅を合わせる
        let pad = self.tokenizer.pad_id();
        let width = bucket(text_ids.len().max(untagged_ids.as_ref().map_or(0, Vec::len)));
        let encode_text = |ids: &[i64], width: usize| -> (Tensor<3>, Tensor<2>) {
            let (ids, mask) = padded_row(ids, width, pad);
            (self.cond.encode_text(&ids, &mask), mask_tensor(&mask, &self.device))
        };
        let (text_state, text_mask) = encode_text(&text_ids, width);
        let untagged = untagged_ids.as_ref().map(|ids| encode_text(ids, width));
        // 続きの生成では、長さ予測用に新しい文だけの状態が要る
        let new_text_state = if new_ids == text_ids { text_state.clone() } else { encode_text(&new_ids, bucket(new_ids.len())).0 };
        let encode_caption = |ids: &Option<Vec<i64>>, style: bool| -> Result<Option<(Tensor<3>, Tensor<2>)>> {
            let Some(ids) = ids else { return Ok(None) };
            let (ids, mask) = padded_row(ids, bucket(ids.len()), pad);
            let state = if style { self.cond.encode_style(&ids, &mask)? } else { self.cond.encode_caption(&ids, &mask)? };
            Ok(Some((state.context("this checkpoint has no caption encoder")?, mask_tensor(&mask, &self.device))))
        };
        let voice = encode_caption(&voice_ids, false)?;
        let style = encode_caption(&style_ids, true)?;
        if trace_stages {
            let _ = text_state.clone().into_data();
        }
        lap("text_conditions", &mut t0);

        // --- 話者(参照音声)
        let (speaker_state, speaker_mask) = if uses_speaker {
            let latent = match &req.ref_latent {
                Some(l) => l.clone(),
                None => self.encode_references(&ref_wavs, req, &mut messages)?,
            };
            let frames = latent.dims()[1];
            ensure!(frames > 0, "Reference latent length became zero.");
            let (s, m) = self.dit.encode_speaker(Some((latent, Tensor::<2>::ones([1, frames], &self.device))), 1)?;
            (Some(s), Some(m))
        } else {
            (None, None)
        };
        if let (true, Some(sp)) = (trace_stages, &speaker_state) {
            let _ = sp.clone().into_data();
        }
        lap("prepare_reference", &mut t0);

        // --- 直前の音声(続きの生成)。直近 max_prefix_frames だけを使い、生成に必ず min_frames を残す
        let history: Option<Tensor<3>> = if continuation {
            let all = match &req.continuation_latent {
                Some(l) => l.clone(),
                None => self.encode_continuation(req.continuation_wav.as_deref().context("continuation_wav")?)?,
            };
            let frames = all.dims()[1];
            ensure!(frames > 0, "Continuation audio is empty");
            max_seconds = max_seconds.min(frames_to_seconds(clip.max_clip_frames.saturating_sub(clip.min_frames)));
            ensure!(max_seconds >= req.min_seconds, "max_seconds must be >= min_seconds, got min={} max={max_seconds}", req.min_seconds);
            let keep = frames.min(clip.max_prefix_frames);
            Some(all.narrow(1, frames - keep, keep))
        } else {
            None
        };
        lap("prepare_continuation", &mut t0);

        // --- 長さ
        let max_samples = (max_seconds * f64::from(sr)).floor() as usize;
        ensure!(max_samples >= 1, "max_seconds must allow at least one audio sample");
        let mut duration_log_frames = None;
        let (latent_steps, target_samples) = if let Some(sec) = req.seconds {
            ensure!(sec.is_finite() && sec > 0.0, "seconds must be > 0 when provided");
            let clamped = sec.max(req.min_seconds).min(max_seconds);
            if clamped != sec {
                messages.push(trf!(
                    "warning: manual duration {sec:.3}s was clamped to {clamped:.3}s.",
                    "警告: 指定の長さ {sec:.3} 秒を {clamped:.3} 秒に収めました。",
                    "警告:指定时长 {sec:.3} 秒已限制为 {clamped:.3} 秒。"
                ));
            }
            let target = ((clamped * f64::from(sr)) as usize).max(1);
            (target.div_ceil(hop), target)
        } else {
            let Some(dp) = &self.duration_v5 else { bail!("This checkpoint has no Duration Predictor; set seconds.") };
            let pred = dp.predict_log_frames(&DurationInputsV5 {
                text_state: new_text_state,
                text_ids: &new_ids,
                speaker_state: speaker_state.clone(),
                voice: voice.clone(),
                style: style.clone(),
            })?;
            duration_log_frames = Some(pred);
            let frames = frames_from_log(pred, req.duration_scale, req.min_seconds, max_seconds, sr as usize, hop);
            // 最短と最長が同じフレームの中に入ることがある
            let samples = (frames * hop).min(max_samples);
            let (predicted, seconds) = (pred.exp_m1(), samples as f64 / f64::from(sr));
            messages.push(trf!(
                "info: predicted duration frames={predicted:.1}, using_frames={frames} ({seconds:.3}s).",
                "情報: 予測した長さは {predicted:.1} フレーム、使うのは {frames} フレーム({seconds:.3} 秒)。",
                "信息:预测时长 {predicted:.1} 帧,使用 {frames} 帧({seconds:.3} 秒)。"
            ));
            (frames, samples)
        };
        ensure!(latent_steps <= clip.max_clip_frames, "Target of {latent_steps} frames exceeds the one-pass limit of {}", clip.max_clip_frames);
        lap("predict_duration", &mut t0);

        // --- 直前の音声を条件にする。直前の音声と生成部分を合わせてクリップ長に収める(短く生成するほど多く渡せる)
        let prefix = match &history {
            Some(h) => {
                let frames = h.dims()[1];
                let keep = frames.min(clip.max_clip_frames - latent_steps);
                ensure!(keep > 0, "no room is left for the preceding audio");
                Some(self.dit.encode_prefix(h.clone().narrow(1, frames - keep, keep))?)
            }
            None => None,
        };

        // --- サンプリング
        let used_seed = req.seed.unwrap_or_else(|| rand::rng().next_u64() >> 1);
        let (voice_state, voice_mask) = voice.clone().unzip();
        let (style_state, style_mask) = style.clone().unzip();
        let cond = Conditions {
            text_state: text_state.clone(),
            text_mask,
            speaker_state: speaker_state.clone(),
            speaker_mask,
            caption_state: voice_state.clone(),
            caption_mask: voice_mask,
            style_state: style_state.clone(),
            style_mask,
            prefix,
        };
        let padded_steps = bucket(latent_steps);
        let z = match &guidance {
            None if pdd_steps.is_some() => {
                messages.push(trf!(
                    "info: PDD-distilled checkpoint uses distilled guidance with a fixed {steps} NFE; num_steps, runtime CFG and RF sampler controls are ignored.",
                    "情報: PDD の蒸留版は重みに蒸留した誘導で、決まった {steps} 回だけ評価します。num_steps・実行時の CFG・RF サンプラの設定は使いません。",
                    "信息:PDD 蒸馏模型使用蒸馏进权重的引导,固定评估 {steps} 次;忽略 num_steps、运行时 CFG 和 RF 采样器设置。"
                ));
                sample_euler_pdd_padded(&self.dit, &cond, latent_steps, padded_steps, noise, used_seed)?
            }
            None => {
                messages.push(trf!(
                    "info: MeanFlow checkpoint uses fused training-time CFG with {steps} NFE; runtime CFG and RF sampler controls are ignored.",
                    "情報: MeanFlow のモデルは学習時に組み込んだ CFG で {steps} 回評価します。実行時の CFG と RF サンプラの設定は使いません。",
                    "信息:MeanFlow 模型使用训练时融合的 CFG,评估 {steps} 次;忽略运行时 CFG 和 RF 采样器设置。"
                ));
                sample_euler_meanflow_padded(&self.dit, &cond, latent_steps, padded_steps, steps, noise, used_seed)?
            }
            Some(opts) => {
                let mut observe = |i: usize, x: Tensor<3>| -> Tensor<3> {
                    let Some(t) = trace.as_deref_mut() else { return x };
                    t.step_states.push(x.clone());
                    t.step_inputs.get(i).cloned().unwrap_or(x)
                };
                sample_euler_rf_guided_padded(&self.dit, &cond, untagged, latent_steps, padded_steps, opts, noise, used_seed, Some(&mut observe))?
            }
        }
        .narrow(1, 0, latent_steps);
        let z_host = to_host(z.clone())?;
        lap(
            if pdd_steps.is_some() {
                "sample_pdd"
            } else if meanflow {
                "sample_meanflow"
            } else {
                "sample_rf"
            },
            &mut t0,
        );

        // --- デコード・末尾トリム。続きの生成は、直前の音声の最後の 1 秒を左の文脈に付けて復号し、その分を捨てる
        let (decode_in, skip) = match &history {
            Some(h) => {
                let frames = h.dims()[1];
                let context = frames.min(FRAMES_PER_SECOND);
                (Tensor::cat(vec![h.clone().narrow(1, frames - context, context), z.clone()], 1), context * hop)
            }
            None => (z.clone(), 0),
        };
        let mut audio = to_host(self.codec.decode_latent_windowed(decode_in, DECODE_WINDOW, DECODE_CONTEXT))?;
        audio.drain(..skip.min(audio.len()));
        let mut max_samples = target_samples.min(audio.len());
        if req.trim_tail {
            let flat = find_flattening_point(&z_host, latent_steps, self.cfg.latent_dim, req.tail_window_size.max(1), req.tail_std_threshold, req.tail_mean_threshold) * hop;
            if flat > 0 {
                max_samples = max_samples.min(flat);
            }
        }
        audio.truncate(max_samples);
        lap("decode_latent", &mut t0);

        if let Some(t) = trace {
            t.text_state = Some(text_state);
            t.speaker_state = speaker_state;
            t.caption_state = voice_state;
            t.style_state = style_state;
            t.text_ids = text_ids;
            t.duration_log_frames = duration_log_frames;
            t.latent_steps = latent_steps;
            t.latent = Some(z);
            t.raw_audio = audio.clone();
        }

        // --- 透かし
        if req.watermark {
            if let Some(wm) = &self.watermarker {
                audio = wm.encode(&audio, sr, &IRODORI_PAYLOAD)?;
                lap("silentcipher_watermark", &mut t0);
            } else {
                messages.push(trf!(
                    "warning: SilentCipher watermark is unavailable; generated audio was not watermarked.",
                    "警告: SilentCipher の透かしを使えないため、透かしを入れていません。",
                    "警告:SilentCipher 水印不可用,生成的音频未加水印。"
                ));
            }
        }

        Ok(SynthResult { audio, sample_rate: sr, used_seed, messages, timings })
    }

    /// 参照音声(1 本以上)→ DACVAE 潜在 `[1, T, latent_dim]`(原典 `encode_reference_wavs`)。
    /// 1 本ずつ符号化して時間方向につなぐ。1 本だけなら `max_ref_seconds` で波形を先に切り、複数なら上限のフレーム数に
    /// 届いたところで残りを読まない。最後に上限のフレーム数で切る。
    pub fn encode_references(&self, paths: &[PathBuf], req: &SamplingRequest, messages: &mut Vec<String>) -> Result<Tensor<3>> {
        ensure!(!paths.is_empty(), "no reference audio");
        if let [one] = paths {
            return self.encode_reference(one, req, messages);
        }
        let max_ref_seconds = req.max_ref_seconds.or(self.cfg.ref_max_seconds).unwrap_or(30.0);
        ensure!(max_ref_seconds.is_finite(), "max_ref_seconds must be a finite number (a value <= 0 disables the cap), got {max_ref_seconds}");
        let max_frames = (max_ref_seconds > 0.0).then(|| ((max_ref_seconds * f64::from(self.codec.sample_rate) / self.codec.hop as f64).ceil() as usize).max(1));
        let mut pieces = Vec::new();
        let mut total = 0usize;
        for path in paths {
            let piece = self.encode_audio_file(path, req.ref_normalize_db, req.ref_ensure_max)?;
            let frames = piece.dims()[1];
            ensure!(frames > 0, "Reference waveform produced an empty latent: {}", path.display());
            total += frames;
            pieces.push(piece);
            if max_frames.is_some_and(|m| total >= m) {
                break;
            }
        }
        let (used, given) = (pieces.len(), paths.len());
        messages.push(trf!(
            "info: encoded and concatenated {used}/{given} reference waveforms in input order ({total} latent steps before max-length trimming).",
            "情報: 参照音声 {given} 本のうち {used} 本を符号化して、指定の順につなぎました(上限で切る前の潜在は {total} フレーム)。",
            "信息:已按输入顺序编码并拼接 {given} 个参考音频中的 {used} 个(按上限截短前共 {total} 个潜在帧)。"
        ));
        let mut latent = Tensor::cat(pieces, 1);
        if let Some(max) = max_frames.filter(|&m| total > m) {
            messages.push(trf!(
                "warning: combined reference latent steps ({total}) exceed max_ref_seconds bound ({max} steps). Trimming the concatenated reference latent.",
                "警告: つないだ参照音声の潜在のフレーム数({total})が max_ref_seconds の上限({max})を超えているので、切り詰めます。",
                "警告:拼接后的参考音频潜在帧数({total})超过 max_ref_seconds 上限({max}),将截短。"
            ));
            latent = latent.narrow(1, 0, max);
        }
        Ok(latent)
    }

    /// 続きの生成の直前の音声 → DACVAE 潜在 `[1, T, latent_dim]`(全体。原典 `load_continuation_latent`)。
    /// 同じ音声の続きを何度も作るときは、結果を `SamplingRequest::continuation_latent` に渡すと符号化を省ける。
    pub fn encode_continuation(&self, path: &Path) -> Result<Tensor<3>> {
        self.encode_audio_file(path, Some(DEFAULT_NORMALIZE_DB), false)
    }

    /// 音声ファイル全体を符号化する
    fn encode_audio_file(&self, path: &Path, normalize_db: Option<f32>, ensure_max: bool) -> Result<Tensor<3>> {
        let (channels, sr) = load_audio(path)?;
        let n = channels[0].len();
        ensure!(n > 0, "empty audio: {}", path.display());
        let c = channels.len();
        let flat: Vec<f32> = channels.iter().flat_map(|ch| ch.iter().copied()).collect();
        let wav = Tensor::<3>::from_data(TensorData::new(flat, vec![1, c, n]), &self.device);
        self.codec.encode_waveform(wav, sr, normalize_db, ensure_max)
    }
}
