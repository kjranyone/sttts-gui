//! 長さ予測(`irodori_tts/duration.py` の `build_duration_features`、`model.py` の
//! `DurationPredictor`(`token_sum_dual_adarn_zero_no_aux`)と `predict_duration_log_frames`、
//! `inference_runtime.py` のフレーム数への変換)。

use anyhow::{Result, bail};
use burn::tensor::activation::silu;
use burn::tensor::{Device, Tensor};
use regex::Regex;

use crate::config::ModelConfig;
use crate::weights::Weights;

// ---------------------------------------------------------------- 特徴量

/// 注釈として許可された絵文字(`ALLOWED_ANNOTATION_EMOJIS`)
pub const ALLOWED_ANNOTATION_EMOJIS: &[&str] = &[
    "\u{23e9}", // ⏩
    "\u{23f1}\u{fe0f}", // ⏱️
    "\u{23f8}\u{fe0f}", // ⏸️
    "\u{1f32c}\u{fe0f}", // 🌬️
    "\u{1f36d}", // 🍭
    "\u{1f39b}\u{fe0f}", // 🎛️
    "\u{1f3ad}", // 🎭
    "\u{1f3b5}", // 🎵
    "\u{1f422}", // 🐢
    "\u{1f431}", // 🐱
    "\u{1f442}", // 👂
    "\u{1f443}", // 👃
    "\u{1f445}", // 👅
    "\u{1f44c}", // 👌
    "\u{1f44f}", // 👏
    "\u{1f48b}", // 💋
    "\u{1f4a5}", // 💥
    "\u{1f4a6}", // 💦
    "\u{1f4aa}", // 💪
    "\u{1f4c4}", // 📄
    "\u{1f4de}", // 📞
    "\u{1f4e2}", // 📢
    "\u{1f4e3}", // 📣
    "\u{1f606}", // 😆
    "\u{1f60a}", // 😊
    "\u{1f60c}", // 😌
    "\u{1f60e}", // 😎
    "\u{1f60f}", // 😏
    "\u{1f612}", // 😒
    "\u{1f616}", // 😖
    "\u{1f61f}", // 😟
    "\u{1f620}", // 😠
    "\u{1f62a}", // 😪
    "\u{1f62d}", // 😭
    "\u{1f62e}", // 😮
    "\u{1f62e}\u{200d}\u{1f4a8}", // 😮‍💨
    "\u{1f630}", // 😰
    "\u{1f631}", // 😱
    "\u{1f632}", // 😲
    "\u{1f634}", // 😴
    "\u{1f644}", // 🙄
    "\u{1f64f}", // 🙏
    "\u{1f910}", // 🤐
    "\u{1f914}", // 🤔
    "\u{1f922}", // 🤢
    "\u{1f927}", // 🤧
    "\u{1f92d}", // 🤭
    "\u{1f964}", // 🥤
    "\u{1f971}", // 🥱
    "\u{1f974}", // 🥴
    "\u{1f975}", // 🥵
    "\u{1f979}", // 🥹
    "\u{1f97a}", // 🥺
    "\u{1fae3}", // 🫣
    "\u{1faf6}", // 🫶
    "\u{1f4d6}", // 📖
];

/// 補助特徴量の次元数
pub const DURATION_FEATURE_DIM: usize = 14;

fn emoji_regex() -> &'static Regex {
    use std::sync::OnceLock;
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        // 長いものを先に(ZWJ 付きの 😮‍💨 が 😮 に食われないように)
        let mut v: Vec<&str> = ALLOWED_ANNOTATION_EMOJIS.to_vec();
        v.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
        let pat = v.iter().map(|s| regex::escape(s)).collect::<Vec<_>>().join("|");
        Regex::new(&pat).expect("emoji regex")
    })
}

pub fn count_annotation_emojis(text: &str) -> usize {
    emoji_regex().find_iter(text).count()
}

fn log1p_cap(count: usize, cap: usize) -> f64 {
    (count.min(cap) as f64).ln_1p() / (cap as f64).ln_1p()
}

fn log1p_cap_float(value: f64, cap: f64) -> f64 {
    value.clamp(0.0, cap).ln_1p() / cap.ln_1p()
}

fn is_kana(c: char) -> bool {
    let c = c as u32;
    (0x3040..=0x309F).contains(&c) || (0x30A0..=0x30FF).contains(&c)
}

fn is_kanji(c: char) -> bool {
    let c = c as u32;
    (0x3400..=0x4DBF).contains(&c)
        || (0x4E00..=0x9FFF).contains(&c)
        || (0xF900..=0xFAFF).contains(&c)
        || (0x20000..=0x2FA1F).contains(&c)
}

/// 14 次元の補助特徴量(1 文ぶん)。`text` は正規化済みのテキスト、`token_count` はマスクの和。
pub fn build_duration_features(
    text: &str,
    token_count: usize,
    max_text_len: usize,
    has_speaker: bool,
) -> Result<[f32; DURATION_FEATURE_DIM]> {
    if max_text_len == 0 {
        bail!("max_text_len must be > 0");
    }
    let char_count = text.chars().count().max(1);
    let cc = char_count as f64;
    let count = |p: &dyn Fn(char) -> bool| text.chars().filter(|&c| p(c)).count();
    let kana = count(&is_kana);
    let kanji = count(&is_kanji);
    let alnum = count(&|c| c.is_ascii_alphanumeric());
    let emoji = count_annotation_emojis(text);
    let ch = |a: char, b: char| count(&|c| c == a || c == b);
    let period = ch('。', '.');
    let comma = ch('、', ',');
    let long_vowel = count(&|c| c == 'ー');
    let ellipsis = count(&|c| c == '…');
    let excl = ch('！', '!');
    let quest = ch('？', '?');
    let tc = token_count as f64;
    let row = [
        tc.clamp(0.0, max_text_len as f64) / max_text_len as f64,
        log1p_cap_float(cc, 512.0),
        tc / cc,
        log1p_cap(period, 8),
        log1p_cap(comma, 16),
        log1p_cap(long_vowel, 8),
        log1p_cap(ellipsis, 8),
        log1p_cap(excl, 8),
        log1p_cap(quest, 8),
        log1p_cap(emoji, 8),
        kana as f64 / cc,
        kanji as f64 / cc,
        alnum as f64 / cc,
        if has_speaker { 1.0 } else { 0.0 },
    ];
    Ok(row.map(|x| x as f32))
}

// ---------------------------------------------------------------- フレーム数への変換

/// 予測 log フレーム数 → 使うフレーム数(`inference_runtime.py`)。
/// `expm1` → `* duration_scale` → 四捨五入(Python の `round` と同じ偶数丸め)→
/// `[min_seconds, max_seconds]` 相当のフレーム数へ clamp。
pub fn frames_from_log(
    pred_log: f32,
    duration_scale: f64,
    min_seconds: f64,
    max_seconds: f64,
    sample_rate: usize,
    hop_length: usize,
) -> usize {
    let pred_frames = pred_log.exp_m1() as f64;
    let scaled = pred_frames * duration_scale;
    // Python: ceil(min_seconds * sample_rate / hop_length)
    let min_frames = ((min_seconds * sample_rate as f64 / hop_length as f64).ceil() as i64).max(1);
    let max_frames = ((max_seconds * sample_rate as f64 / hop_length as f64).floor() as i64).max(1);
    let steps = scaled.round_ties_even() as i64;
    steps.min(max_frames).max(min_frames) as usize
}

// ---------------------------------------------------------------- モデル

struct Linear {
    /// [in, out](転置済み)
    w: Tensor<3>,
    b: Option<Tensor<1>>,
}

impl Linear {
    fn load(w: &Weights, prefix: &str, bias: bool, dev: &Device) -> Result<Self> {
        let wt: Tensor<2> = w.tensor(&format!("{prefix}.weight"), dev)?;
        let b = if bias { Some(w.tensor::<1>(&format!("{prefix}.bias"), dev)?) } else { None };
        Ok(Self { w: wt.transpose().unsqueeze_dim::<3>(0), b })
    }

    /// x: [B, S, in] → [B, S, out]
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let y = x.matmul(self.w.clone());
        match &self.b {
            Some(b) => y + b.clone().unsqueeze::<3>(),
            None => y,
        }
    }
}

struct RmsNorm {
    weight: Tensor<1>,
    eps: f64,
}

impl RmsNorm {
    fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let ms = (x.clone() * x.clone()).mean_dim(2);
        let inv = (ms + self.eps).sqrt().recip();
        x * inv * self.weight.clone().unsqueeze::<3>()
    }
}

struct Block {
    norm: RmsNorm,
    w1: Linear,
    w2: Linear,
    w3: Linear,
    modulation: Linear,
    caption_modulation: Linear,
}

impl Block {
    /// x: [B, S, H]、cond: [B, speaker_dim]、caption_cond: [B, caption_dim]
    fn forward(&self, x: Tensor<3>, cond: Tensor<2>, caption_cond: Tensor<2>) -> Tensor<3> {
        let h = self.norm.forward(x.clone());
        let hd = h.dims()[2];
        let m = self.modulation.forward(silu(cond).unsqueeze_dim::<3>(1));
        let cm = self.caption_modulation.forward(silu(caption_cond).unsqueeze_dim::<3>(1));
        let m = m + cm; // shift/scale/gate それぞれの和 = 連結テンソルの和
        let shift = m.clone().narrow(2, 0, hd);
        let scale = m.clone().narrow(2, hd, hd);
        let gate = m.narrow(2, 2 * hd, hd);
        let h = h * (scale + 1.0) + shift;
        let mlp = self.w2.forward(silu(self.w1.forward(h.clone())) * self.w3.forward(h));
        x + gate.tanh() * mlp
    }
}

/// `duration_predictor.*`(`token_sum_dual_adarn_zero_no_aux`)
pub struct DurationPredictor {
    null_speaker: Tensor<1>,
    null_caption: Tensor<1>,
    token_input_proj: Linear,
    blocks: Vec<Block>,
    out_norm: RmsNorm,
    out_proj: Linear,
}

/// 長さ予測の入力(PyTorch の `predict_duration_log_frames` の引数)。
/// マスクは f32(1.0 = 有効)、`has_*` は [B] の f32(1.0 = あり)。
pub struct DurationInputs {
    pub text_state: Tensor<3>,
    pub text_mask: Tensor<2>,
    pub speaker_state: Tensor<3>,
    pub has_speaker: Tensor<1>,
    pub caption_state: Tensor<3>,
    pub caption_mask: Tensor<2>,
    pub has_caption: Tensor<1>,
}

impl DurationPredictor {
    pub fn load(w: &Weights, cfg: &ModelConfig, dev: &Device) -> Result<Self> {
        let arch = cfg.duration_architecture.as_deref().unwrap_or("pooled");
        if arch != "token_sum_dual_adarn_zero_no_aux" {
            bail!("unsupported duration architecture: {arch}");
        }
        if !cfg.use_duration_predictor {
            bail!("checkpoint has no duration predictor");
        }
        if cfg.duration_speaker_fusion.as_deref() != Some("adarn_zero")
            || cfg.duration_caption_fusion.as_deref() != Some("adarn_zero")
        {
            bail!("unsupported duration fusion (need adarn_zero)");
        }
        if cfg.duration_caption_pooling.as_deref().unwrap_or("masked_mean") != "masked_mean" {
            bail!("unsupported duration caption pooling");
        }
        let layers = cfg.duration_layers.unwrap_or(3);
        let p = "duration_predictor";
        let norm = |name: &str| -> Result<RmsNorm> {
            Ok(RmsNorm { weight: w.tensor::<1>(&format!("{p}.{name}.weight"), dev)?, eps: cfg.norm_eps })
        };
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let b = format!("{p}.token_blocks.{i}");
            blocks.push(Block {
                norm: RmsNorm { weight: w.tensor::<1>(&format!("{b}.norm.weight"), dev)?, eps: cfg.norm_eps },
                w1: Linear::load(w, &format!("{b}.mlp.w1"), false, dev)?,
                w2: Linear::load(w, &format!("{b}.mlp.w2"), false, dev)?,
                w3: Linear::load(w, &format!("{b}.mlp.w3"), false, dev)?,
                modulation: Linear::load(w, &format!("{b}.modulation"), true, dev)?,
                caption_modulation: Linear::load(w, &format!("{b}.caption_modulation"), true, dev)?,
            });
        }
        Ok(Self {
            null_speaker: w.tensor(&format!("{p}.null_speaker"), dev)?,
            null_caption: w.tensor(&format!("{p}.null_caption"), dev)?,
            token_input_proj: Linear::load(w, &format!("{p}.token_input_proj"), true, dev)?,
            blocks,
            out_norm: norm("token_out_norm")?,
            out_proj: Linear::load(w, &format!("{p}.token_out_proj"), true, dev)?,
        })
    }

    /// log フレーム数 [B]
    pub fn predict_log_frames(&self, inp: &DurationInputs) -> Tensor<1> {
        let [b, s, _] = inp.text_state.dims();

        // _safe_attention_mask: 有効トークンが 0 の行は状態を 0 にして先頭だけ有効にする
        let any = inp.text_mask.clone().max_dim(1); // [B,1]
        let none = any.clone().neg() + 1.0;
        let dev = inp.text_state.device();
        let mut first = vec![0f32; s];
        first[0] = 1.0;
        let first = Tensor::<1>::from_floats(first.as_slice(), &dev).unsqueeze_dim::<2>(0);
        let text_mask = inp.text_mask.clone() + none.clone() * first;
        let text_state = inp.text_state.clone() * any.unsqueeze_dim::<3>(2);

        // speaker_vec: 先頭トークン or null
        let hs = inp.has_speaker.clone().unsqueeze_dim::<2>(1); // [B,1]
        let spk0 = inp.speaker_state.clone().narrow(1, 0, 1).squeeze_dim::<2>(1);
        let null_s = self.null_speaker.clone().unsqueeze::<2>();
        let speaker_vec = spk0 * hs.clone() + null_s * (hs.neg() + 1.0);

        // caption_vec: マスク付き平均、有効トークンが無ければ null
        let cmask = inp.caption_mask.clone() * inp.has_caption.clone().unsqueeze_dim::<2>(1);
        let denom = cmask.clone().sum_dim(1).clamp_min(1.0); // [B,1]
        let sum = (inp.caption_state.clone() * cmask.clone().unsqueeze_dim::<3>(2)).sum_dim(1).squeeze_dim::<2>(1);
        let cap_mean = sum / denom;
        let cany = cmask.max_dim(1); // [B,1]
        let null_c = self.null_caption.clone().unsqueeze::<2>();
        let caption_vec = cap_mean * cany.clone() + null_c * (cany.neg() + 1.0);

        let mut h = self.token_input_proj.forward(text_state);
        for blk in &self.blocks {
            h = blk.forward(h, speaker_vec.clone(), caption_vec.clone());
        }
        let logits = self.out_proj.forward(self.out_norm.forward(h)).squeeze_dim::<2>(2); // [B,S]
        // softplus(x) = max(x,0) + log1p(exp(-|x|))
        let sp = logits.clone().clamp_min(0.0) + logits.abs().neg().exp().log1p();
        let total = (sp * text_mask).sum_dim(1).squeeze_dim::<1>(1);
        debug_assert_eq!(total.dims()[0], b);
        total.clamp_min(0.0).log1p()
    }
}

// ---------------------------------------------------------------- v5(タグを数える長さ予測)

/// トークン文字列に含まれる角括弧の符号(原典 `duration_units.BRACKET_*`。重み `duration_predictor.bracket_codes` の各ビット)
const BRACKET_OPEN: i64 = 1; // "[" を含む
const BRACKET_CLOSE_FIRST: i64 = 2; // 最初の括弧文字が "]"
const BRACKET_INSIDE_AFTER: i64 = 4; // 最後の括弧文字が "["(この後ろは括弧の中)
const BRACKET_SELF_CLOSED: i64 = 8; // "[" の後ろに "]" を含む

/// 範囲タグが掛けられる倍率の対数の上限(原典 `DURATION_MAX_LOG_RATE`)
const MAX_LOG_RATE: f64 = 3.0;

/// 有効なトークン 1 つずつの扱い(原典 `DurationTokenLayout`、1 行ぶん)
#[derive(Debug, Clone, PartialEq)]
pub struct TokenLayout {
    /// 自分では長さを足さない(範囲タグそのもの、`[...]` の中のトークン)
    pub silent: Vec<bool>,
    /// 属する `[...]` の番号(属さなければ None)
    pub unit: Vec<Option<usize>>,
    /// 範囲タグの種類ごとに、自分を囲む開きタグの位置(囲まれていなければ None)
    pub scope_source: Vec<Vec<Option<usize>>>,
}

/// トークン ID だけからタグの範囲を求める(原典 `build_duration_token_layout`)。
/// `bracket_codes` は ID ごとの角括弧の符号、`scope_pairs` は範囲タグの (開き ID, 閉じ ID)。
///
/// - 閉じた `[...]` のトークンは 1 つの単位にまとめる(閉じていない `[` は普通のトークンのまま)。
/// - 範囲タグは同じ種類が入れ子なら最も内側の開きタグが効き、閉じタグが無ければ文末まで続く。対応の無い閉じタグは無視する。
pub fn token_layout(ids: &[i64], bracket_codes: &[i64], scope_pairs: &[(i64, i64)]) -> TokenLayout {
    let n = ids.len();
    let code = |i: usize| -> i64 {
        let id = ids[i].clamp(0, bracket_codes.len().max(1) as i64 - 1) as usize;
        bracket_codes.get(id).copied().unwrap_or(0)
    };
    let codes: Vec<i64> = (0..n).map(code).collect();
    let has = |i: usize, bit: i64| codes[i] & bit != 0;
    // 各位置の「次の括弧トークン」(自分より後ろ)
    let mut next_bracket = vec![None; n];
    let mut next = None;
    for i in (0..n).rev() {
        next_bracket[i] = next;
        if codes[i] != 0 {
            next = Some(i);
        }
    }
    let mut silent = vec![false; n];
    let mut unit = vec![None; n];
    let mut units = 0usize;
    let mut inside_before = false; // 直前までの最後の括弧トークンが「この後ろは括弧の中」だったか
    let mut last_open_closed = None; // 最後の開き括弧トークンが閉じた単位を始めたか
    for i in 0..n {
        let opens = has(i, BRACKET_OPEN);
        if opens {
            let closed = if has(i, BRACKET_INSIDE_AFTER) {
                next_bracket[i].is_some_and(|j| has(j, BRACKET_CLOSE_FIRST))
            } else {
                has(i, BRACKET_SELF_CLOSED)
            };
            last_open_closed = Some(closed);
        }
        if (inside_before || opens) && last_open_closed == Some(true) {
            if opens {
                units += 1;
            }
            // 開き括弧より前に単位は始まらないので units >= 1
            unit[i] = Some(units - 1);
            silent[i] = true;
        }
        if codes[i] != 0 {
            inside_before = has(i, BRACKET_INSIDE_AFTER);
        }
    }

    let mut scope_source = vec![vec![None; scope_pairs.len()]; n];
    for (k, &(open, close)) in scope_pairs.iter().enumerate() {
        // 開いているタグの位置(入れ子の外側から)。閉じタグは最も内側を閉じ、開きが無ければ無視する
        let mut stack: Vec<usize> = Vec::new();
        for i in 0..n {
            if ids[i] == open {
                silent[i] = true;
                stack.push(i);
            } else if ids[i] == close {
                silent[i] = true;
                stack.pop();
            } else {
                scope_source[i][k] = stack.last().copied();
            }
        }
    }
    TokenLayout { silent, unit, scope_source }
}

struct BlockV5 {
    norm: RmsNorm,
    w1: Linear,
    w2: Linear,
    w3: Linear,
    modulation: Linear,
    voice_modulation: Linear,
    style_modulation: Linear,
}

/// ホスト側で計算する出力ヘッド(`RMSNorm` → `Linear(hidden, 1)`)
struct HostHead {
    norm: Vec<f32>,
    weight: Vec<f32>,
    bias: f32,
    eps: f64,
}

impl HostHead {
    fn load(w: &Weights, norm: &str, proj: &str, eps: f64) -> Result<Self> {
        Ok(Self {
            norm: w.f32_vec(&format!("{norm}.weight"))?.1,
            weight: w.f32_vec(&format!("{proj}.weight"))?.1,
            bias: w.f32_vec(&format!("{proj}.bias"))?.1[0],
            eps,
        })
    }

    fn forward(&self, h: &[f32]) -> f64 {
        let ms = h.iter().map(|&x| f64::from(x) * f64::from(x)).sum::<f64>() / h.len() as f64;
        let r = 1.0 / (ms + self.eps).sqrt();
        let dot: f64 = h.iter().zip(&self.norm).zip(&self.weight).map(|((&x, &g), &w)| f64::from(x) * r * f64::from(g) * f64::from(w)).sum();
        dot + f64::from(self.bias)
    }
}

fn softplus(x: f64) -> f64 {
    x.max(0.0) + (-x.abs()).exp().ln_1p()
}

/// v5 の `duration_predictor.*`(原典 `duration_predictor.DurationPredictor`)。
///
/// テキストのトークンごとにフレーム数を予測して足す。範囲タグ(`<slow>…</slow>` など)は自分では長さを持たず、囲んだ
/// トークンの長さに予測した倍率を掛ける。閉じた `[...]` は中のトークンをまとめて 1 つの長さを予測する。
/// 話者・声の caption・話し方の caption はベクトル 1 本ずつで各ブロックを変調する。
pub struct DurationPredictorV5 {
    null_speaker: Tensor<1>,
    token_input_proj: Linear,
    blocks: Vec<BlockV5>,
    token_head: HostHead,
    scope_head: HostHead,
    unit_head: HostHead,
    bracket_codes: Vec<i64>,
    scope_pairs: Vec<(i64, i64)>,
}

/// v5 の長さ予測の入力。状態は 1 行(`[1, S, ..]`)、マスクは f32(1.0 = 有効)。
pub struct DurationInputsV5<'a> {
    /// 新しく読む文だけのテキスト状態(続きの生成でも、直前の文は含めない)。`text_ids` より長ければ後ろはパディング
    pub text_state: Tensor<3>,
    /// `text_state` の有効なトークンの ID
    pub text_ids: &'a [i64],
    /// 話者状態(先頭の要約トークンを使う)。話者なしは None
    pub speaker_state: Option<Tensor<3>>,
    /// 声の caption の状態とマスク
    pub voice: Option<(Tensor<3>, Tensor<2>)>,
    /// 話し方の caption の状態とマスク
    pub style: Option<(Tensor<3>, Tensor<2>)>,
}

/// マスクつき平均 `[1, S, D]` → `[1, 1, D]`
fn masked_mean(state: &Tensor<3>, mask: &Tensor<2>) -> Tensor<3> {
    let [b, s] = mask.dims();
    let m = mask.clone().reshape([b, s, 1]);
    let denom = m.clone().sum_dim(1).clamp_min(1.0);
    (state.clone() * m).sum_dim(1) / denom
}

impl DurationPredictorV5 {
    pub fn load(w: &Weights, cfg: &ModelConfig, dev: &Device) -> Result<Self> {
        if !cfg.use_duration_predictor {
            bail!("checkpoint has no duration predictor");
        }
        let scope_pairs = cfg.scope_token_pairs();
        if scope_pairs.is_empty() {
            bail!("the duration predictor needs <name>/</name> pairs in text_special_tokens");
        }
        let p = "duration_predictor";
        let eps = cfg.norm_eps;
        let layers = cfg.duration_layers.unwrap_or(3);
        let mut blocks = Vec::with_capacity(layers);
        for i in 0..layers {
            let b = format!("{p}.token_blocks.{i}");
            blocks.push(BlockV5 {
                norm: RmsNorm { weight: w.tensor::<1>(&format!("{b}.norm.weight"), dev)?, eps },
                w1: Linear::load(w, &format!("{b}.mlp.w1"), false, dev)?,
                w2: Linear::load(w, &format!("{b}.mlp.w2"), false, dev)?,
                w3: Linear::load(w, &format!("{b}.mlp.w3"), false, dev)?,
                modulation: Linear::load(w, &format!("{b}.modulation"), true, dev)?,
                voice_modulation: Linear::load(w, &format!("{b}.voice_modulation"), false, dev)?,
                style_modulation: Linear::load(w, &format!("{b}.style_modulation"), false, dev)?,
            });
        }
        let (_, bracket_codes) = w.i64_vec(&format!("{p}.bracket_codes"))?;
        if bracket_codes.iter().all(|&c| c == 0) {
            bail!("duration bracket code table is empty");
        }
        Ok(Self {
            null_speaker: w.tensor(&format!("{p}.null_speaker"), dev)?,
            token_input_proj: Linear::load(w, &format!("{p}.token_input_proj"), true, dev)?,
            blocks,
            token_head: HostHead::load(w, &format!("{p}.token_out_norm"), &format!("{p}.token_out_proj"), eps)?,
            scope_head: HostHead::load(w, &format!("{p}.scope_rate_norm"), &format!("{p}.scope_rate_out_proj"), eps)?,
            unit_head: HostHead::load(w, &format!("{p}.unit_out_norm"), &format!("{p}.unit_out_proj"), eps)?,
            bracket_codes,
            scope_pairs,
        })
    }

    /// `text_ids` のタグの範囲
    pub fn layout(&self, text_ids: &[i64]) -> TokenLayout {
        token_layout(text_ids, &self.bracket_codes, &self.scope_pairs)
    }

    /// `log1p(フレーム数)`
    pub fn predict_log_frames(&self, inp: &DurationInputsV5) -> Result<f32> {
        let n = inp.text_ids.len();
        let [b, s, _] = inp.text_state.dims();
        if b != 1 || n == 0 || n > s {
            bail!("duration predictor: {n} token ids for a text state of shape [{b}, {s}, ..]");
        }
        // 話者は先頭の要約トークン(無ければ学習済みの null)。caption はマスクつき平均(無ければ 0 で、変調に寄与しない)
        let speaker_vec: Tensor<3> = match &inp.speaker_state {
            Some(st) => st.clone().narrow(1, 0, 1),
            None => self.null_speaker.clone().unsqueeze::<3>(),
        };
        let voice_vec = inp.voice.as_ref().map(|(st, m)| masked_mean(st, m));
        let style_vec = inp.style.as_ref().map(|(st, m)| masked_mean(st, m));

        let mut h = self.token_input_proj.forward(inp.text_state.clone());
        for blk in &self.blocks {
            let x = h;
            let hn = blk.norm.forward(x.clone());
            let hd = hn.dims()[2];
            let mut m = blk.modulation.forward(silu(speaker_vec.clone()));
            if let Some(v) = &voice_vec {
                m = m + blk.voice_modulation.forward(silu(v.clone()));
            }
            if let Some(v) = &style_vec {
                m = m + blk.style_modulation.forward(silu(v.clone()));
            }
            let shift = m.clone().narrow(2, 0, hd);
            let scale = m.clone().narrow(2, hd, hd);
            let gate = m.narrow(2, 2 * hd, hd);
            let hn = hn * (scale + 1.0) + shift;
            let mlp = blk.w2.forward(silu(blk.w1.forward(hn.clone())) * blk.w3.forward(hn));
            h = x + gate.tanh() * mlp;
        }
        let hd = h.dims()[2];
        let host: Vec<f32> = h
            .narrow(1, 0, n)
            .try_into_data()
            .map_err(|e| anyhow::anyhow!("GPU からの読み戻しに失敗しました: {e:?}"))?
            .convert::<f32>()
            .try_to_vec::<f32>()
            .map_err(|e| anyhow::anyhow!("{e:?}"))?;
        let row = |i: usize| &host[i * hd..(i + 1) * hd];

        let layout = self.layout(inp.text_ids);
        let mut total = 0f64;
        for i in 0..n {
            if layout.silent[i] {
                continue;
            }
            let log_rate: f64 = layout.scope_source[i].iter().flatten().map(|&src| self.scope_head.forward(row(src))).sum();
            total += softplus(self.token_head.forward(row(i))) * log_rate.clamp(-MAX_LOG_RATE, MAX_LOG_RATE).exp();
        }
        // 閉じた [...] は中のトークンの平均から 1 つの長さを予測する
        let units = layout.unit.iter().flatten().max().map_or(0, |&u| u + 1);
        for u in 0..units {
            let members: Vec<usize> = (0..n).filter(|&i| layout.unit[i] == Some(u)).collect();
            let mut mean = vec![0f32; hd];
            for &i in &members {
                for (m, &x) in mean.iter_mut().zip(row(i)) {
                    *m += x;
                }
            }
            let count = members.len().max(1) as f32;
            mean.iter_mut().for_each(|m| *m /= count);
            total += softplus(self.unit_head.forward(&mean));
        }
        Ok(total.max(0.0).ln_1p() as f32)
    }
}

#[cfg(test)]
mod v5_tests {
    use super::*;

    /// ID: 1 = "[" を含む(開いたまま)、2 = "]" で始まる、3 = "[x]"(1 トークンで閉じる)、10/11 と 12/13 = 範囲タグ、他は普通
    fn layout(ids: &[i64]) -> TokenLayout {
        let mut codes = vec![0i64; 20];
        codes[1] = BRACKET_OPEN | BRACKET_INSIDE_AFTER;
        codes[2] = BRACKET_CLOSE_FIRST;
        codes[3] = BRACKET_OPEN | BRACKET_SELF_CLOSED;
        token_layout(ids, &codes, &[(10, 11), (12, 13)])
    }

    #[test]
    fn bracket_spans_become_units() {
        // a [ b c ] d [x] e
        let l = layout(&[5, 1, 6, 7, 2, 8, 3, 9]);
        // 閉じ括弧のトークンも単位に含まれる
        assert_eq!(l.unit, vec![None, Some(0), Some(0), Some(0), Some(0), None, Some(1), None]);
        assert_eq!(l.silent, vec![false, true, true, true, true, false, true, false]);
        // 閉じない "[" は普通のトークンのまま
        let l = layout(&[5, 1, 6, 7]);
        assert!(l.unit.iter().all(Option::is_none) && l.silent.iter().all(|s| !s));
    }

    #[test]
    fn scope_tags_point_at_the_innermost_open_tag() {
        // <a> x <a> y </a> z </a> w   と   </a>(対応なし)、閉じない <b>
        let l = layout(&[10, 5, 10, 6, 11, 7, 11, 8, 11, 12, 9]);
        let src: Vec<Option<usize>> = l.scope_source.iter().map(|s| s[0]).collect();
        assert_eq!(src, vec![None, Some(0), None, Some(2), None, Some(0), None, None, None, None, None]);
        assert_eq!(l.scope_source[10][1], Some(9));
        assert_eq!(l.silent, vec![true, false, true, false, true, false, true, false, true, true, false]);
    }
}
