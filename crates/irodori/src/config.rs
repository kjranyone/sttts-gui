//! チェックポイント(safetensors のメタデータ)から読むモデル設定。

use anyhow::{Context, Result};
use serde::Deserialize;

use crate::weights::Weights;

/// `config_json`。使うものだけを定義し、未知の項目は無視する。
///
/// v4 系(v4.1 Small、v4 Large)と v5 で項目が違う。v5 は条件が常に 5 つ(テキスト・話者・声の caption・
/// 話し方の caption・直前の音声)あり、v4 の `use_*_condition` や `latent_patch_size` を持たないので、
/// それらは v5 の値(あり / 1)を既定にする。v5 かどうかは [`ModelConfig::is_v5`]。
#[derive(Debug, Clone, Deserialize)]
pub struct ModelConfig {
    /// `rf_velocity`(40 ステップ前後 + CFG)か `meanflow`(数ステップ、CFG は蒸留で織り込み済み)。
    /// RF のチェックポイントは項目自体を持たない(原典の既定値)。
    #[serde(default = "rf_velocity")]
    pub flow_parameterization: String,
    pub latent_dim: usize,
    #[serde(default = "one")]
    pub latent_patch_size: usize,
    pub model_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub mlp_ratio: f64,
    #[serde(default)]
    pub text_mlp_ratio: Option<f64>,
    #[serde(default)]
    pub speaker_mlp_ratio: Option<f64>,
    pub text_vocab_size: usize,
    pub text_add_bos: bool,
    /// v5 で語彙の後ろに足した制御トークン(`<whisper>` など範囲タグの開始・終了)。ID は `text_vocab_size` から順
    #[serde(default)]
    pub text_special_tokens: Vec<String>,
    #[serde(default = "pretrained")]
    pub text_encoder_type: String,
    #[serde(default)]
    pub pretrained_projector_type: Option<String>,
    #[serde(default)]
    pub pretrained_projector_hidden_ratio: Option<f64>,
    pub text_dim: usize,
    #[serde(default = "yes")]
    pub use_caption_condition: bool,
    #[serde(default)]
    pub caption_add_bos: Option<bool>,
    #[serde(default)]
    pub caption_dim: Option<usize>,
    #[serde(default = "yes")]
    pub use_speaker_condition: bool,
    #[serde(default)]
    pub speaker_dim: Option<usize>,
    #[serde(default)]
    pub speaker_layers: Option<usize>,
    #[serde(default)]
    pub speaker_heads: Option<usize>,
    #[serde(default)]
    pub speaker_patch_size: Option<usize>,
    pub timestep_embed_dim: usize,
    pub adaln_rank: usize,
    pub norm_eps: f64,
    pub use_duration_predictor: bool,
    #[serde(default)]
    pub duration_aux_dim: Option<usize>,
    #[serde(default)]
    pub duration_hidden_dim: Option<usize>,
    #[serde(default)]
    pub duration_layers: Option<usize>,
    #[serde(default)]
    pub duration_attention_heads: Option<usize>,
    #[serde(default)]
    pub duration_architecture: Option<String>,
    #[serde(default)]
    pub duration_token_init_frames: Option<f64>,
    #[serde(default)]
    pub duration_speaker_fusion: Option<String>,
    #[serde(default)]
    pub duration_caption_fusion: Option<String>,
    #[serde(default)]
    pub duration_caption_pooling: Option<String>,
    #[serde(default)]
    pub duration_bracket_init_frames: Option<f64>,
    pub max_text_len: usize,
    #[serde(default)]
    pub max_caption_len: Option<usize>,
    /// v5: 声の caption・話し方の caption のトークン数の上限
    #[serde(default)]
    pub max_voice_len: Option<usize>,
    #[serde(default)]
    pub max_style_len: Option<usize>,
    #[serde(default)]
    pub ref_max_seconds: Option<f64>,
    /// v5: 直前の音声(続きの生成)のエンコーダ。v4 系には無い
    #[serde(default)]
    pub prefix_dim: Option<usize>,
    #[serde(default)]
    pub prefix_layers: Option<usize>,
    #[serde(default)]
    pub prefix_heads: Option<usize>,
    #[serde(default)]
    pub prefix_mlp_ratio: Option<f64>,
    #[serde(default)]
    pub prefix_patch_size: Option<usize>,
    /// v5: 学習時の切り出し方(1 回に生成できる長さ・続きの生成で渡せる長さの上限でもある)
    #[serde(default)]
    pub sampling: Option<ClipLimits>,
}

/// 原典 `SamplingConfig` のうち推論で使うもの(単位は潜在フレーム。25 フレーム = 1 秒)
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct ClipLimits {
    /// 1 回に生成できる最長(直前の音声を渡すときは、それと合わせた長さ)
    #[serde(default = "clip_frames")]
    pub max_clip_frames: usize,
    /// 続きの生成で渡す直前の音声の最長
    #[serde(default = "clip_frames")]
    pub max_prefix_frames: usize,
    /// 続きの生成でも必ず生成に残す長さ
    #[serde(default = "min_frames")]
    pub min_frames: usize,
}

impl Default for ClipLimits {
    fn default() -> Self {
        Self { max_clip_frames: clip_frames(), max_prefix_frames: clip_frames(), min_frames: min_frames() }
    }
}

fn clip_frames() -> usize {
    1500
}

fn min_frames() -> usize {
    25
}

fn rf_velocity() -> String {
    "rf_velocity".into()
}

fn pretrained() -> String {
    "pretrained".into()
}

fn one() -> usize {
    1
}

fn yes() -> bool {
    true
}

impl ModelConfig {
    pub fn from_weights(w: &Weights) -> Result<Self> {
        let json = w.metadata("config_json").context("config_json metadata missing")?;
        serde_json::from_str(json).context("parse config_json")
    }

    /// DiT が扱う潜在の次元(パッチ化後)
    pub fn patched_latent_dim(&self) -> usize {
        self.latent_dim * self.latent_patch_size
    }

    /// v5 の構造か(caption 専用のバックボーン、声と話し方の caption の分離、直前の音声のエンコーダ、タグ)
    pub fn is_v5(&self) -> bool {
        self.prefix_dim.is_some()
    }

    /// v5 の切り出しの上限(v4 系では None)
    pub fn clip_limits(&self) -> Option<ClipLimits> {
        self.is_v5().then(|| self.sampling.unwrap_or_default())
    }

    /// 制御トークンを含めた語彙の大きさ
    pub fn text_vocab_size_resolved(&self) -> usize {
        self.text_vocab_size + self.text_special_tokens.len()
    }

    /// 範囲タグの (開始 ID, 終了 ID)。`<name>` に対応する `</name>` があるものだけ(原典 `scope_token_pairs`)
    pub fn scope_token_pairs(&self) -> Vec<(i64, i64)> {
        let id = |t: &str| self.text_special_tokens.iter().position(|x| x == t).map(|i| (self.text_vocab_size + i) as i64);
        self.text_special_tokens
            .iter()
            .filter(|t| t.starts_with('<') && !t.starts_with("</") && t.ends_with('>'))
            .filter_map(|t| Some((id(t)?, id(&format!("</{}", &t[1..]))?)))
            .collect()
    }

    pub fn is_meanflow(&self) -> bool {
        self.flow_parameterization.eq_ignore_ascii_case("meanflow")
    }

    /// サンプラの既定のステップ数(原典 `InferenceRuntime.synthesize` と同じ: MeanFlow 4、RF 40)
    pub fn default_num_steps(&self) -> usize {
        if self.is_meanflow() { 4 } else { 40 }
    }
}
