//! テキスト(+キャプション+参照音声)から音声を作る一連の処理。
//! PyTorch 実装 `irodori_tts.inference_runtime.InferenceRuntime.synthesize` に対応する(MeanFlow と RF)。
//! このファイルは共通の型と v4 系(v4.1 Small、v4 Large)の流れ。v5 の流れは `pipeline_v5.rs`。

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use burn::tensor::{Device, Tensor, TensorData};
use rand::RngCore;
use sttts_i18n::trf;

use crate::codec::{DEFAULT_NORMALIZE_DB, DacVae};
use crate::condition::{TextConditioner, caption_inputs};
use crate::config::ModelConfig;
use crate::dit::{Conditions, Dit};
use crate::duration::{DurationInputs, DurationPredictor, DurationPredictorV5, frames_from_log};
use crate::sampler::{
    CfgGuidanceMode, RfOptions, SpeakerKvScale, SpeakerUncondMode, TSchedule, find_flattening_point, sample_euler_meanflow_padded,
    sample_euler_rf_cfg_padded, unpatchify_latent,
};
use crate::text::normalize_text;
use crate::tokenizer::Tokenizer;
use crate::watermark::{IRODORI_PAYLOAD, Watermarker};
pub use crate::weights::Precision;
use crate::weights::Weights;

/// 読み込むファイルの場所
#[derive(Debug, Clone)]
pub struct TtsPaths {
    /// モデルの重み(`model.safetensors`。量子化版はリポジトリ内のサブフォルダにある)
    pub model_weights: PathBuf,
    /// `tokenizer.json` があるディレクトリ(リポジトリの `tokenizer/`)
    pub tokenizer_dir: PathBuf,
    /// DACVAE の `weights.pth`
    pub codec_weights: PathBuf,
    /// SilentCipher の `44_1_khz/73999_iteration`(None なら透かしなし)
    pub watermark_dir: Option<PathBuf>,
}

/// 既定のモデル(Irodori-TTS v4.1 Small MF)と、組み合わせるコーデック・透かしの HF リポジトリ
pub const MODEL_REPO: &str = "Aratako/Irodori-TTS-v4.1-Small-MF";
pub const CODEC_REPO: &str = "Aratako/Semantic-DACVAE-Japanese-32dim";
pub const WATERMARK_REPO: &str = "sony/silentcipher";

/// 量子化していないモデルの重み(リポジトリ直下)
pub const MODEL_WEIGHTS: &str = "model.safetensors";

/// モデルの HF リポジトリから取るファイル(重み `weights` とトークナイザ)
pub fn model_files(weights: &str) -> [&str; 3] {
    [weights, "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json"]
}

impl TtsPaths {
    /// HF キャッシュに無いモデル(`model_repo` の `weights`)とコーデック・透かしをダウンロードして(あれば再利用して)パスを返す。
    pub fn ensure_downloaded(model_repo: &str, weights: &str, progress: &dyn Fn(&str)) -> Result<Self> {
        let model_dir = crate::hub::ensure_files(model_repo, &model_files(weights), progress)?;
        let codec_dir = crate::hub::ensure_files(CODEC_REPO, &["weights.pth"], progress)?;
        let wm = crate::hub::ensure_files(
            WATERMARK_REPO,
            &["44_1_khz/73999_iteration/enc_c.ckpt", "44_1_khz/73999_iteration/dec_c.ckpt", "44_1_khz/73999_iteration/hparams.yaml"],
            progress,
        );
        // 透かしが取れなくても合成は動く(未取得の警告つき)。取れたときだけ使う
        if let Err(e) = &wm {
            progress(&format!("警告: 透かし(SilentCipher)を取得できませんでした。透かしなしで合成します: {e:#}"));
        }
        let watermark_dir = wm.ok().map(|d| d.join("44_1_khz/73999_iteration"));
        Ok(Self {
            model_weights: model_dir.join(weights),
            tokenizer_dir: model_dir.join("tokenizer"),
            codec_weights: codec_dir.join("weights.pth"),
            watermark_dir,
        })
    }

    /// HuggingFace キャッシュ(`~/.cache/huggingface/hub`)からモデル(`model_repo` の `weights`)を探す
    pub fn from_hf_cache(model_repo: &str, weights: &str) -> Result<Self> {
        let model_dir = crate::hub::find_snapshot(model_repo, &model_files(weights)).with_context(|| format!("{model_repo} が HF キャッシュにありません"))?;
        let codec_weights = crate::codec::default_weights_path().context("DACVAE の weights.pth が HF キャッシュにありません")?;
        let watermark_dir = crate::hub::find_snapshot(WATERMARK_REPO, &["44_1_khz/73999_iteration/enc_c.ckpt"])
            .map(|d| d.join("44_1_khz/73999_iteration"));
        Ok(Self { model_weights: model_dir.join(weights), tokenizer_dir: model_dir.join("tokenizer"), codec_weights, watermark_dir })
    }
}

/// 1 回の合成の指定(原典 `SamplingRequest`。v4 系と v5 の項目を合わせたもの)。`cfg_*` 以下は RF のモデルだけで効く
/// (MeanFlow は CFG を蒸留で織り込み済みで、原典と同じく無視する)。
///
/// モデルの世代で意味を持たない入力(v5 に `caption`、v4 系に `voice_caption` / `style_caption` / 続きの生成 /
/// 複数の参照音声)は、黙って捨てずエラーにする。世代ごとの CFG の倍率(v4 系の `cfg_scale_caption`、v5 の
/// `cfg_scale_voice` / `cfg_scale_style` / `cfg_scale_tag` と `cfg_min_t_*`)は、もう一方の世代では使わない。
#[derive(Debug, Clone)]
pub struct SamplingRequest {
    /// 読み上げる文。v5 はタグを書ける(自由記述の `[...]` と、範囲の `<whisper>…</whisper>` など)
    pub text: String,
    /// v4 系: 声と話し方をまとめて書く caption(v5 は `voice_caption` と `style_caption` に分かれた)
    pub caption: Option<String>,
    /// v5: 声の caption(どんな声か)。参照音声とは同時に指定できない(原典と同じくエラー)
    pub voice_caption: Option<String>,
    /// v5: 話し方の caption(どう話すか)。参照音声とも声の caption とも組み合わせられる
    pub style_caption: Option<String>,
    /// 参照音声(WAV / FLAC)。v4 系は `no_ref` が false のとき必要
    pub ref_wav: Option<PathBuf>,
    /// v5: 複数の参照音声(1 本ずつ符号化して、この順に時間方向へつなぐ。`ref_wav` とは同時に指定できない)
    pub ref_wavs: Vec<PathBuf>,
    /// 符号化済みの参照潜在 `[1, T, latent_dim]`(`Tts::encode_reference` / `Tts::encode_references` の結果)。
    /// 指定すると参照音声の読み込みと符号化を省く(同じ声を繰り返し使うときのキャッシュ用)。
    pub ref_latent: Option<Tensor<3>>,
    /// 参照音声を使わない。v5 は参照音声を指定しなければ話者なしになるので、指定は不要
    pub no_ref: bool,
    /// v5 の続きの生成: 直前の音声で読まれた文(`continuation_wav` か `continuation_latent` と必ず組で指定する)。
    /// モデルは「この文 + `text`」を条件に、`text` の分だけを直前の音声の続きとして生成する
    pub original_text: Option<String>,
    /// v5 の続きの生成: 直前の音声(WAV / FLAC)
    pub continuation_wav: Option<PathBuf>,
    /// v5 の続きの生成: 直前の音声の潜在 `[1, T, latent_dim]`(`Tts::encode_continuation` の結果)
    pub continuation_latent: Option<Tensor<3>>,
    /// v5: トークン数の上限(None はモデルの学習時の値。超えたら切り詰めずエラー)
    pub max_text_len: Option<usize>,
    pub max_voice_len: Option<usize>,
    pub max_style_len: Option<usize>,
    /// None なら乱数で決め、`SynthResult::used_seed` に返す(PyTorch とは別の乱数列)
    pub seed: Option<u64>,
    /// None ならモデルの既定(MeanFlow 4、RF 40)
    pub num_steps: Option<usize>,
    pub duration_scale: f64,
    /// 長さを秒で指定(長さ予測を使わない)
    pub seconds: Option<f64>,
    pub min_seconds: f64,
    /// None ならモデルの上限(v4 系は 30 秒。v5 は学習時のクリップ長 60 秒で、指定してもそれを超えない)
    pub max_seconds: Option<f64>,
    pub max_ref_seconds: Option<f64>,
    pub ref_normalize_db: Option<f32>,
    pub ref_ensure_max: bool,
    pub trim_tail: bool,
    pub tail_window_size: usize,
    pub tail_std_threshold: f32,
    pub tail_mean_threshold: f32,
    /// SilentCipher の透かしを入れる(使えるときのみ)
    pub watermark: bool,
    pub cfg_scale_text: f64,
    /// v4 系: caption の倍率
    pub cfg_scale_caption: f64,
    pub cfg_scale_speaker: f64,
    /// v5: 声の caption・話し方の caption・タグの倍率
    pub cfg_scale_voice: f64,
    pub cfg_scale_style: f64,
    pub cfg_scale_tag: f64,
    /// v4 系: 指定すると text / caption / speaker の倍率をすべてこの値にする(v5 には無い。指定するとエラー)
    pub cfg_scale: Option<f64>,
    /// v5 は independent と alternating だけ(joint はエラー)
    pub cfg_guidance_mode: CfgGuidanceMode,
    /// CFG をかける時刻の範囲
    pub cfg_min_t: f64,
    pub cfg_max_t: f64,
    /// v5: 声の caption・話し方の caption・タグの CFG を始める時刻(テキストや話者より遅く始める)
    pub cfg_min_t_voice: f64,
    pub cfg_min_t_style: f64,
    pub cfg_min_t_tag: f64,
    /// 初期ノイズに掛ける倍率
    pub truncation_factor: Option<f64>,
    /// Temporal score rescaling(両方指定したときだけ効く)
    pub rescale_k: Option<f64>,
    pub rescale_sigma: Option<f64>,
    /// 話者 K/V の強調(参照音声があるときだけ効く)
    pub speaker_kv_scale: Option<f64>,
    /// 時刻がこれを下回ったら強調をやめる(None は 0.9)
    pub speaker_kv_min_t: Option<f64>,
    pub speaker_kv_max_layers: Option<usize>,
    pub speaker_uncond_mode: SpeakerUncondMode,
    /// false = linear、true = sway(`sway_coeff` を使う)
    pub t_schedule_sway: bool,
    pub sway_coeff: f64,
}

impl Default for SamplingRequest {
    fn default() -> Self {
        Self {
            text: String::new(),
            caption: None,
            voice_caption: None,
            style_caption: None,
            ref_wav: None,
            ref_wavs: Vec::new(),
            ref_latent: None,
            no_ref: false,
            original_text: None,
            continuation_wav: None,
            continuation_latent: None,
            max_text_len: None,
            max_voice_len: None,
            max_style_len: None,
            seed: None,
            num_steps: None,
            duration_scale: 1.0,
            seconds: None,
            min_seconds: 0.5,
            max_seconds: None,
            max_ref_seconds: None,
            ref_normalize_db: Some(DEFAULT_NORMALIZE_DB),
            ref_ensure_max: true,
            trim_tail: true,
            tail_window_size: 20,
            tail_std_threshold: 0.05,
            tail_mean_threshold: 0.1,
            watermark: true,
            cfg_scale_text: 3.0,
            cfg_scale_caption: 3.0,
            cfg_scale_speaker: 5.0,
            cfg_scale_voice: 3.0,
            cfg_scale_style: 5.0,
            cfg_scale_tag: 5.0,
            cfg_scale: None,
            cfg_guidance_mode: CfgGuidanceMode::Independent,
            cfg_min_t: 0.5,
            cfg_max_t: 1.0,
            cfg_min_t_voice: 0.7,
            cfg_min_t_style: 0.7,
            cfg_min_t_tag: 0.7,
            truncation_factor: None,
            rescale_k: None,
            rescale_sigma: None,
            speaker_kv_scale: None,
            speaker_kv_min_t: None,
            speaker_kv_max_layers: None,
            speaker_uncond_mode: SpeakerUncondMode::Mask,
            t_schedule_sway: false,
            sway_coeff: -1.0,
        }
    }
}

impl SamplingRequest {
    /// RF サンプラの指定へ(原典 `synthesize` の CFG 整理と `resolve_cfg_scales`)。話者条件・キャプションが
    /// 無いときはその CFG を 0 にする。
    fn rf_options(&self, steps: usize, has_speaker: bool, has_caption: bool, messages: &mut Vec<String>) -> Result<RfOptions> {
        let (mut text, mut caption, mut speaker) = (self.cfg_scale_text, self.cfg_scale_caption, self.cfg_scale_speaker);
        if let Some(all) = self.cfg_scale {
            (text, caption, speaker) = (all, all, all);
        }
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
        if !has_caption {
            caption = 0.0;
        }
        let speaker_kv = self.speaker_kv(has_speaker, messages)?;
        Ok(RfOptions {
            steps,
            cfg_scale_text: text as f32,
            cfg_scale_caption: caption as f32,
            cfg_scale_speaker: speaker as f32,
            mode: self.cfg_guidance_mode,
            cfg_min_t: self.cfg_min_t,
            cfg_max_t: self.cfg_max_t,
            truncation_factor: self.truncation_factor.map(|f| f as f32),
            rescale: self.rescale_k.zip(self.rescale_sigma).map(|(k, s)| (k as f32, s as f32)),
            speaker_kv,
            speaker_uncond: self.speaker_uncond_mode,
            schedule: self.schedule(),
        })
    }

    pub(crate) fn schedule(&self) -> TSchedule {
        if self.t_schedule_sway { TSchedule::Sway(self.sway_coeff as f32) } else { TSchedule::Linear }
    }

    /// 話者 K/V の強調の指定(原典 `resolve_speaker_kv_options`)。話者がいなければ使わない
    pub(crate) fn speaker_kv(&self, has_speaker: bool, messages: &mut Vec<String>) -> Result<Option<SpeakerKvScale>> {
        Ok(match self.speaker_kv_scale {
            Some(_) if !has_speaker => {
                messages.push(trf!(
                    "info: speaker conditioning is disabled for this request; ignoring speaker_kv_scale.",
                    "情報: この指定では話者の条件付けが無効なので、speaker_kv_scale は使いません。",
                    "信息:此请求未启用说话人条件,忽略 speaker_kv_scale。"
                ));
                None
            }
            Some(scale) => {
                ensure!(scale > 0.0, "speaker_kv_scale must be > 0, got {scale}");
                let min_t = self.speaker_kv_min_t.unwrap_or(0.9);
                ensure!((0.0..=1.0).contains(&min_t), "speaker_kv_min_t must be in [0, 1], got {min_t}");
                Some(SpeakerKvScale { scale: scale as f32, max_layers: self.speaker_kv_max_layers, min_t: min_t as f32 })
            }
            None => None,
        })
    }
}

#[derive(Debug, Clone)]
pub struct SynthResult {
    /// モノラル f32、`sample_rate` Hz
    pub audio: Vec<f32>,
    pub sample_rate: u32,
    pub used_seed: u64,
    pub messages: Vec<String>,
    /// (段階名, 秒)
    pub timings: Vec<(String, f64)>,
}

/// 合成の途中成果(参照との段階比較用)
#[derive(Default)]
pub struct Trace {
    pub text_state: Option<Tensor<3>>,
    pub speaker_state: Option<Tensor<3>>,
    /// v4 系の caption。v5 では声の caption
    pub caption_state: Option<Tensor<3>>,
    /// v5: 話し方の caption
    pub style_state: Option<Tensor<3>>,
    /// v5: モデルに渡したテキストのトークン ID(BOS つき、パディングなし)
    pub text_ids: Vec<i64>,
    /// v5(RF): 入れておくと、ステップ i をこの潜在 `[1, T, latent_dim]` から進める(参照の入力を与えて 1 ステップずつ確かめる)
    pub step_inputs: Vec<Tensor<3>>,
    /// v5(RF): 各ステップの前の潜在と、最後に最終の潜在(`step_inputs` を与えたときは、与える前の値)
    pub step_states: Vec<Tensor<3>>,
    pub duration_log_frames: Option<f32>,
    pub latent_steps: usize,
    pub latent: Option<Tensor<3>>,
    pub raw_audio: Vec<f32>,
}

/// コーデックの 1 窓の長さ(潜在フレーム。25 フレーム = 1 秒)と、前後に付ける文脈(受容野の確保に 8 以上が必要)。
/// 窓が短いと文脈の分の重複計算と起動回数が増える(B580 で 8 秒の音声が窓 25 で 0.27 秒、100 で 0.17 秒、200 で 0.14 秒)。
/// 長いほど一時メモリが増える(窓 100 で約 +0.45 GB、200 で約 +0.9 GB)ので、GPU を他と分け合える 100 にする。
pub(crate) const DECODE_WINDOW: usize = 100;
pub(crate) const DECODE_CONTEXT: usize = 8;

/// ウォームアップ用の文(トークン数・音声長・奇偶の違う長さを散らす)
const WARMUP_TEXTS: &[&str] = &[
    "あ。",
    "こんにちは。",
    "今日はいい天気ですね。",
    "えーと、明日の会議の資料を準備しておいてください。",
    "これは少し長めの文章で、途中に読点を含みながら最後まで読み上げられるかを確認します。",
];

pub struct Tts {
    pub cfg: ModelConfig,
    pub(crate) tokenizer: Tokenizer,
    pub(crate) cond: TextConditioner,
    pub(crate) dit: Dit,
    duration: Option<DurationPredictor>,
    /// v5 の長さ予測(タグを数える)
    pub(crate) duration_v5: Option<DurationPredictorV5>,
    pub(crate) codec: DacVae,
    pub(crate) watermarker: Option<Watermarker>,
    pub(crate) device: Device,
}

impl Tts {
    /// `precision` は全結合層の重みを GPU に置く精度(CPU(flex)では常に f32)
    pub fn load(paths: &TtsPaths, device: &Device, precision: Precision) -> Result<Self> {
        let w = Weights::open(&paths.model_weights)?.with_precision(precision);
        let cond = TextConditioner::load(&w, device)?;
        let cfg = cond.cfg.clone();
        // 参照音声の潜在をパッチ化する処理は未実装(v4.1 Small MF は 1)
        ensure!(cfg.latent_patch_size == 1, "latent_patch_size != 1 は未対応です({})", cfg.latent_patch_size);
        let tokenizer = Tokenizer::load(&paths.tokenizer_dir)?;
        let dit = Dit::load(&w, &cfg, device)?;
        let v5 = cfg.is_v5();
        let duration = if cfg.use_duration_predictor && !v5 { Some(DurationPredictor::load(&w, &cfg, device)?) } else { None };
        let duration_v5 = if cfg.use_duration_predictor && v5 { Some(DurationPredictorV5::load(&w, &cfg, device)?) } else { None };
        let codec = DacVae::load(&paths.codec_weights, device)?;
        let watermarker = match &paths.watermark_dir {
            Some(d) => Some(Watermarker::load(d, device)?),
            None => None,
        };
        Ok(Self { cfg, tokenizer, cond, dit, duration, duration_v5, codec, watermarker, device: device.clone() })
    }

    /// GPU のカーネルを先にコンパイルしておく(長さの違うダミー発話を数回合成して捨てる)。
    /// GPU は形状の整列クラスごとにカーネルを作るため、起動直後の数発話は 1〜数秒余計にかかる。
    /// アプリ起動時にバックグラウンドで呼ぶと、利用者の最初の発話から定常の速度になる。
    pub fn warmup(&self) -> Result<()> {
        for text in WARMUP_TEXTS {
            let req = SamplingRequest { text: (*text).to_string(), no_ref: true, seed: Some(0), ..Default::default() };
            self.synthesize(&req)?;
        }
        Ok(())
    }

    /// MeanFlow のモデルか(false なら RF か PDD。既定のステップ数と CFG の扱いが違う)
    pub fn is_meanflow(&self) -> bool {
        self.cfg.is_meanflow()
    }

    /// PDD の蒸留版(v5)なら、そのステップ数(固定。誘導は重みに蒸留済み)
    pub fn pdd_steps(&self) -> Option<usize> {
        self.dit.pdd_steps()
    }

    /// v5 のモデルか(タグ、声と話し方の caption の分離、続きの生成、複数の参照音声が使える。v4 系の `caption` は使えない)
    pub fn is_v5(&self) -> bool {
        self.cfg.is_v5()
    }

    pub fn sample_rate(&self) -> u32 {
        self.codec.sample_rate
    }

    pub fn has_watermark(&self) -> bool {
        self.watermarker.is_some()
    }

    pub fn synthesize(&self, req: &SamplingRequest) -> Result<SynthResult> {
        self.synthesize_traced(req, None, None)
    }

    /// `noise` を渡すと初期ノイズに使う(参照と比較するとき)。`trace` に途中成果を残す。
    pub fn synthesize_traced(
        &self,
        req: &SamplingRequest,
        noise: Option<Tensor<3>>,
        mut trace: Option<&mut Trace>,
    ) -> Result<SynthResult> {
        if self.cfg.is_v5() {
            return self.synthesize_v5(req, noise, trace);
        }
        // v5 だけの入力は黙って捨てない
        for (name, given) in [
            ("voice_caption", req.voice_caption.as_deref().is_some_and(|c| !c.trim().is_empty())),
            ("style_caption", req.style_caption.as_deref().is_some_and(|c| !c.trim().is_empty())),
            ("ref_wavs", !req.ref_wavs.is_empty()),
            ("original_text", req.original_text.as_deref().is_some_and(|c| !c.trim().is_empty())),
            ("continuation_wav", req.continuation_wav.is_some()),
            ("continuation_latent", req.continuation_latent.is_some()),
        ] {
            ensure!(!given, "{name} needs an Irodori-TTS v5 model (this checkpoint is v4: use caption / ref_wav)");
        }
        let max_seconds = req.max_seconds.unwrap_or(30.0);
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
        let steps = req.num_steps.unwrap_or_else(|| self.cfg.default_num_steps());
        ensure!(steps > 0, "num_steps must be > 0");
        ensure!(req.duration_scale > 0.0, "duration_scale must be > 0");
        ensure!(req.min_seconds > 0.0 && max_seconds >= req.min_seconds, "bad min/max seconds");
        let mut t0 = Instant::now();

        // --- テキスト・キャプション
        let text = normalize_text(&req.text).trim().to_string();
        ensure!(!text.is_empty(), "text became empty after normalization.");
        let (ids, mask) = self.tokenizer.batch_encode(std::slice::from_ref(&text), self.cfg.max_text_len, self.cfg.text_add_bos)?;
        // パディングは右詰めで、無効トークンは注意から完全に除外される(マスク -1e9 → 確率 0)ので、
        // 有効な先頭部分だけで計算しても結果は同じ。256 トークン固定のまま回すより桁違いに速い。
        // ただし長さは段階(バケット)に揃えてパディングする。GPU のカーネルは形状ごとに作られ、初回は
        // 1 本数百 ms かかるので、系列長を数段階に絞ると発話ごとのコンパイルがほぼ無くなる。
        let n_text = mask[0].iter().filter(|&&b| b).count().max(1);
        let nb = bucket(n_text).min(ids[0].len());
        let ids = vec![ids[0][..nb].to_vec()];
        let mask = vec![mask[0][..nb].to_vec()];
        let has_caption_text = self.cfg.use_caption_condition && req.caption.as_deref().is_some_and(|c| !c.trim().is_empty());
        let text_state = self.cond.encode_text(&ids, &mask);
        let text_mask = mask_tensor(&mask, &self.device);
        // キャプションが空なら、原典では全無効マスクで 0 になる(参照の encode_conditions.out4 は 0)ので計算を省く
        let (caption_state, caption_mask) = if has_caption_text {
            let (cids, cmask) = caption_inputs(&self.tokenizer, req.caption.as_deref(), 1, self.cond.max_caption_len(), self.cond.caption_add_bos())?;
            let n = cmask[0].iter().filter(|&&b| b).count().max(1);
            let nb = bucket(n).min(cids[0].len());
            let cids = vec![cids[0][..nb].to_vec()];
            let cmask = vec![cmask[0][..nb].to_vec()];
            let state = self.cond.encode_caption(&cids, &cmask)?;
            let mask_t = mask_tensor(&cmask, &self.device);
            (state, Some(mask_t))
        } else {
            (None, None)
        };
        if trace_stages {
            // burn は遅延実行。段階ごとの時間を測るため、トレース時だけ読み戻して実行を完了させる
            let _ = text_state.clone().into_data();
            lap("text_encode", &mut t0);
            if let Some(c) = &caption_state {
                let _ = c.clone().into_data();
                lap("caption_encode", &mut t0);
            }
        }
        lap("text_conditions", &mut t0);

        // --- 話者(参照音声)
        let (speaker_state, speaker_mask, has_speaker) = if self.dit.has_speaker_condition() {
            if req.no_ref {
                // 全無効の話者トークンは注意から除外されるので、DiT には渡さない(結果は同じ)
                (None, None, false)
            } else {
                let latent = match &req.ref_latent {
                    Some(l) => l.clone(),
                    None => {
                        let path = req.ref_wav.as_deref().context("参照音声(ref_wav)を指定するか、no_ref を true にしてください")?;
                        self.encode_reference(path, req, &mut messages)?
                    }
                };
                let steps = latent.dims()[1];
                ensure!(steps > 0, "Reference latent length became zero.");
                let mask = Tensor::<2>::ones([1, steps], &self.device);
                let (s, m) = self.dit.encode_speaker(Some((latent, mask)), 1)?;
                (Some(s), Some(m), true)
            }
        } else {
            (None, None, false)
        };
        if let (true, Some(sp)) = (trace_stages, &speaker_state) {
            let _ = sp.clone().into_data();
        }
        lap("prepare_reference", &mut t0);

        // --- 長さ
        let hop = self.codec.hop;
        let sr = self.codec.sample_rate;
        let (latent_steps, target_samples) = if let Some(sec) = req.seconds {
            ensure!(sec > 0.0, "seconds must be > 0 when provided");
            let clamped = sec.clamp(req.min_seconds, max_seconds);
            if (clamped - sec).abs() > f64::EPSILON {
                messages.push(trf!(
                    "warning: manual duration {sec:.3}s was clamped to {clamped:.3}s.",
                    "警告: 指定の長さ {sec:.3} 秒を {clamped:.3} 秒に収めました。",
                    "警告:指定时长 {sec:.3} 秒已限制为 {clamped:.3} 秒。"
                ));
            }
            let target = ((clamped * sr as f64) as usize).max(1);
            (target.div_ceil(hop), target)
        } else if let Some(dp) = &self.duration {
            let speaker = speaker_state
                .clone()
                .unwrap_or_else(|| Tensor::<3>::zeros([1, 1, self.cfg.speaker_dim.unwrap_or(768)], &self.device));
            let (caption, dur_caption_mask) = match (&caption_state, &caption_mask) {
                (Some(c), Some(m)) => (c.clone(), m.clone()),
                _ => (
                    Tensor::<3>::zeros([1, 1, self.cfg.caption_dim.unwrap_or(512)], &self.device),
                    Tensor::<2>::zeros([1, 1], &self.device),
                ),
            };
            let inputs = DurationInputs {
                text_state: text_state.clone(),
                text_mask: text_mask.clone(),
                speaker_state: speaker,
                has_speaker: Tensor::<1>::from_data(TensorData::new(vec![if has_speaker { 1.0f32 } else { 0.0 }], vec![1]), &self.device),
                caption_state: caption,
                caption_mask: dur_caption_mask,
                has_caption: Tensor::<1>::from_data(TensorData::new(vec![if has_caption_text { 1.0f32 } else { 0.0 }], vec![1]), &self.device),
            };
            if trace_stages {
                let _ = inputs.has_caption.clone().into_data();
                lap("  duration inputs upload", &mut t0);
            }
            let pred_t = dp.predict_log_frames(&inputs);
            if trace_stages {
                lap("  duration graph build", &mut t0);
            }
            let pred = to_host(pred_t)?[0];
            if let Some(t) = trace.as_deref_mut() {
                t.duration_log_frames = Some(pred);
            }
            let frames = frames_from_log(pred, req.duration_scale, req.min_seconds, max_seconds, sr as usize, hop);
            let (predicted, seconds) = (pred.exp_m1(), (frames * hop) as f64 / sr as f64);
            messages.push(trf!(
                "info: predicted duration frames={predicted:.1}, using_frames={frames} ({seconds:.3}s).",
                "情報: 予測した長さは {predicted:.1} フレーム、使うのは {frames} フレーム({seconds:.3} 秒)。",
                "信息:预测时长 {predicted:.1} 帧,使用 {frames} 帧({seconds:.3} 秒)。"
            ));
            (frames, frames * hop)
        } else {
            let target = 30 * sr as usize;
            (target.div_ceil(hop), target)
        };
        lap("predict_duration", &mut t0);

        // --- サンプリング
        let used_seed = req.seed.unwrap_or_else(|| rand::rng().next_u64() >> 1);
        let cond = Conditions {
            text_state: text_state.clone(),
            text_mask,
            speaker_state: speaker_state.clone(),
            speaker_mask,
            caption_state: caption_state.clone(),
            caption_mask,
            style_state: None,
            style_mask: None,
            prefix: None,
        };
        let patch = self.cfg.latent_patch_size;
        let patched_steps = latent_steps.div_ceil(patch);
        let padded_steps = bucket(patched_steps);
        let z_patched = if self.cfg.is_meanflow() {
            messages.push(trf!(
                "info: MeanFlow checkpoint uses fused training-time CFG with {steps} NFE; runtime CFG and RF sampler controls are ignored.",
                "情報: MeanFlow のモデルは学習時に組み込んだ CFG で {steps} 回評価します。実行時の CFG と RF サンプラの設定は使いません。",
                "信息:MeanFlow 模型使用训练时融合的 CFG,评估 {steps} 次;忽略运行时 CFG 和 RF 采样器设置。"
            ));
            sample_euler_meanflow_padded(&self.dit, &cond, patched_steps, padded_steps, steps, noise, used_seed)?
        } else {
            let opts = req.rf_options(steps, has_speaker, has_caption_text, &mut messages)?;
            sample_euler_rf_cfg_padded(&self.dit, &cond, patched_steps, padded_steps, &opts, noise, used_seed)?
        }
        .narrow(1, 0, patched_steps);
        let z = unpatchify_latent(z_patched, patch, self.cfg.latent_dim);
        let z = z.narrow(1, 0, latent_steps);
        let z_host = to_host(z.clone())?;
        lap(if self.cfg.is_meanflow() { "sample_meanflow" } else { "sample_rf" }, &mut t0);

        // --- デコード・末尾トリム
        // 窓ごとにデコードする(ピークメモリが一定になり、同じ形状のカーネルを使い回せる。全体版との差は 1e-7 級)
        let audio_t = self.codec.decode_latent_windowed(z.clone(), DECODE_WINDOW, DECODE_CONTEXT);
        let mut audio = to_host(audio_t)?;
        let mut max_samples = target_samples.min(audio.len());
        if req.trim_tail {
            let fp = find_flattening_point(
                &z_host,
                latent_steps,
                self.cfg.latent_dim,
                req.tail_window_size.max(1),
                req.tail_std_threshold,
                req.tail_mean_threshold,
            );
            let flat = fp * hop;
            if flat > 0 {
                max_samples = max_samples.min(flat);
            }
        }
        audio.truncate(max_samples);
        lap("decode_latent", &mut t0);

        if let Some(t) = trace {
            t.text_state = Some(text_state);
            t.speaker_state = speaker_state;
            t.caption_state = caption_state;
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

    /// 参照音声 → DACVAE 潜在 `[1, T, latent_dim]`(最大長でトリム)
    pub fn encode_reference(&self, path: &Path, req: &SamplingRequest, messages: &mut Vec<String>) -> Result<Tensor<3>> {
        let max_ref_seconds = req.max_ref_seconds.or(self.cfg.ref_max_seconds).unwrap_or(30.0);
        let (channels, sr) = load_audio(path)?;
        let n = channels[0].len();
        ensure!(n > 0, "empty reference audio: {}", path.display());
        let mut keep = n;
        if max_ref_seconds > 0.0 {
            let max_samples = ((max_ref_seconds * sr as f64) as usize).max(1);
            if n > max_samples {
                let (from, to) = (n as f64 / sr as f64, max_samples as f64 / sr as f64);
                messages.push(trf!(
                    "warning: reference audio exceeds max_ref_seconds ({max_ref_seconds}s). Trimming from {from:.2}s to {to:.2}s.",
                    "警告: 参照音声が max_ref_seconds({max_ref_seconds} 秒)を超えているので、{from:.2} 秒から {to:.2} 秒に切り詰めます。",
                    "警告:参考音频超过 max_ref_seconds({max_ref_seconds} 秒),从 {from:.2} 秒截短到 {to:.2} 秒。"
                ));
                keep = max_samples;
            }
        }
        let c = channels.len();
        let mut flat = Vec::with_capacity(c * keep);
        for ch in &channels {
            flat.extend_from_slice(&ch[..keep]);
        }
        let wav = Tensor::<3>::from_data(TensorData::new(flat, vec![1, c, keep]), &self.device);
        let mut latent = self.codec.encode_waveform(wav, sr, req.ref_normalize_db, req.ref_ensure_max)?;
        if max_ref_seconds > 0.0 {
            let max_steps = ((max_ref_seconds * self.codec.sample_rate as f64 / self.codec.hop as f64).ceil() as usize).max(1);
            let t = latent.dims()[1];
            if t > max_steps {
                messages.push(trf!(
                    "warning: reference latent steps ({t}) exceed max_ref_seconds bound ({max_steps} steps). Trimming.",
                    "警告: 参照音声の潜在のフレーム数({t})が max_ref_seconds の上限({max_steps})を超えているので、切り詰めます。",
                    "警告:参考音频的潜在帧数({t})超过 max_ref_seconds 上限({max_steps}),将截短。"
                ));
                latent = latent.narrow(1, 0, max_steps);
            }
        }
        Ok(latent)
    }
}

/// 系列長を数段階に丸める(1.33〜1.5 倍刻み)。計算量の増加は最大 1.5 倍で、形状の種類は対数で済む。
pub(crate) fn bucket(n: usize) -> usize {
    const STEPS: &[usize] = &[16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024];
    STEPS.iter().copied().find(|&b| b >= n).unwrap_or_else(|| n.div_ceil(256) * 256)
}

/// GPU のテンソルをホストへ読み戻す(デバイスの異常はパニックにせず `Err` で返す)。
pub(crate) fn to_host<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>> {
    t.try_into_data()
        .map_err(|e| anyhow::anyhow!("GPU からの読み戻しに失敗しました: {e:?}"))?
        .convert::<f32>()
        .try_to_vec::<f32>()
        .map_err(|e| anyhow::anyhow!("GPU からの読み戻しに失敗しました: {e:?}"))
}

pub(crate) fn mask_tensor(mask: &[Vec<bool>], device: &Device) -> Tensor<2> {
    let b = mask.len();
    let s = mask.first().map_or(0, Vec::len);
    let data: Vec<f32> = mask.iter().flat_map(|r| r.iter().map(|&x| if x { 1.0 } else { 0.0 })).collect();
    Tensor::<2>::from_data(TensorData::new(data, vec![b, s]), device)
}

/// WAV / FLAC を読み、チャンネルごとの f32 サンプルとサンプルレートを返す。
pub fn load_audio(path: &Path) -> Result<(Vec<Vec<f32>>, u32)> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
    match ext.as_str() {
        "wav" => {
            let mut r = hound::WavReader::open(path).with_context(|| format!("open {}", path.display()))?;
            let spec = r.spec();
            let ch = spec.channels as usize;
            let samples: Vec<f32> = match spec.sample_format {
                hound::SampleFormat::Float => r.samples::<f32>().collect::<Result<_, _>>()?,
                hound::SampleFormat::Int => {
                    let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
                    r.samples::<i32>().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?
                }
            };
            Ok((deinterleave(&samples, ch), spec.sample_rate))
        }
        "flac" => {
            let mut r = claxon::FlacReader::open(path).with_context(|| format!("open {}", path.display()))?;
            let info = r.streaminfo();
            let scale = 1.0 / (1u64 << (info.bits_per_sample - 1)) as f32;
            let samples: Vec<f32> = r.samples().map(|s| s.map(|v| v as f32 * scale)).collect::<Result<_, _>>()?;
            Ok((deinterleave(&samples, info.channels as usize), info.sample_rate))
        }
        other => bail!("unsupported reference audio format: .{other} (wav / flac)"),
    }
}

fn deinterleave(samples: &[f32], channels: usize) -> Vec<Vec<f32>> {
    let channels = channels.max(1);
    let mut out = vec![Vec::with_capacity(samples.len() / channels); channels];
    for frame in samples.chunks_exact(channels) {
        for (c, v) in frame.iter().enumerate() {
            out[c].push(*v);
        }
    }
    out
}
