//! v5 Small(RF + CFG、タグ・声と話し方の caption・続きの生成)を PyTorch の参照出力
//! (`tools/reference/v5/dump_irodori_v5_ref.py`)と突き合わせる(CPU, fp32)。
//! ケースは VA〜VE(素のテキスト / タグ + 声と話し方 / 参照音声 + 話し方 + タグ / alternating・sway・話者 K/V 強調・
//! rescale・truncation・参照音声 2 本 / 続きの生成)。v5 Small MF(MeanFlow、`--mf` で出力)は MA / MB / MC / ME
//! (素のテキスト / タグ + 話し方 / 参照音声 + 話し方 + タグ / 続きの生成)。DeNA の PDD 蒸留版(`--pdd4` / `--pdd2`)は
//! 4 ステップ版が PA / PB / PC / PE(素のテキスト / タグ + 声と話し方 / 参照音声 + 話し方 + タグ / 続きの生成)、
//! 2 ステップ版が TB / TC。CPU(flex)は遅いので `--release` で。

use std::path::PathBuf;
use std::time::Instant;

use burn::tensor::{Device, Tensor, TensorData};
use irodori::config::ModelConfig;
use irodori::dit::{Conditions, Dit, PrefixCondition};
use irodori::pipeline::{Precision, SamplingRequest, Trace, Tts, TtsPaths};
use irodori::sampler::CfgGuidanceMode;
use irodori::testing::{self, assert_close, device, to_vec};
use irodori::weights::Weights;

const MODEL_REPO: &str = "Aratako/Irodori-TTS-v5-Small";
const CASES: &str = "VA,VB,VC,VD,VE";

fn setup() -> Option<(PathBuf, Weights, PathBuf, Device)> {
    let Some((dir, r)) = testing::named_refs("IRODORI_V5_REF_DIR", "irodori-ref-v5") else {
        eprintln!("skip: no v5 reference outputs (run tools/reference/v5/dump_irodori_v5_ref.py)");
        return None;
    };
    let Some(ckpt) = testing::hf_snapshot(MODEL_REPO) else {
        eprintln!("skip: {MODEL_REPO} is not in the Hugging Face cache");
        return None;
    };
    Some((dir, r, ckpt, device()))
}

fn cases() -> Vec<String> {
    std::env::var("IRODORI_V5_CASES").unwrap_or_else(|_| CASES.into()).split(',').map(str::to_string).collect()
}

fn t3(r: &Weights, key: &str, dev: &Device) -> Tensor<3> {
    r.tensor::<3>(key, dev).unwrap_or_else(|e| panic!("{key}: {e}"))
}

/// bool のマスク → f32(1.0 / 0.0)
fn mask(r: &Weights, key: &str, dev: &Device) -> Tensor<2> {
    let (shape, v) = r.i64_vec(key).unwrap_or_else(|e| panic!("{key}: {e}"));
    Tensor::<2>::from_data(TensorData::new(v.iter().map(|&x| x as f32).collect::<Vec<_>>(), shape), dev)
}

/// 参照の `Conditions`(`<prefix>.text` など)から条件を組む。無効な条件もマスクつきでそのまま渡す
fn conditions(r: &Weights, prefix: &str, dev: &Device) -> Conditions {
    let k = |name: &str| format!("{prefix}.{name}");
    let (shape, positions) = r.i64_vec(&k("prefix_positions")).unwrap();
    let (_, start) = r.i64_vec(&k("target_start")).unwrap();
    Conditions {
        text_state: t3(r, &k("text"), dev),
        text_mask: mask(r, &k("text_mask"), dev),
        speaker_state: Some(t3(r, &k("speaker"), dev)),
        speaker_mask: Some(mask(r, &k("speaker_mask"), dev)),
        caption_state: Some(t3(r, &k("voice"), dev)),
        caption_mask: Some(mask(r, &k("voice_mask"), dev)),
        style_state: Some(t3(r, &k("style"), dev)),
        style_mask: Some(mask(r, &k("style_mask"), dev)),
        prefix: Some(PrefixCondition {
            state: t3(r, &k("prefix"), dev),
            mask: mask(r, &k("prefix_mask"), dev),
            positions: positions[..shape[1]].iter().map(|&p| p as usize).collect(),
            frames: start[0] as usize,
        }),
    }
}

fn load_dit(ckpt: &std::path::Path, dev: &Device) -> Dit {
    let w = Weights::open(ckpt.join("model.safetensors")).unwrap();
    let cfg = ModelConfig::from_weights(&w).unwrap();
    assert!(cfg.is_v5());
    Dit::load(&w, &cfg, dev).unwrap()
}

/// 参照音声と直前の音声のエンコーダ(端数のパッチを 0 で埋めて残す v5 のまとめ方)
#[test]
fn v5_latent_encoders_match_pytorch() {
    let Some((_, r, ckpt, dev)) = setup() else { return };
    let dit = load_dit(&ckpt, &dev);
    // 参照音声 1 本(75 フレーム → 19 パッチ + 平均トークン)
    let latent = t3(&r, "VC.codec_encode.out.0", &dev);
    let [_, frames, _] = latent.dims();
    let (st, mk) = dit.encode_speaker(Some((latent, Tensor::<2>::ones([1, frames], &dev))), 1).unwrap();
    assert_close("VC speaker state", &to_vec(st), &to_vec(t3(&r, "VC.encode_conditions.0.speaker", &dev)), 1e-4);
    assert_eq!(to_vec(mk), to_vec(mask(&r, "VC.encode_conditions.0.speaker_mask", &dev)));
    // 直前の音声(58 フレーム → 15 パッチ、位置は 0, 4, 8, ..)
    let latent = t3(&r, "VE.encode_prefix.in.latent", &dev);
    let p = dit.encode_prefix(latent).unwrap();
    assert_close("VE prefix state", &to_vec(p.state), &to_vec(t3(&r, "VE.encode_prefix.out.state", &dev)), 1e-4);
    let (_, want_pos) = r.i64_vec("VE.encode_prefix.out.positions").unwrap();
    assert_eq!(p.positions.iter().map(|&x| x as i64).collect::<Vec<_>>(), want_pos);
    assert_eq!(p.frames as i64, r.i64_vec("VE.encode_prefix.out.target_start").unwrap().1[0]);
}

/// 参照音声 2 本(VD): codec のエンコードを 1 本ずつ、話者エンコーダを参照の潜在(2 本をつないだもの)から確かめる。
/// 通しのテストでは codec の誤差が話者エンコーダで重なるので、段ごとに分けて見る
#[test]
fn v5_two_references_match_pytorch_per_stage() {
    let Some((_, r, ckpt, dev)) = setup() else { return };
    let Some(codec) = irodori::codec::default_weights_path().and_then(|p| irodori::codec::DacVae::load(p, &dev).ok()) else {
        eprintln!("skip: codec weights are not in the Hugging Face cache");
        return;
    };
    let mut pieces = Vec::new();
    for n in 0..2 {
        let wav = t3(&r, &format!("VD.codec_encode.in.{n}"), &dev);
        let want = t3(&r, &format!("VD.codec_encode.out.{n}"), &dev);
        let got = codec.encode_waveform(wav, 24000, Some(irodori::codec::DEFAULT_NORMALIZE_DB), true).unwrap();
        assert_close(&format!("VD codec encode {n}"), &to_vec(got), &to_vec(want.clone()), 1e-4);
        pieces.push(want);
    }
    let latent = Tensor::cat(pieces, 1);
    let [_, frames, _] = latent.dims();
    let (st, _) = load_dit(&ckpt, &dev).encode_speaker(Some((latent, Tensor::<2>::ones([1, frames], &dev))), 1).unwrap();
    assert_close("VD speaker state (reference latents)", &to_vec(st), &to_vec(t3(&r, "VD.encode_conditions.1.speaker", &dev)), 1e-4);
}

/// DiT 単体: 参照の条件(CFG の枝をまとめたバッチ)と入力から、速度が一致する
#[test]
fn v5_velocity_matches_pytorch() {
    let Some((_, r, ckpt, dev)) = setup() else { return };
    let dit = load_dit(&ckpt, &dev);
    // VD は話者 K/V の強調が条件の外(K/V キャッシュ)に掛かっているので、全体のテストで確かめる
    let cases: Vec<String> = cases().into_iter().filter(|c| c != "VD").collect();
    check_velocity(&r, &dit, &cases, &dev);
}

/// 参照に残った DiT の呼び出しのうち、条件のまとまりごとに最初とその次の 1 回を、同じ条件と入力で計算して比べる
fn check_velocity(r: &Weights, dit: &Dit, cases: &[String], dev: &Device) {
    for case in cases {
        let mut seen = std::collections::HashSet::new();
        for n in 0.. {
            let Ok((_, bundle)) = r.i64_vec(&format!("{case}.velocity.bundle.{n}")) else { break };
            // 条件のまとまりごとに最初と、その次の 1 回(時刻が違う)だけ
            if !seen.insert((bundle[0], n > 0 && seen.contains(&(bundle[0], false)))) {
                continue;
            }
            let cond = conditions(r, &format!("{case}.velocity.cond{}", bundle[0]), dev);
            let x_t = t3(r, &format!("{case}.velocity.in.x_t.{n}"), dev);
            let t = r.tensor::<1>(&format!("{case}.velocity.in.t.{n}"), dev).unwrap();
            let t0 = Instant::now();
            let out = dit.forward_with_encoded_conditions(x_t, t, None, &cond, None).unwrap();
            let want = to_vec(t3(r, &format!("{case}.velocity.out.{n}"), dev));
            assert_close(&format!("{case} velocity.{n} batch={} ({:.2?})", cond.batch(), t0.elapsed()), &to_vec(out), &want, 1e-4);
        }
    }
}

const TEXT: &str = "こんにちは、よろしくお願いします。";
const TAGGED: &str = "[calm, matter-of-fact]手続きは以上です。[pause]<whisper>ここだけの話だよ。</whisper>";
const VOICE: &str = "落ち着いた低めの女性の声。";
const STYLE: &str = "ゆっくりと、丁寧に話す。";

/// `dump_irodori_v5_ref.py` の RF_CASES と同じ指定
fn case_request(case: &str, dir: &std::path::Path) -> SamplingRequest {
    let mut r = SamplingRequest { text: TAGGED.into(), num_steps: Some(6), ..Default::default() };
    match case {
        "VA" => {
            r.text = TEXT.into();
            r.seed = Some(40);
        }
        "VB" => {
            r.seed = Some(41);
            r.voice_caption = Some(VOICE.into());
            r.style_caption = Some(STYLE.into());
        }
        "VC" => {
            r.seed = Some(42);
            r.style_caption = Some(STYLE.into());
            r.ref_wav = Some(dir.join("ref.wav"));
        }
        "VD" => {
            r.seed = Some(43);
            r.num_steps = Some(8);
            r.style_caption = Some(STYLE.into());
            r.ref_wavs = vec![dir.join("ref.wav"), dir.join("ref2.wav")];
            r.cfg_guidance_mode = CfgGuidanceMode::Alternating;
            r.t_schedule_sway = true;
            r.sway_coeff = -0.5;
            r.speaker_kv_scale = Some(1.3);
            r.speaker_kv_min_t = Some(0.7);
            r.speaker_kv_max_layers = Some(4);
            r.rescale_k = Some(1.1);
            r.rescale_sigma = Some(0.5);
            r.truncation_factor = Some(0.9);
            r.cfg_min_t = 0.3;
            r.cfg_min_t_style = 0.6;
            r.cfg_min_t_tag = 0.8;
        }
        "VE" => {
            r.text = "そして、次の話です。".into();
            r.original_text = Some(TEXT.into());
            r.continuation_wav = Some(dir.join("prefix.wav"));
            r.seed = Some(44);
            r.cfg_scale_tag = 3.0;
            r.cfg_min_t_tag = 0.5;
        }
        // MF_CASES(ステップ数はモデルの既定)
        "MA" => {
            r.text = TEXT.into();
            r.num_steps = None;
            r.seed = Some(50);
        }
        "MB" => {
            r.num_steps = None;
            r.seed = Some(51);
            r.style_caption = Some(STYLE.into());
        }
        "MC" => {
            r.num_steps = None;
            r.seed = Some(52);
            r.style_caption = Some(STYLE.into());
            r.ref_wav = Some(dir.join("ref.wav"));
        }
        "ME" => {
            r.text = "そして、次の話です。".into();
            r.original_text = Some(TEXT.into());
            r.continuation_wav = Some(dir.join("prefix.wav"));
            r.num_steps = None;
            r.seed = Some(53);
        }
        // INT8_CASES
        "IA" => {
            r.seed = Some(60);
            r.voice_caption = Some(VOICE.into());
            r.style_caption = Some(STYLE.into());
        }
        "IC" => {
            r.seed = Some(61);
            r.style_caption = Some(STYLE.into());
            r.ref_wav = Some(dir.join("ref.wav"));
        }
        "IE" => {
            r.text = "そして、次の話です。".into();
            r.original_text = Some(TEXT.into());
            r.continuation_wav = Some(dir.join("prefix.wav"));
            r.seed = Some(62);
            r.cfg_scale_tag = 3.0;
            r.cfg_min_t_tag = 0.5;
        }
        // PDD4_CASES / PDD2_CASES(ステップ数はモデルで決まる)
        "PA" => {
            r.text = TEXT.into();
            r.num_steps = None;
            r.seed = Some(70);
        }
        "PB" | "TB" => {
            r.num_steps = None;
            r.seed = Some(if case == "PB" { 71 } else { 81 });
            r.voice_caption = Some(VOICE.into());
            r.style_caption = Some(STYLE.into());
        }
        "PC" | "TC" => {
            r.num_steps = None;
            r.seed = Some(if case == "PC" { 72 } else { 82 });
            r.style_caption = Some(STYLE.into());
            r.ref_wav = Some(dir.join("ref.wav"));
        }
        "PE" => {
            r.text = "そして、次の話です。".into();
            r.original_text = Some(TEXT.into());
            r.continuation_wav = Some(dir.join("prefix.wav"));
            r.num_steps = None;
            r.seed = Some(73);
        }
        other => panic!("unknown case {other}"),
    }
    r
}

/// 先頭 `n` トークンぶん(パディングを除く)
fn head(t: Tensor<3>, n: usize) -> Vec<f32> {
    to_vec(t.narrow(1, 0, n))
}

/// テキスト → 音声(初期ノイズを注入)。トークン ID、各条件の状態、長さ予測、全ステップの CFG を通した最終潜在、
/// 最終音声(透かし入り)が一致する
#[test]
fn v5_end_to_end_matches_pytorch() {
    let Some((dir, r, ckpt, dev)) = setup() else { return };
    end_to_end(&dir, &r, &ckpt.join("model.safetensors"), &dev, false, &cases());
}

/// 参照出力と、重みが HF キャッシュにそろっているスナップショット
fn variant(env: &str, ref_dir: &str, flag: &str, repo: &str, weights: &str) -> Option<(PathBuf, Weights, PathBuf)> {
    let Some((dir, r)) = testing::named_refs(env, ref_dir) else {
        eprintln!("skip: no reference outputs in {ref_dir} (run tools/reference/v5/dump_irodori_v5_ref.py {flag})");
        return None;
    };
    let Some(ckpt) = irodori::hub::find_snapshot(repo, &[weights]) else {
        eprintln!("skip: {repo} is not in the Hugging Face cache");
        return None;
    };
    Some((dir, r, ckpt))
}

/// v5 Small MF(MeanFlow、CFG なし)。声の caption は蒸留で使っていないので拒否する
#[test]
fn v5_meanflow_end_to_end_matches_pytorch() {
    let Some((dir, r, ckpt)) = variant("IRODORI_V5_MF_REF_DIR", "irodori-ref-v5-mf", "--mf", "Aratako/Irodori-TTS-v5-Small-MF", "model.safetensors") else {
        return;
    };
    let cases: Vec<String> = ["MA", "MB", "MC", "ME"].map(String::from).to_vec();
    let Some(tts) = end_to_end(&dir, &r, &ckpt.join("model.safetensors"), &device(), true, &cases) else { return };
    let req = SamplingRequest { text: TEXT.into(), voice_caption: Some(VOICE.into()), ..Default::default() };
    let err = tts.synthesize(&req).unwrap_err().to_string();
    assert!(err.contains("without voice captions"), "{err}");
}

/// DeNA の PDD 蒸留版(4 ステップ / 2 ステップ)。構造は v5 Small(RF)と同じで、出力層がステップごとの速度の head を
/// 持つ。DiT 単体(全 head の出力)と、通しの合成(ステップごとに対応する head を使う)を確かめる。ステップ数は固定で、
/// 指定の `num_steps` は使わない
#[test]
fn v5_pdd_end_to_end_matches_pytorch() {
    for (steps, flag, cases) in [(4, "--pdd4", &["PA", "PB", "PC", "PE"][..]), (2, "--pdd2", &["TB", "TC"][..])] {
        let repo = format!("dena-ai/Irodori-TTS-v5-Small-PDD-{steps}step");
        let Some((dir, r, ckpt)) = variant(&format!("IRODORI_V5_PDD{steps}_REF_DIR"), &format!("irodori-ref-v5-pdd{steps}"), flag, &repo, "model.safetensors") else {
            continue;
        };
        let dev = device();
        let cases: Vec<String> = cases.iter().map(|c| c.to_string()).collect();
        let dit = load_dit(&ckpt, &dev);
        assert_eq!(dit.pdd_steps(), Some(steps));
        check_velocity(&r, &dit, &cases, &dev);
        drop(dit);
        let Some(tts) = end_to_end(&dir, &r, &ckpt.join("model.safetensors"), &dev, false, &cases) else { return };
        assert_eq!(tts.pdd_steps(), Some(steps));
        for case in &cases {
            let calls = (0..).take_while(|n| r.f32_vec(&format!("{case}.velocity.in.t.{n}")).is_ok()).count();
            assert_eq!(calls, steps, "{case}: one DiT call per step");
        }
        // ステップ数の指定は使わず、知らせる
        let req = SamplingRequest { text: TEXT.into(), num_steps: Some(40), seconds: Some(1.0), watermark: false, ..Default::default() };
        let out = tts.synthesize(&req).unwrap();
        assert!(out.messages.iter().any(|m| m.contains("PDD") && m.contains(&steps.to_string())), "{:?}", out.messages);
    }
}

/// v5 Small の int8 weight-only。参照は int8 の重みを `qdata * scale` で fp32 に戻して fp32 で動かしたもの。
/// DiT・話者と prefix のエンコーダ・テキストと caption のバックボーンの全結合が int8 のまま読まれる
#[test]
fn v5_int8_end_to_end_matches_pytorch() {
    const WEIGHTS: &str = "int8-weight-only/model.safetensors";
    let Some((dir, r, ckpt)) = variant("IRODORI_V5_INT8_REF_DIR", "irodori-ref-v5-int8", "--int8", "Aratako/Irodori-TTS-v5-Small-Quantized", WEIGHTS) else {
        return;
    };
    let w = Weights::open(&ckpt.join(WEIGHTS)).unwrap();
    assert!(w.is_quantized());
    for name in [
        "blocks.0.attention.wq.weight",
        "speaker_encoder.blocks.0.mlp.w1.weight",
        "prefix_encoder.blocks.0.mlp.w1.weight",
        "pretrained_text_backbone.backbone.layers.0.attn.Wqkv.weight",
        "pretrained_caption_backbone.backbone.layers.0.attn.Wqkv.weight",
    ] {
        assert!(w.is_int8(name), "{name} should be int8");
    }
    let cases: Vec<String> = ["IA", "IC", "IE"].map(String::from).to_vec();
    end_to_end(&dir, &r, &ckpt.join(WEIGHTS), &device(), false, &cases);
}

/// `weights` は重みファイル。トークナイザは同じスナップショットの `tokenizer/`(量子化版は 1 つ上の階層)
fn end_to_end(dir: &std::path::Path, r: &Weights, weights: &std::path::Path, dev: &Device, meanflow: bool, cases: &[String]) -> Option<Tts> {
    let tokenizer_dir = weights.ancestors().map(|d| d.join("tokenizer")).find(|d| d.is_dir()).expect("tokenizer directory");
    let (Some(codec_weights), Some(wm)) = (irodori::codec::default_weights_path(), testing::hf_snapshot(irodori::pipeline::WATERMARK_REPO)) else {
        eprintln!("skip: codec or watermark weights are not in the Hugging Face cache");
        return None;
    };
    let paths = TtsPaths {
        model_weights: weights.to_path_buf(),
        tokenizer_dir,
        codec_weights,
        watermark_dir: Some(wm.join("44_1_khz/73999_iteration")),
    };
    let tts = Tts::load(&paths, dev, Precision::F32).unwrap();
    assert!(tts.is_v5());
    assert_eq!(tts.is_meanflow(), meanflow);
    assert_eq!(tts.clip_seconds(), Some(60.0));
    for case in cases {
        let req = case_request(case, dir);
        let noise = t3(r, &format!("{case}.noise"), dev);
        let mut trace = Trace::default();
        // VD の設定(rescale・話者 K/V の強調・CFG の重ね掛け)は丸め誤差を 1 ステップで数倍に増幅するので、通しでは
        // 1% ほどずれる。各ステップに参照の入力を与えて、1 ステップずつの一致を確かめる
        let forced = case == "VD";
        if forced {
            let mut last_t = f32::NAN;
            for n in 0.. {
                let Ok((_, t)) = r.f32_vec(&format!("{case}.velocity.in.t.{n}")) else { break };
                if t[0] != last_t {
                    last_t = t[0];
                    trace.step_inputs.push(t3(r, &format!("{case}.velocity.in.x_t.{n}"), dev).narrow(0, 0, 1));
                }
            }
            assert_eq!(trace.step_inputs.len(), req.num_steps.unwrap());
        }
        let t0 = Instant::now();
        let out = tts.synthesize_traced(&req, Some(noise), Some(&mut trace)).unwrap();
        eprintln!("case {case}: {:.1}s; {:?}; {:?}", t0.elapsed().as_secs_f64(), out.timings, out.messages);

        let (_, want_ids) = r.i64_vec(&format!("{case}.tok.text_ids")).unwrap();
        assert_eq!(trace.text_ids, want_ids, "{case}: text token ids");
        let n = want_ids.len();
        // encode_conditions.0 は長さ予測用(新しい文だけ)、.1 が生成用
        let k = |name: &str| format!("{case}.encode_conditions.1.{name}");
        assert_close(&format!("{case} text state"), &head(trace.text_state.clone().unwrap(), n), &to_vec(t3(r, &k("text"), dev)), 1e-4);
        for (name, state) in [("voice", &trace.caption_state), ("style", &trace.style_state)] {
            let want = t3(r, &k(name), dev);
            match state {
                Some(st) => assert_close(&format!("{case} {name} state"), &head(st.clone(), want.dims()[1]), &to_vec(want), 1e-4),
                // caption なしは、原典では全無効マスクの 0
                None => assert!(to_vec(mask(r, &k(&format!("{name}_mask")), dev)).iter().all(|&m| m == 0.0), "{case}: {name} should be absent"),
            }
        }
        if let Some(st) = &trace.speaker_state {
            // ここは codec のエンコードと話者エンコーダ(8 層)を続けて通った値で、codec の誤差(相対 1e-5)が重なる。
            // GPU の参照音声 2 本(VD)で相対 1.1e-4。段ごとの一致は `v5_two_references_match_pytorch_per_stage` で見る
            assert_close(&format!("{case} speaker state"), &to_vec(st.clone()), &to_vec(t3(r, &k("speaker"), dev)), 1e-3);
        }
        let (_, want_dur) = r.f32_vec(&format!("{case}.duration.out")).unwrap();
        let got_dur = trace.duration_log_frames.unwrap();
        assert!((got_dur - want_dur[0]).abs() < 1e-3, "{case}: duration {got_dur} vs {}", want_dur[0]);
        eprintln!("{case} duration: ok ({got_dur} vs {})", want_dur[0]);

        let (_, want_z) = r.f32_vec(&format!("{case}.latent")).unwrap();
        if forced {
            for i in 1..trace.step_inputs.len() {
                assert_close(&format!("{case} step {} output", i - 1), &to_vec(trace.step_states[i].clone()), &to_vec(trace.step_inputs[i].clone()), 1e-4);
            }
        }
        assert_close(&format!("{case} latent"), &to_vec(trace.latent.clone().unwrap()), &want_z, if forced { 1e-4 } else { 5e-3 });
        let (_, want) = r.f32_vec(&format!("{case}.final_audio")).unwrap();
        assert_eq!(out.audio.len(), want.len(), "{case}: final length");
        assert_close(&format!("{case} final audio"), &out.audio, &want, 1e-2);
    }
    Some(tts)
}
