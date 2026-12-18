"""Irodori-TTS v5 の参照出力を CPU で書き出す(純 Rust 実装 crates/irodori の数値一致テスト用)。

PyTorch の実行は CPU・fp32 のみ(XPU / GPU には触れない)。各ケースについて、推論の途中経過
(トークン ID、2 つのバックボーン、条件エンコーダ、長さ予測、DiT の各回、codec、透かし)を safetensors に保存する。

使い方:  cd tools/reference/v5 && uv run python dump_irodori_v5_ref.py [--mf | --int8 | --pdd4 | --pdd2] [出力ディレクトリ]
既定の出力先は <repo>/target/ の下:
  (なし)  irodori-ref-v5     v5 Small(RF + CFG)
  --mf    irodori-ref-v5-mf  v5 Small MF(MeanFlow)
  --int8  irodori-ref-v5-int8  v5 Small の int8 weight-only(重みを fp32 に戻して fp32 で動かす)
  --pdd4  irodori-ref-v5-pdd4  DeNA の v5 Small PDD 4 ステップ版(モデルカードの差し替えで原典のランタイムを動かす)
  --pdd2  irodori-ref-v5-pdd2  同じく 2 ステップ版

キーは `<case>.<stage>.<n>[.<name>]`(`n` は同じ段が呼ばれた順)。DiT(`velocity`)は呼び出しごとに入力と出力を残し、
条件(CFG の枝をまとめたもの)は初めて出てきたときだけ `velocity.cond<k>.*` に残す(`velocity.bundle.<n>` がその番号)。
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from safetensors.torch import save_file

import irodori_tts.checkpoint
import irodori_tts.generation as generation
import irodori_tts.inference_runtime as ir
from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

TEXT = "こんにちは、よろしくお願いします。"
TAGGED = "[calm, matter-of-fact]手続きは以上です。[pause]<whisper>ここだけの話だよ。</whisper>"
VOICE = "落ち着いた低めの女性の声。"
STYLE = "ゆっくりと、丁寧に話す。"

# RF(v5 Small)。Rust の CPU テストが現実的な時間で済むよう、ステップ数は少なめ
RF_CASES = {
    # タグなし・条件なし(text の CFG だけ)
    "VA": dict(text=TEXT, seed=40, num_steps=6),
    # タグ(自由記述と範囲)+ 声と話し方の caption(independent: text / voice / style / tag の枝)
    "VB": dict(text=TAGGED, voice_caption=VOICE, style_caption=STYLE, seed=41, num_steps=6),
    # 参照音声(端数のパッチが出る長さ)+ 話し方 + タグ
    "VC": dict(text=TAGGED, style_caption=STYLE, ref="one", seed=42, num_steps=6),
    # alternating、sway、話者 K/V 強調、score rescale、truncation、CFG の範囲、参照音声 2 本
    "VD": dict(
        text=TAGGED,
        style_caption=STYLE,
        ref="two",
        seed=43,
        num_steps=8,
        cfg_guidance_mode="alternating",
        t_schedule_mode="sway",
        sway_coeff=-0.5,
        speaker_kv_scale=1.3,
        speaker_kv_min_t=0.7,
        speaker_kv_max_layers=4,
        rescale_k=1.1,
        rescale_sigma=0.5,
        truncation_factor=0.9,
        cfg_min_t=0.3,
        cfg_min_t_style=0.6,
        cfg_min_t_tag=0.8,
    ),
    # 続きの生成(直前の音声とその文)。タグの倍率を text と同じにして tag の枝を作らない
    "VE": dict(text="そして、次の話です。", original_text=TEXT, continuation=True, seed=44, num_steps=6, cfg_scale_tag=3.0, cfg_min_t_tag=0.5),
}

# MeanFlow(v5 Small MF)。声の caption は使えない(蒸留で使っていない)
MF_CASES = {
    "MA": dict(text=TEXT, seed=50),
    "MB": dict(text=TAGGED, style_caption=STYLE, seed=51),
    "MC": dict(text=TAGGED, style_caption=STYLE, ref="one", seed=52),
    "ME": dict(text="そして、次の話です。", original_text=TEXT, continuation=True, seed=53),
}

# int8 weight-only(torchao で量子化したもの)。量子化した層(DiT・話者と prefix のエンコーダ・テキストと caption の
# バックボーン)を全部通る
INT8_SUBFOLDER = "int8-weight-only"
INT8_CASES = {
    "IA": dict(text=TAGGED, voice_caption=VOICE, style_caption=STYLE, seed=60, num_steps=6),
    "IC": dict(text=TAGGED, style_caption=STYLE, ref="one", seed=61, num_steps=6),
    "IE": dict(text="そして、次の話です。", original_text=TEXT, continuation=True, seed=62, num_steps=6, cfg_scale_tag=3.0, cfg_min_t_tag=0.5),
}

# PDD(DeNA の v5 Small の蒸留版。DiT だけを蒸留し、出力層がステップごとの速度の head を持つ)。誘導は重みに蒸留済みで、
# ステップ数は固定。声の caption を使える
PDD4_CASES = {
    "PA": dict(text=TEXT, seed=70),
    "PB": dict(text=TAGGED, voice_caption=VOICE, style_caption=STYLE, seed=71),
    "PC": dict(text=TAGGED, style_caption=STYLE, ref="one", seed=72),
    "PE": dict(text="そして、次の話です。", original_text=TEXT, continuation=True, seed=73),
}
PDD2_CASES = {
    "TB": dict(text=TAGGED, voice_caption=VOICE, style_caption=STYLE, seed=81),
    "TC": dict(text=TAGGED, style_caption=STYLE, ref="one", seed=82),
}

MODES = {
    "rf": ("Aratako/Irodori-TTS-v5-Small", RF_CASES, "irodori-ref-v5"),
    "mf": ("Aratako/Irodori-TTS-v5-Small-MF", MF_CASES, "irodori-ref-v5-mf"),
    "int8": ("Aratako/Irodori-TTS-v5-Small-Quantized", INT8_CASES, "irodori-ref-v5-int8"),
    "pdd4": ("dena-ai/Irodori-TTS-v5-Small-PDD-4step", PDD4_CASES, "irodori-ref-v5-pdd4"),
    "pdd2": ("dena-ai/Irodori-TTS-v5-Small-PDD-2step", PDD2_CASES, "irodori-ref-v5-pdd2"),
}


def install_pdd(steps: int) -> None:
    """PDD のモデルとサンプラを原典のランタイムへ差し替える(モデルカードの「使い方」のコードと同じ)。

    原典のランタイムはステップごとの head を持つ出力層と PDD のサンプリングに対応していないので、モデルを読み込む前に
    差し替える。ステップ数や誘導の強さなど、RF のサンプリング設定は使われない。
    """

    class PDDModel(irodori_tts.checkpoint.TextToLatentRFDiT):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            out = self.out_proj
            self.out_proj = torch.nn.Linear(out.in_features, steps * out.out_features)

    def pdd_schedule(n):
        grid = torch.cos(torch.arange(129, dtype=torch.float64) * math.pi / 256)
        grid[0], grid[-1] = 1.0, 0.0
        return grid.float()[:: 128 // n]

    @torch.inference_mode()
    def sample_pdd(model, conditions, latent_mask, *, initial_noise, use_context_kv_cache=True, **_):
        x = initial_noise.float()
        context = model.project_context(conditions) if use_context_kv_cache else None
        times = pdd_schedule(steps).to(x.device)
        for i in range(steps):
            t = times[i].expand(x.shape[0]).to(model.dtype)
            out = model.velocity(x.to(model.dtype), t, conditions, latent_mask, context_kv=context)
            velocity = out.reshape(*x.shape[:2], steps, x.shape[2])[:, :, i].float()
            x = x + (times[i + 1] - times[i]) * velocity
        return x.to(model.dtype)

    irodori_tts.checkpoint.TextToLatentRFDiT = PDDModel
    generation.sample_euler_rf_cfg = sample_pdd


def dequantized_checkpoint(snapshot: Path, out_dir: Path) -> Path:
    """int8 weight-only の量子化チェックポイントを fp32 に戻して保存する(トークナイザも隣に置く)。

    torchao を使わず、int8 の重みを `qdata * scale` で fp32 に戻して fp32 で動かす(Rust 版と同じ計算。PyTorch の
    量子化版は bf16 で計算するので比べない)。
    """
    src = snapshot / INT8_SUBFOLDER / "model.safetensors"
    dst_dir = out_dir / "ckpt" / INT8_SUBFOLDER
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / "model.safetensors"
    with safe_open(str(src), framework="pt", device="cpu") as f:
        meta = f.metadata()
        q = json.loads(meta["irodori_quantization_json"])
        assert q["quantization_type"] == "int8_weight_only", q
        state, keep = {}, {}
        for name, desc in meta.items():
            try:
                d = json.loads(desc)
            except json.JSONDecodeError:
                d = None
            if not isinstance(d, dict) or "_type" not in d:
                # テンソルの記述でないもの(config_json など)は、量子化の記述を除いてそのまま残す
                if name != "irodori_quantization_json":
                    keep[name] = desc
                continue
            if d["_type"] == "Int8Tensor":
                parent, attr = name.rsplit(".", 1)
                qdata = f.get_tensor(f"{parent}._{attr}_qdata")
                scale = f.get_tensor(f"{parent}._{attr}_scale")
                state[name] = qdata.to(torch.float32) * scale.to(torch.float32)
            elif d["_type"] == "Tensor":
                state[name] = f.get_tensor(name)
            else:
                raise ValueError(f"unexpected tensor type {d['_type']} for {name}")
    save_file(state, str(dst), metadata=keep)
    shutil.copytree(snapshot / "tokenizer", out_dir / "ckpt" / "tokenizer", dirs_exist_ok=True)
    return dst


def make_wav(path: Path, seed: int, f0_base: float, seconds: float, sr: int = 24000) -> None:
    """再現可能な合成「声っぽい」信号(基本周波数が揺れる倍音 + 少量のノイズ)。"""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sr * seconds)) / sr
    f0 = f0_base + 25 * np.sin(2 * np.pi * 0.8 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    sig = sum((1.0 / k) * np.sin(k * phase) for k in range(1, 12))
    env = 0.5 + 0.5 * np.sin(2 * np.pi * 2.3 * t) ** 2
    sig = 0.2 * sig * env + 0.002 * rng.standard_normal(t.shape)
    sf.write(path, sig.astype(np.float32), sr, subtype="PCM_16")


def main() -> None:
    args = sys.argv[1:]
    flags = [a for a in args if a.startswith("--")]
    args = [a for a in args if not a.startswith("--")]
    mode = flags[0].removeprefix("--") if flags else "rf"
    if len(flags) > 1 or mode not in MODES:
        raise SystemExit("usage: dump_irodori_v5_ref.py [--mf | --int8 | --pdd4 | --pdd2] [out_dir]")
    repo, cases, default_dir = MODES[mode]
    if mode.startswith("pdd"):
        install_pdd(int(mode.removeprefix("pdd")))
    out_dir = Path(args[0]) if args else Path(__file__).resolve().parents[3] / "target" / default_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if mode == "int8":
        snapshot = Path(snapshot_download(repo, allow_patterns=[f"{INT8_SUBFOLDER}/model.safetensors", "tokenizer/*"]))
        checkpoint = dequantized_checkpoint(snapshot, out_dir)
    else:
        checkpoint = Path(snapshot_download(repo, allow_patterns=["model.safetensors", "tokenizer/*"])) / "model.safetensors"
    rt = InferenceRuntime.from_key(RuntimeKey(checkpoint=str(checkpoint), model_device="cpu"))
    print("sample_rate", rt.codec.sample_rate, "hop", rt.codec.model.hop_length, flush=True)

    make_wav(out_dir / "ref.wav", 1234, 140.0, 3.0)  # 75 フレーム(4 フレームのパッチに端数が出る)
    make_wav(out_dir / "ref2.wav", 4321, 190.0, 2.1)
    make_wav(out_dir / "prefix.wav", 777, 160.0, 2.3)

    tensors: dict[str, torch.Tensor] = {}
    meta: dict[str, object] = {"repo": repo, "cases": {}}
    state = {"case": "", "calls": {}, "bundles": {}}

    def put(stage: str, value, *, count: bool = True) -> None:
        if count:
            n = state["calls"].get(stage, 0)
            state["calls"][stage] = n + 1
            key = f"{state['case']}.{stage}.{n}"
        else:
            key = f"{state['case']}.{stage}"
        if isinstance(value, torch.Tensor):
            value = value.detach().to("cpu").contiguous().clone()
            # safetensors は 0 要素のテンソルも保存できるが、Rust 側で扱いやすいよう bool は u8 にしない(BOOL のまま)
            tensors[key] = value

    def put_cond(prefix: str, cond) -> None:
        for f in dataclasses.fields(cond):
            put(f"{prefix}.{f.name}", getattr(cond, f.name), count=False)

    def case_meta() -> dict:
        return meta["cases"][state["case"]]

    # --- トークナイズ
    orig_etc = ir.encode_text_conditions

    def encode_text_conditions(tokenizer, texts, voices, styles, **kw):
        out = orig_etc(tokenizer, texts, voices, styles, **kw)
        case_meta()["condition_texts"] = {"text": texts[0], "voice": voices[0], "style": styles[0]}
        for k, v in out.items():
            put(f"tok.{k}", v, count=False)
        return out

    ir.encode_text_conditions = encode_text_conditions
    orig_strict = ir.encode_strict

    def encode_strict(tokenizer, texts, limit, name):
        ids, mask = orig_strict(tokenizer, texts, limit, name)
        case_meta()["new_text"] = texts[0]
        put("tok.new_text_ids", ids, count=False)
        return ids, mask

    ir.encode_strict = encode_strict

    # --- モデル
    model = rt.model
    orig_encode_conditions = model.encode_conditions

    def encode_conditions(batch, *, include_prefix=True):
        out = orig_encode_conditions(batch, include_prefix=include_prefix)
        n = state["calls"].get("encode_conditions", 0)
        state["calls"]["encode_conditions"] = n + 1
        put_cond(f"encode_conditions.{n}", out)
        return out

    model.encode_conditions = encode_conditions
    orig_prefix = model.encode_prefix

    def encode_prefix(latent, mask):
        out = orig_prefix(latent, mask)
        put("encode_prefix.in.latent", latent, count=False)
        put("encode_prefix.in.mask", mask, count=False)
        for name, v in zip(("state", "mask", "positions", "target_start"), out, strict=True):
            put(f"encode_prefix.out.{name}", v, count=False)
        return out

    model.encode_prefix = encode_prefix
    orig_untagged = model.encode_untagged_text

    def encode_untagged_text(conditions, ids, mask, rows):
        out = orig_untagged(conditions, ids, mask, rows)
        put("untagged.ids", ids, count=False)
        put("untagged.text", out[1], count=False)
        put("untagged.mask", out[2], count=False)
        return out

    model.encode_untagged_text = encode_untagged_text
    orig_duration = model.duration_log_frames

    def duration_log_frames(conditions, text_ids):
        out = orig_duration(conditions, text_ids)
        put_cond("duration.in", conditions)
        put("duration.in.text_ids", text_ids, count=False)
        put("duration.out", out, count=False)
        return out

    model.duration_log_frames = duration_log_frames
    orig_velocity = model.velocity

    def velocity(x_t, t, conditions, latent_mask, delta_t=None, context_kv=None):
        out = orig_velocity(x_t, t, conditions, latent_mask, delta_t=delta_t, context_kv=context_kv)
        n = state["calls"].get("velocity", 0)
        state["calls"]["velocity"] = n + 1
        bundles = state["bundles"]
        if id(conditions) not in bundles:
            bundles[id(conditions)] = (len(bundles), conditions)  # 参照を持ち続けて id の再利用を防ぐ
            put_cond(f"velocity.cond{bundles[id(conditions)][0]}", conditions)
        case = state["case"]
        tensors[f"{case}.velocity.bundle.{n}"] = torch.tensor([bundles[id(conditions)][0]], dtype=torch.int64)
        tensors[f"{case}.velocity.in.x_t.{n}"] = x_t.detach().clone()
        tensors[f"{case}.velocity.in.t.{n}"] = t.detach().clone().float()
        tensors[f"{case}.velocity.in.latent_mask.{n}"] = latent_mask.detach().clone()
        if delta_t is not None:
            tensors[f"{case}.velocity.in.delta_t.{n}"] = delta_t.detach().clone().float()
        tensors[f"{case}.velocity.out.{n}"] = out.detach().clone()
        return out

    model.velocity = velocity

    def backbone_hook(name):
        def hook(module, args, kwargs, output):
            put(f"{name}.in.ids", args[0])
            put(f"{name}.in.mask", args[1])
            put(f"{name}.out", output)

        return hook

    model.pretrained_text_backbone.register_forward_hook(backbone_hook("text_backbone"), with_kwargs=True)
    model.pretrained_caption_backbone.register_forward_hook(backbone_hook("caption_backbone"), with_kwargs=True)

    # --- 初期ノイズと最終潜在
    orig_noise = generation.draw_initial_noise

    def draw_initial_noise(seed, shape, *, device, dtype):
        out = orig_noise(seed, shape, device=device, dtype=dtype)
        put("noise", out[0], count=False)
        return out

    generation.draw_initial_noise = draw_initial_noise
    orig_generate = ir.generate_latents

    def generate_latents(*a, **kw):
        out = orig_generate(*a, **kw)
        put("latent", out, count=False)
        return out

    ir.generate_latents = generate_latents

    # --- codec と透かし
    codec = rt.codec
    orig_decode = codec.decode_latent

    def decode_latent(latent):
        out = orig_decode(latent)
        put("codec_decode.in", latent, count=False)
        put("codec_decode.out", out, count=False)
        return out

    codec.decode_latent = decode_latent
    orig_encode = codec.encode_waveform

    def encode_waveform(waveform, sample_rate, **kw):
        out = orig_encode(waveform, sample_rate, **kw)
        put("codec_encode.in", waveform)
        put("codec_encode.out", out)
        return out

    codec.encode_waveform = encode_waveform
    if rt.watermarker.ready:
        orig_wm = rt.watermarker.encode_batch

        def wm(audios, sample_rate):
            out = orig_wm(audios, sample_rate=sample_rate)
            put("watermark.in", audios[0], count=False)
            put("watermark.out", out[0], count=False)
            return out

        rt.watermarker.encode_batch = wm

    for name, kw in cases.items():
        state.update(case=name, calls={}, bundles={})
        kw = dict(kw)
        meta["cases"][name] = {"request": dict(kw)}
        ref = kw.pop("ref", None)
        if ref == "one":
            kw["ref_wav"] = str(out_dir / "ref.wav")
        elif ref == "two":
            kw["ref_wavs"] = [str(out_dir / "ref.wav"), str(out_dir / "ref2.wav")]
        if kw.pop("continuation", False):
            kw["continuation_wav"] = str(out_dir / "prefix.wav")
        with torch.inference_mode():
            res = rt.synthesize(SamplingRequest(**kw))
        put("final_audio", res.audio, count=False)
        case_meta().update(
            sample_rate=int(res.sample_rate),
            messages=list(res.messages),
            velocity_calls=state["calls"].get("velocity", 0),
        )
        print(name, dict(state["calls"]), res.messages, flush=True)

    save_file(tensors, str(out_dir / "refs.safetensors"))
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out_dir, len(tensors), "tensors", flush=True)


if __name__ == "__main__":
    main()
