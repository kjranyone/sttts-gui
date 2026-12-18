# Irodori-TTS 純 Rust 実装(crates/irodori)

PyTorch / Python に依存しない Irodori-TTS(v4.1 Small MF / RF、v4 Large、v5 Small RF / MF、それぞれの int8 weight-only 版、DeNA の v5 Small PDD 蒸留版)の推論。**目標: 純 Rust で、PyTorch 実装と数値が一致し(高精度)、Intel Arc を含む GPU で速い(高速)。**

## 方針

- **バックエンド**: burn 0.22。`Tensor<D>`(次元数のみ const generic)と `Device`(実行時に選ぶ)を使う。
  - CPU: `Device::flex()`(純 Rust)。**参照・テスト専用**(運用での CPU 推論はしない: AGENTS.md)。
  - GPU: `gpu` feature → wgpu(Vulkan)。Intel Arc で PyTorch XPU / Level Zero を通らない。
- **モデルは自前の構造体**で持つ(burn の `Module` derive は使わない)。重みは `Weights::tensor::<D>(name, &device)` で名前から取り出す。
- **精度**: 各段階を PyTorch の CPU fp32 と突き合わせる。目標は最大絶対誤差 ≤ 1e-4 × 参照の最大絶対値(`testing::assert_close(.., 1e-4)`)。ModernBERT や DiT のように深い段は 1e-3 まで許容してよいが、理由を残す。
- **速度は後段**: まず一致、次に GPU、最後に最適化。最初から最適化しない(実際、最適化の中身は下の「GPU で分かったこと」のとおり、演算の速さよりメモリと形状の扱いだった)。
- **PyTorch 実装が正**。原典は `tools/reference/.venv/Lib/site-packages/irodori_tts/`(`uv sync` で作る参照用環境)(`model.py` / `inference_runtime.py` / `meanflow.py` / `rf.py` / `codec.py` / `duration.py` / `text_normalization.py` / `attention.py`)。挙動に迷ったら原典を読み、参照出力で確かめる。
- 対象は MeanFlow(`flow_parameterization == "meanflow"`、4 ステップ)と RF(`rf_velocity`、40 ステップ + CFG)。両者の重みの違いは MeanFlow の区間長埋め込み(`delta_cond_module`)の有無だけで、DiT・条件エンコーダ・長さ予測は共通。
  RF のサンプラ(`sampler::sample_euler_rf_cfg_padded`)は原典 `sample_euler_rf_cfg` の全オプション(CFG の 3 方式、CFG をかける時刻範囲、truncation、score rescale、話者 K/V の強調、話者なし側の mask / noise、linear / sway)を持つ。
- DeNA の PDD(Parallel Decoding Distillation)蒸留版(`dena-ai/Irodori-TTS-v5-Small-PDD-{4,2}step`)は、v5 Small(RF)の DiT だけを蒸留したもの。
  設定(`config_json`)とエンコーダ・長さ予測は v5 Small と同じで、違いは出力層 `out_proj` がステップごとの速度の head を並べている
  (出力が `steps × 潜在の次元`)ことだけ。設定に印が無いので、`Dit::load` が出力層の形から見分ける(`Dit::pdd_steps`)。
  サンプラ(`sampler::sample_euler_pdd_padded`)はモデルカードの `sample_pdd` と同じで、時刻は `cos(πk/256)` の 129 点を `128 / steps` おきに
  取り(`sampler::pdd_schedule`)、ステップ i は条件付きの順伝播 1 回の出力のうち i 番目の head を使う。誘導は重みに蒸留済みなので CFG の枝を作らず、
  ステップ数は変えられない(`num_steps` や RF のサンプラの設定は使わず、使わないことを messages で知らせる)。声の caption は使える。
- テキストのバックボーンは、v4.1 Small が ModernBERT-ja(`modernbert`)、v4 Large が T5Gemma 2 のテキストエンコーダ(`t5gemma`)。
  `text_encoder_config_json` の `model_type` で選ぶ。v4 Large は話者の潜在を 4 フレームずつまとめ(`speaker_patch_size`)、参照音声は最長 120 秒。
- v5(`config_json` に `prefix_dim` がある)は同じ構造体を使い、違う所だけ `pipeline_v5` と各モジュールの v5 の枝に置く(下の「v5」)。
- torchao で量子化したチェックポイント(`*-Quantized/int8-weight-only`)は、int8 の重み(`_weight_qdata`)と行ごとの scale を
  `weights` が読み、全結合(`nn::Linear`)が GPU に int8 のまま置く(K 方向に 4 つずつ u32 に詰めた `[N, K/4]`)。行列積のカーネル
  (`gemm::matmul_int8`)が共有メモリへ読むときに f32 へ戻し、結果に行ごとの scale を掛ける(`qdata * scale` と同じ値で、足す順だけが違う)
  ので、計算は f32 のまま。原典の量子化版は bf16 で計算するが、ここでは合わせない。CPU(パリティテスト)は burn の量子化テンソル
  (Q8S)で持ち、掛け算の直前に f32 へ戻す。
  量子化されるのは DiT・話者エンコーダ・テキストのバックボーンの注意と MLP。正規化・射影・長さ予測は bf16 の重みを f32 にして使う。
  int8-dynamic(活性も量子化)・float8・int4 は未対応(読み込み時にエラー)。
- 重みの精度は `Precision` で選ぶ。`Precision::F32` はチェックポイントの値のまま(PyTorch と一致する)。アプリの `tts.precision` の既定は、v4 系が `F32`、v5 が `F16`(「速度」の節)。
  GPU で `Precision::F16` を選ぶと、量子化していない全結合(`nn::Linear`)の重みを 16 ビット(binary16、最近接偶数丸め)にして置く。
  読み込み時に CPU で丸め、行列積のカーネルが共有メモリへ読むときに f32 へ戻すので、計算は f32 のまま。CPU(flex)は常に f32。
  ずれの大きさは下の「GPU で分かったこと」の 9。

## 状態

**実装済み・検証済み**: テキスト → 音声の全工程(正規化、トークナイザ、ModernBERT、条件エンコーダ、長さ予測、DiT と話者エンコーダ、MeanFlow / RF + CFG のサンプラ、DACVAE のデコード/エンコード、SilentCipher 透かし)。
各段階とエンドツーエンドが、PyTorch(CPU, fp32)の参照と **CPU(flex)でも GPU(wgpu / Vulkan)でも一致**する(`cargo test -p irodori --release`、GPU は `--features gpu` と `IRODORI_DEVICE=gpu`)。
下の表は f32 の重み(`Precision::F32`、既定)の値。16 ビットの重み(`Precision::F16`)は、丸めの分だけ離れる(「GPU で分かったこと」の 9。`tests/dit.rs` と `tests/pipeline.rs` で信号対雑音比を見る)。

| 段階 | 最大絶対誤差(参照の最大値に対する比) |
|---|---|
| トークン ID・マスク | 完全一致 |
| ModernBERT / 条件エンコーダ | 2e-5(5e-7) |
| 長さ予測 | 5e-7 |
| DiT 1 ステップ | 3e-5(6e-6) |
| 4 ステップ後の潜在(CPU / GPU) | 2e-3 / 4e-3(5e-4 / 1e-3)。f32 の足し込み順の違いが 4 ステップで積み上がる |
| DACVAE デコード / エンコード | 1e-5 |
| 透かし(差分の相関 / SDR) | 0.999999 / 0.00 dB |
| 最終音声(ケース A〜D) | 8e-5 〜 4e-3(相対 1e-4 〜 4e-3。最大は GPU のケース A) |

RF(v4.1 Small、CPU)は `tests/rf.rs` で、ケース RA〜RE(text CFG のみ / caption / 参照音声 / alternating・sway・話者 K/V 強調・rescale・truncation / joint)を確かめた。
DiT 1 回(CFG のバッチ 1〜3)は相対 2e-6、ステップ数 6〜8 の最終潜在は相対 4e-6 〜 6e-4、最終音声は相対 1e-5 〜 6e-4。GPU(Arc B580 / wgpu)でも同じテストが通る(最終潜在は相対 2e-3 以内)。

int8(v4.1 Small、`tests/int8.rs`)は、int8 の重みを fp32 に戻して PyTorch(CPU, fp32)で動かした参照と比べる(ケース QA / QC)。
テキスト条件は相対 1e-6、最終潜在は相対 3e-5 〜 3e-4、最終音声は相対 1e-4 〜 7e-4。v4 Large は `tests/large.rs`(LA / LC と、int8 の QA / QC)。T5Gemma 2 単体は 256 / 512 トークンで相対 4e-7 / 8e-7、
最終潜在は相対 1e-5 〜 6e-4(int8 は 7e-5 〜 6e-4)、最終音声は相対 4e-5 〜 1.6e-3。
GPU(Arc B580 / wgpu、12GB)では int8 の重みを量子化テンソルのまま置いて v4.1 Small int8 と v4 Large int8 の一致を確かめた
(最終潜在は相対 1.3e-3 以内)。int8 の行列積を自前のカーネル(`gemm::matmul_int8`)に替えたときは、`tests/gemm.rs` で同じ値の f32 の
行列積と相対 2e-6 以内、v4 Large int8 の音声(16 ステップ)が替える前と 88 dB(16 ビットで最大 1 段の差)で一致した。
v4 Large(fp32、13GB)は 12GB の GPU に載らないので GPU では未確認。

v5 Small(`tests/v5.rs`、CPU)は、ケース VA〜VE(素のテキスト / タグ + 声と話し方の caption / 参照音声 + 話し方 + タグ /
alternating・sway・話者 K/V 強調・rescale・truncation・参照音声 2 本 / 続きの生成)で、トークン ID、text・voice・style・話者の状態、長さ予測、
最終潜在、最終音声(透かし入り)を比べた。条件の状態は相対 1e-6 〜 1e-5、
長さ予測は一致、最終潜在は相対 2e-5 〜 7e-5、最終音声は相対 5e-5 〜 4e-4。VD だけは rescale・話者 K/V の強調・CFG の重ね掛けが丸め誤差を
1 ステップで数倍に増幅し、通しでは潜在が 1% ほどずれるので、各ステップに参照の入力を与えて 1 ステップずつの一致(相対 1e-4 以内)を確かめている。
v5 Small MF(MA / MB / MC / ME)は最終潜在が相対 1e-5 〜 1.7e-4、最終音声が相対 8e-5 〜 9e-5。v5 Small int8(IA / IC / IE。int8 の重みを fp32 に
戻して動かした参照と比べる)は最終潜在が相対 3e-5 〜 6e-5、最終音声が相対 9e-5 〜 4e-4。GPU(Arc B580 / wgpu)でも同じテストが通る
(最終潜在は相対 1e-6 〜 1.1e-4、int8 の IA だけ 2.6e-4。最終音声は相対 1.5e-5 〜 6e-4、IA は 1.4e-3)。PDD 蒸留版(`v5_pdd_end_to_end_matches_pytorch`。参照は `--pdd4` / `--pdd2` でモデルカードのコードを原典のランタイムに差し込んで作る)は、
4 ステップ版の PA / PB / PC / PE と 2 ステップ版の TB / TC で、DiT 1 回(全 head)が相対 2e-6 〜 3e-5、最終潜在が相対 7e-6 〜 6.5e-4、
最終音声が相対 2e-5 〜 1.7e-3。GPU(Apple M シリーズ / wgpu の Metal)でも同じテストが通る(最終潜在は相対 3.2e-4 以内)。参照音声 2 本の話者状態は、codec の誤差
(相対 1e-5)が 8 層の話者エンコーダで重なって通しでは相対 1.1e-4 になるので、通しの許容を 1e-3 にし、段ごとの一致
(codec 相対 7e-6、話者エンコーダ相対 2e-5)を `v5_two_references_match_pytorch_per_stage` で確かめている。

乱数だけは PyTorch と同じ列にならない(`rand` の標準正規。seed を渡せば再現はする)。参照との比較では初期ノイズを注入している。

### 速度(Intel Arc B580 / Vulkan、ドライバ 32.0.101.8626、f32、同一プロセスで連続合成、透かしあり)

既定の v5 Small MF(4 ステップ)は、GPU の専用メモリに収まっているかぎり v4.1 Small MF と同じ速さ。同じ日・同じ条件
(`examples/tts`、参照音声の符号化を毎回含む、他のアプリが GPU を使用中)で比べた 9 秒の発話は、v4.1 Small MF が 1.6 秒、
v5 Small MF が 1.4 秒(fp32、caption なし)/ 1.2 秒(fp16、話し方の caption あり)。下の表より遅いのは条件の違いで、
下の表と同じ条件では測り直していない。

v5 は caption 専用のバックボーン(fp32 で 1.2 GB)を持つぶん GPU メモリを多く使う。これと続きの生成のエンコーダ(0.2 GB)は
初めて使うときに読み込む(`weights::Lazy`。caption の初回は約 0.9 秒待つ)。合成中の専用メモリの増分は、fp32 で
caption なし 5.4 GB、fp16 で caption あり 5.1 GB(v4.1 Small MF の fp32 は 5.3 GB)。fp32 で caption を使うとさらに 1.2 GB 要り、
専用メモリがあふれて共有メモリに回ると 5〜40 倍遅くなる(12 GB の B580 で他のアプリが 6 GB 使っているとき、9 秒の発話に 7 秒、
`sttts-say` の 1 行に 44〜61 秒)。このため、アプリは v5 のモデルで `tts.precision` の既定を `fp16` にしている(v4 系は `fp32`)。

v4.1 Small MF(以前の既定、4 ステップ):

| 発話の長さ | 合成時間 | RTF |
|---|---|---|
| 約 2 秒 | 0.23 秒 | 0.13 |
| 4〜5 秒 | 0.35〜0.45 秒 | 0.09〜0.10 |
| 9 秒 | 0.69 秒 | 0.08 |
| 19 秒 | 1.34 秒 | 0.07 |

生成長を 8 秒に固定し、透かしなし・seed 42 で測った値(自前カーネル導入の前後):

| | 導入前 | 現在 |
|---|---|---|
| MF 4 ステップ | 1.55 秒 | 0.35 秒 |
| RF 40 ステップ + text CFG | 6.2 秒 | 1.83 秒 |

[irodori-engine-comparison](https://github.com/idunafu/irodori-engine-comparison) と同じ条件(caption と参照音声あり、CFG 3 / 3 / 5、
seed 42、透かしなし、参照の潜在はキャッシュ、2 回目以降の中央値。参照音声は比較リポジトリのものでなく同梱の narrator)で測った値:

| 発話の長さ | MF 導入前 | MF 現在 | RF 導入前 | RF 現在 |
|---|---|---|---|---|
| 7.4 秒 | 1.54 秒 | 0.35 秒 | 8.8 秒 | 2.1 秒 |
| 13.2 秒 | 2.49 秒 | 0.58 秒 | 12.5 秒 | 4.0 秒 |
| 22.7 秒 | 5.64 秒 | 0.91 秒 | 60.4 秒 | 8.6 秒 |
| 30 秒 | 6.55 秒 | 1.09 秒 | 61.7 秒 | 9.0 秒 |

参考(導入前、Arc B570): MF で約 1 秒の発話が 0.5 秒、3〜5 秒が 0.9〜1.4 秒、14 秒が 3.7 秒だった。

比較: 同じマシンの PyTorch XPU(`uv run` のバックエンド)は 3 秒の発話に約 4 秒(RTF 1.4)かかり、長さの違う発話を数回続けると `UR_RESULT_ERROR_OUT_OF_RESOURCES` → `DEVICE_LOST` で落ちた(PyTorch 2.10 / 2.11 / 2.14.1 のどれでも再現)。この実装は同じ条件で落ちない。
起動後の最初の数発話は、GPU のカーネルをコンパイルし、行列積のタイルを形状ごとに選ぶので 1〜数秒余計にかかる。`Tts::warmup()`(B580 で MF 約 4 秒、RF 約 8 秒)を先に呼べば、最初の発話から定常の速度になる。

## 使い方

```
# 参照出力(PyTorch, CPU のみ。約 1 分)
cd tools/reference && uv run python dump_irodori_ref.py
cd tools/reference && uv run python dump_irodori_ref.py --rf     # RF(v4.1 Small)→ target/irodori-ref-rf
cd tools/reference && uv run python dump_irodori_ref.py --int8   # v4.1 Small の int8 → target/irodori-ref-int8
cd tools/reference && uv run python dump_irodori_ref.py --large  # v4 Large → target/irodori-ref-large(--large-int8 も)
cd tools/reference/v5 && uv run python dump_irodori_v5_ref.py    # v5 Small → target/irodori-ref-v5(--mf、--int8 も。v5 は別の参照用環境)

# テスト(CPU)/ GPU
cargo test -p irodori --release
IRODORI_DEVICE=gpu cargo test -p irodori --release --features gpu -- --test-threads=1

# 合成(CLI)。段階ごとの時間は IRODORI_TRACE=1 で出る
cargo run -p irodori --release --features gpu --example tts -- --warmup     --text "こんにちは、よろしくお願いします。" [--caption "落ち着いた声で"] [--ref ref.wav] --out out.wav
```

```rust
let paths = irodori::pipeline::TtsPaths::from_hf_cache()?;      // HF キャッシュのモデル
let tts = irodori::pipeline::Tts::load(&paths, &irodori::gpu_device(), Precision::F32)?;  // F16 で GPU メモリを減らす
tts.warmup()?;                                                    // 任意: カーネルを先にコンパイル
let out = tts.synthesize(&SamplingRequest { text: "…".into(), no_ref: true, ..Default::default() })?;
// out.audio: Vec<f32>(モノ)、out.sample_rate: 48000
```

## v5

Irodori-TTS v5(原典はコミット `671c62b`。参照用環境は `tools/reference/v5/`)は v4 系と同じ DiT に条件が増えたもの。違いは次のとおり。

- **条件が 5 つ**: テキスト(タグ入り)、話者(参照音声)、声の caption、話し方の caption、prefix(続きの生成の履歴)。DiT の注意は
  それぞれの K/V(`wk_voice` / `wk_style` / `wk_latent` …)を持つ。参照音声と声の caption は同時に使えない。MF 版は声の caption を使えない
  (蒸留で使っていない)。`SamplingRequest` の `voice_caption` / `style_caption` / `ref_wavs` / `original_text` + `continuation_wav`
  (または `continuation_latent`)で渡す。v4 系の `caption` / `cfg_scale`(一括)/ `cfg_scale_caption` / joint はエラー。
- **テキスト**: 正規化は `text::normalize_text_v5`。トークナイズは切り詰めずに上限を超えたらエラー(`Tokenizer::encode_strict`)。
  範囲タグ(`<whisper>` など 7 組、ID 102400〜102413)は同梱の `tokenizer.json` に登録済みで、`config_json` の `text_special_tokens` と突き合わせる。
  タグの CFG のために、タグを取り除いた文(`text::strip_annotation_tags`)も符号化する。
- **caption**: `"Voice: "` / `"Style: "` を前置して caption 専用の ModernBERT(`pretrained_caption_backbone.backbone.*`)に通す。
- **潜在のエンコーダ**: 話者と prefix は同じ `dit::LatentEncoder`。4 フレームのパッチの端数は零詰めで残す。参照音声は複数本を
  時間方向につなぐ(最長 120 秒)。
- **RoPE**: 生成する区間の位置は prefix の長さから始まり、prefix のキーは half-RoPE。
- **長さ予測**: `duration::DurationPredictorV5`。トークンごとの単位(角括弧のタグは `bracket_codes` で無音か単位かを決める)に、
  範囲タグの速さの係数を掛ける。続きの生成では新しい文だけを予測する。
- **サンプラ**: `sampler::sample_euler_rf_guided_padded`。CFG は text / speaker / voice / style / tag の 5 本
  (independent は有効な条件の組ごとに 1 バッチにまとめ、alternating は 1 ステップに 1 本)。倍率の既定は 3 / 5 / 3 / 5 / 5、
  かける時刻は text と speaker が 0.5〜1.0、voice / style / tag は 0.7 から。
- **長さ**: 1 回 60 秒まで(`config_json` の `sampling.max_clip_frames` = 1500)。`max_seconds` の既定は None(モデルの上限)。
- **続きの生成**: 履歴の音声を符号化して prefix にし、新しい区間だけをサンプルする。復号は履歴の最後 25 フレームを左文脈に付けて行い、
  その分を切り落とす。

## GPU で分かったこと(Arc B570、ドライバ 32.0.101.8860、burn 0.22 / wgpu)

実装の大半は「速い演算を書く」ことではなく、burn-wgpu の落とし穴を避けることだった。ただし行列積だけは burn の既定が遅すぎたので、
自前の WGSL カーネルにした(下の 11)。

1. **`burn/vulkan`(SPIR-V コンパイラ)は使わない**。reduce 系(`sum` / `mean` / `max` / `softmax` / `attention`)が誤った値を返す(例: ランダムな `[4, 9, 33]` のテンソルの `sum_dim(1)` が CPU(flex)と合わない)。WGSL 経路(`burn/wgpu` だけ)は全演算が CPU と一致する。
2. **メモリ管理は `ExclusivePages`**(`device::gpu_device`)。既定の適応型は、長い発話を 1 回処理したあと以降のすべての演算が約 10 倍遅くなる状態に入った(メモリ使用量は変わらない)。
3. **`burn/fusion` と `burn/autotune` は使わない**。有効にすると初回のカーネル探索・コンパイルが極端に長く(ModernBERT だけで 40 秒以上)、定常速度もあまり変わらない
   (B580 で autotune だけを有効にすると MF 8 秒の合成が 1.55 → 1.15 秒、初回は 20〜40 秒。行列積は autotune でも 3〜3.7 TFLOPS 止まり)。
4. **大きな単一の確保を避ける**。トークン埋め込み表(300MB)は CPU に置いて必要な行だけ送る(GPU に置くとメモリプールが肥大して全体が遅くなった)。畳み込みの im2col は固定長の列塊(`CHUNK`)に分ける。GPU メモリは他のアプリと取り合いになり、一時テンソルが数百 MB になると演算が数倍〜10 倍遅くなる。
   VRAM を使い切ると溢れた分がシステムメモリへ追い出され、さらに遅くなる(B580 の 12 GB で、30 秒の音声の透かしが以前は 1 秒弱 → 10〜12 秒。下の 5)。
5. **畳み込みは行列積として計算する**。burn の `conv1d` / `conv2d` は GPU でカーネル探索が極端に遅いことがある。コーデックの stride 1 の畳み込みは、
   im2col を作らずに入力から直接列を読む行列積のカーネル(`gemm::conv1d`)で、前段の Snake・バイアス・残差の足し込みも同じカーネルで行う。
   転置畳み込み(kernel = 2 * stride)は行列積 + 重なり加算(`gemm::conv_transpose1d`)。GPU でない・形が合わないときは従来の im2col + 行列積。
   透かしの 3x3 の `conv2d` は、縁取り付きの平らな配列上の一次元のずらし(`Geometry`)にして、4D のまま切り出して詰め直すコピーを避ける。
   GPU ではこれも同じ行列積のカーネルで、近傍を「行の幅 × 段 + 列」のずらしとして入力から直接読み、ゲート(`conv * sigmoid(gate)`)と
   無効な位置の 0 埋めを書き出しで行う(`gemm::gated_conv_bn`。BatchNorm の統計と適用も自前のカーネル)。時間方向に切らずに全体を 1 回で計算するので、
   同時に持つのは層の入力・出力程度になる(30 秒の音声で一時メモリが 5.5 GB → 2.1 GB、透かしだけの時間が 0.96 → 0.47 秒)。
   CPU は列塊ごとに近傍を並べた行列を作って行列積にする(同じ式。パリティテストの参照)。
6. **形状を揃える**。GPU のカーネルは形状の整列クラスごとに作られ、初回は 1 本数百 ms。テキストのトークン数・潜在の長さは数段階(`bucket`)に零詰めして(無効位置は注意のキーから除外するので結果は同じ)、コーデックは固定長(窓 25 フレーム + 文脈 8 フレーム)の窓で処理する。
7. **無効トークンを計算しない**。テキストは 256、キャプションは 512 に固定でパディングされるが、無効位置は注意から完全に除かれるので、有効な先頭部分だけで計算しても同じ結果になる(空キャプションは省略)。
8. **CFG の条件あり・なしは 1 バッチにまとめる**(independent と joint。原典と同じ)。以前は burn の行列積でバッチ 2〜3 の forward が
   バッチ 1 の 5〜7 倍かかったのでバッチ 1 を本数ぶん回していたが、自前の行列積(11)では行が増えるほど GPU が埋まって効率が上がる
   (B580 で潜在 256 フレームのバッチ 1 が約 31ms、バッチ 2 が約 51ms)。各サンプルは独立に計算されるので結果は変わらない。
   alternating はステップごとに外す条件が替わるので、2 回に分けて回す。時刻だけで決まる adaLN の変調は全ステップ分をまとめて作り、CFG の各パスで共有する。
   int8 の重みも行列積のカーネルが読むときに f32 へ戻す(`gemm::matmul_int8`)。以前は burn で層ごとに f32 の重みを一時テンソルに戻してから
   burn の行列積で掛けていて、v4 Large int8 の 40 ステップのサンプリングが 1.5 秒の音声で 10.0 秒かかった(いまは 2.6 秒、v4 Large の fp16 と同じ。
   v4.1 Small int8 は 3.8 秒の音声で 2.95 → 0.94 秒、初回のウォームアップは Large で 55 → 18 秒)。q / k / v / ゲートも f32 と同じく 1 つの
   行列積にまとめる。`IRODORI_TRACE=1` でステップごとの時間が出る。
9. **16 ビットは重みを置くときだけ**(計算は f32)。以前、行列積を f16 で計算すると潜在が最大 11% ずれ、速度も変わらなかったので外した。
   いまは全結合の重みだけを 16 ビットで置き、行列積のカーネルが f32 に戻して計算する(`gemm::matmul_half`。重みは `[N, K]` のまま読み、
   一時テンソルは作らない)。常駐の GPU メモリが 3.51 → 2.17 GB、30 秒の音声の後に確保されたままの量が 5.6 → 4.1 GB になり、合成もわずかに速い
   (B580 で 8 秒の音声 0.48 → 0.43 秒、30 秒 1.57 → 1.52 秒。透かしあり)。読み込みは丸めの分 0.4 秒ほど延びる。
   丸め自体は全テンソルで 72 dB 以上(相対 2.5e-4)、DiT 1 回の出力は参照から 53〜69 dB と小さい。ただし 4 ステップのうちに広がることがあり、
   ケース A では潜在の 72 フレームのうち 32〜43 フレーム目(約 0.5 秒)が別の言い方になる(潜在 18 dB、音声 8 dB。他のケースは潜在 48〜52 dB、
   音声 35〜40 dB)。注意・adaLN・MLP・前段のブロックのどれを f32 に残しても A は 17〜25 dB で、層の選び方では避けられない。
   以前「重みだけを f16 にしても 30% ずれた」としたのも、この広がり方とみられる。このため既定は `Precision::F32` のままにし、
   16 ビットは GPU メモリが足りないときに選ぶもの(`tts.precision: "fp16"`)とした。
10. **PyTorch のバージョンは関係ない**。同じ失敗が 2.10 / 2.11 / 2.14.1 のすべてで出た。
11. **行列積は自前の WGSL カーネル**(`gemm`、`gemm.wgsl`)。burn の既定の行列積(autotune なし)は Arc で FP32 性能の 1 割も出ない形状が多く
    (B580 で 2048 角が 0.8 TFLOPS、コーデックの初段 `[768x5376]x[5376x492]` が 0.5 TFLOPS)、DiT もコーデックもほぼ全時間が行列積だった。
    共有メモリでタイル化し、累積をレジスタに置く(行・列のループを Rust 側で展開してから埋め込む。展開しないと Intel のコンパイラが
    累積を配列のままメモリに置いて、burn より遅くなった)と、2048 角が 9 TFLOPS 前後、DiT の形状で 4〜7 TFLOPS。
    1 スレッドが受け持つ大きさ(タイル)は形状ごとに初回だけ実測して選ぶ。どのタイルでも各出力は K 方向に同じ順で足すので結果は変わらない。
    出力のタイルが少なく GPU が埋まらない形状(DiT の `N = 1280` など)は K を分けて部分和を足す(分割数は形状だけで決まるので、同じ形状なら結果は毎回同じ)。
    burn の行列積との差は CPU 比で同程度(相対 2〜5e-6)。DiT の q / k の正規化 + RoPE と adaLN の正規化 + 変調も自前のカーネルにまとめた。
    注意の QK^T と PV もヘッドごとのバッチ付き行列積(`gemm::bmm`)で計算する(burn の注意は内部で burn の行列積を使い、
    潜在 768 フレームの RF 40 ステップで 15 秒 → 9 秒)。キー長が 4 の倍数になるよう、文脈の K / V とマスクを詰め物で伸ばす。
    カーネルは burn の `extension`(`#[backend_extension]`)と burn-cubecl の `template`(WGSL をそのまま起動)で呼ぶ。CPU(flex)は burn のまま。

## 参照出力(PyTorch, CPU, fp32)

```
cd tools/reference && uv run python dump_irodori_ref.py     # → target/irodori-ref/{refs.safetensors,meta.json,ref.wav}
```

約 1 分。`target/` は git 管理外。`irodori::testing::refs()` が読む(無ければ `None`。テストは無い時にスキップせず、`eprintln!` して return する)。モデルは `testing::checkpoint_dir()`(HF キャッシュ)。

キーは `<case>.<stage>.<n>[.<name>]`。ケース: A=無参照・無キャプション、B=キャプションあり、C=参照音声あり(`ref.wav`)、D=長文。`n` は同じ段が呼ばれた順(0 始まり)。

| stage | 内容 |
|---|---|
| `tok_text.out0/out1` | テキストのトークン ID(I64 [1,256])とマスク(BOOL)。入力文は meta.json の `tokenizer_calls` |
| `tok_caption.out0/out1` | キャプション(空文字でも 512 長で出る) |
| `backbone.in.ids/mask.n`, `backbone.out.n` | ModernBERT。n=0:text, 1:caption, 2:text, 3:caption(duration 用と sampler 用で 2 回ずつ) |
| `encode_conditions.out0..5.n` | text_state, text_mask, speaker_state, speaker_mask, caption_state, caption_mask |
| `duration.in.*`, `duration.out.0` | 長さ予測の入力と出力(log フレーム数) |
| `dit.in.{x_t,t,delta_t,...}.n`, `dit.out.n` | MeanFlow 4 ステップ。x_t.0 が初期ノイズ(torch の RNG は再現できないので注入する) |
| `codec_encode.in/out`, `codec_decode.in/out` | DACVAE。ケース C はエンコード(参照音声)も |
| `watermark.in0/out0`, `final_audio` | SilentCipher 前後と最終音声 |

## モジュールと担当(パイプライン順)

`crates/irodori/src/` — 各ファイルは担当が実装する。API は下の署名を基準にし、必要なら追加してよい(既存の署名を変えるときは doc に書く)。

| module | 内容 | 検証する参照 |
|---|---|---|
| `weights`, `config`, `testing` | 実装済み(safetensors mmap、`config_json`) | — |
| `text` | `normalize_text`(`text_normalization.py`)、`build_duration_features`(`duration.py`) | `tokenizer_calls` の入力 → `tok_text`、`duration.in.duration_features` |
| `tokenizer` | `tokenizer/tokenizer.json`(Unigram)で `batch_encode(texts, max_length, add_bos)` → (ids, mask)。`tokenizers` クレート(`unstable_wasm` = 純 Rust 正規表現) | `tok_text`, `tok_caption` |
| `modernbert` | ModernBERT-ja-310m(25 層、全注意と窓付き注意、RoPE、GeGLU)。重みは `pretrained_text_backbone.backbone.*` | `backbone.out.*` |
| `condition` | `PretrainedConditionProjector`(residual_mlp)と `encode_text/caption` | `encode_conditions.out0,4` |
| `dit` | 話者エンコーダ(`ReferenceLatentEncoder`)、`encode_conditions` の話者側、`forward_with_encoded_conditions`、`build_context_kv_cache`、JointAttention / LowRankAdaLN / SwiGLU / RoPE | `encode_conditions.out2`, `dit.out.*`(入力は `dit.in.*` を注入) |
| `duration` | `DurationPredictor`(`token_sum_dual_adarn_zero_no_aux`) | `duration.out.0` |
| `sampler` | `sample_euler_meanflow`(4 ステップ、`linspace(1,0)`)、`sample_euler_rf_cfg_padded`(RF + CFG)、`unpatchify`、`find_flattening_point`(末尾トリム) | `dit.*` 全 4 ステップと最終潜在 |
| `pth` | PyTorch `.pth` / `.ckpt`(zip + pickle)の読み取り(依存なしの最小実装。透かしの ckpt も読む) | DACVAE `weights.pth` |
| `codec` | DACVAE のデコーダ(と参照音声用エンコーダ、ラウドネス正規化)。透かし枝は `forward_no_conv` のみ | `codec_decode`, `codec_encode` |
| `watermark` | SilentCipher 44.1k(`sony/silentcipher` の ckpt)。`encode_batch` | `watermark.out0` |
| `gemm` | GPU の自前 WGSL カーネル: 行列積(形状ごとのタイル選択と K 分割)、コーデックの畳み込み・転置畳み込み、DiT の q / k の正規化 + RoPE、adaLN の正規化 + 変調。CPU は burn のまま | 各段の参照(GPU で `IRODORI_DEVICE=gpu`) |
| `pipeline_v5` | v5 の `synthesize`(入力の検査、厳密なトークナイズ、複数参照、続きの生成、5 本の CFG の組み立て) | `tests/v5.rs` の `final_audio` |
| `pipeline` | `Tts::load(dir) → synthesize(SamplingRequest) → audio`。上を結ぶ。乱数は自前の RNG(seed 指定可、PyTorch とは別系列) | `final_audio`(注入ノイズで一致) |

## 規約

- 1 モジュール 1 ファイル + `crates/irodori/tests/<module>.rs`。依存の追加は最小限(既に Cargo.toml にあるものを使う)。
- unsafe を増やさない。`anyhow::Result` を返す。重い処理をテスト内で重複させない(重みのロードは 1 テストに 1 回)。
- ハードウェア方針(AGENTS.md): **マイク・実 GPU に触れる検証を書かない**(GPU の検証は私=メインが行う)。テストは flex(CPU)のみ。
- コミットは自分のブランチ/ワークツリーに。メッセージ末尾に `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`。

## 設計上の判断とフォローアップ(レビュー指摘の整理)

- `flex`(CPU)バックエンドは PyTorch 参照とのパリティテスト用。本番の推論は GPU(`gpu` feature)で行い、アプリ側に CPU へのフォールバックは作らない。
- 参照データ・チェックポイントが無い環境ではパリティテストは `eprintln!` して戻る(CI を落とさない)。数値検証が必要なときは `IRODORI_REF_DIR` を設定して実行する。
- 参照音声は wav / flac のみ。mp3 などは未対応(変換して渡す)。
- フォローアップ: `RmsNorm` / 読み戻しヘルパの共通化(`Linear` は `nn` にまとめた。長さ予測と条件の射影は別実装のまま)、`Conv` の重み二重保持の解消(VRAM 削減)、`gpu_device()` の `Result` 化。
