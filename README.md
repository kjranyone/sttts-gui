<div align="center">

<img src="assets/app-logo.png" alt="sttts-gui" width="160">

# sttts-gui

**English** · [日本語](README.ja.md) · [简体中文](README.zh-CN.md)

**Speak, and be heard in another voice.**

A voice app for Windows that transcribes your microphone in real time and reads it aloud in the voice of your choice
with [Irodori-TTS](https://github.com/Aratako/Irodori-TTS).<br>
Everything from the UI to the mic, VAD, ASR and TTS runs in **a single Rust process**. No Python, no PyTorch.

![Rust 1.95+](https://img.shields.io/badge/Rust-1.95%2B-8b6cf0?logo=rust&logoColor=white)
![Windows 11](https://img.shields.io/badge/Windows-11-ff9ec7?logo=windows11&logoColor=white)
![GPU: Vulkan](https://img.shields.io/badge/GPU-Vulkan%20%2F%20wgpu-8b6cf0)
![No Python](https://img.shields.io/badge/Python-not%20required-7ff0c8)
[![License: MIT](https://img.shields.io/badge/License-MIT-ff9ec7)](LICENSE)

<img src="assets/screenshot.webp" alt="sttts-gui main window" width="880">

</div>

---

> [!NOTE]
> Speech recognition and synthesis are built for **Japanese**. Irodori-TTS is a Japanese TTS model, and the local ASR models are Japanese models. The UI language setting changes only the interface.

## Features

- 🎙️ **Starts reading before you finish talking** — confirmed sentences are synthesized and played in order. While you keep talking, playback follows from where each sentence ends
- 🦀 **Pure Rust inference** — Irodori-TTS and kotoba-whisper are reimplemented on [burn](https://burn.dev) and verified to match PyTorch numerically. RTF ≈ 0.07–0.13 on an Intel Arc B580
- 🎭 **Voice bank** — drag and drop about 10 seconds of reference audio and it speaks in that voice. Expression such as tempo and pauses in the original speech is also passed to Irodori
- 🔀 **Choice of ASR** — Nemotron 3.5 (with punctuation, local) / kotoba-whisper (local GPU) / Gemini Live (cloud)
- 🎚️ **ASIO support** — in ⚙ Settings, choose the driver (WASAPI / each ASIO driver), then the device for WASAPI or the channels for ASIO (input: single channels or a 2-channel pair; output: a 2-channel pair or a single channel)
- 📦 **Models are fetched automatically** — on first launch only what is needed is downloaded from HuggingFace. No manual setup
- 🌐 **UI in English / Japanese / Simplified Chinese** — starts in the Windows display language and can be switched at any time in ⚙ Settings
- ⏱️ **Latency always on screen** — the time from the end of your speech to the first sound (end of speech → first audio) is shown in the title bar every time

## Use it from your AI agent

To give an AI agent (Claude Code, etc.) character voices, paste this line into the agent's chat as is. You do not need to clone this repository or build anything:

```text
Install sttts-say and its Agent Skill by following https://raw.githubusercontent.com/kjranyone/sttts-gui/main/skills/sttts-say/INSTALL.md
```

The agent downloads the CLI for your machine from Releases and verifies it. Then it installs the Skill, checks that it runs, and tells you what it changed. After that, just ask, e.g. 「このセリフを落ち着いた女性の声で読んで」 ("read this line in a calm woman's voice"). The first synthesis downloads the model (about 3.5 GB). Windows x64 is supported; macOS (Apple Silicon) and Linux x64 are experimental. A GPU is required. See [Synthesizing from the command line](#synthesizing-from-the-command-line-sttts-say) for what it can do.

## Quick start

**Requirements**: Windows 11 / a Vulkan-capable GPU (Intel Arc, NVIDIA, AMD; tested on Intel Arc B570) / Rust 1.95 or later + MSVC build tools + [LLVM](https://github.com/llvm/llvm-project/releases) (libclang for generating the ASIO bindings; the ASIO SDK is fetched automatically at build time)

```powershell
git clone https://github.com/kjranyone/sttts-gui.git
cd sttts-gui
.\dev.ps1            # build and launch (models are downloaded on first run)
```

| Command | Purpose |
|---|---|
| `.\dev.ps1 -Mode real` | Launch with the real engine (no prompt) |
| `.\dev.ps1 -Mode mock` | Check only the UI and wiring, without models |
| `.\dev.ps1 -DebugBuild` | Launch with the debug profile |
| `.\dev.ps1 say` | Build only the CLI (`target
elease\sttts-say.exe`) |
| `./dev.sh say` | The same on macOS / Linux (`dev.sh` takes the same commands as `dev.ps1`; the GUI is Windows-only) |
| `cargo run --release -p sttts-gui -- --real` | Launch directly without the script |

Models take Irodori-TTS ≈3GB + codec ≈0.4GB + the ASR you choose. The HuggingFace cache (`~/.cache/huggingface/hub`) is shared.

### Distributing the exe

`target/release/sttts-gui.exe`, built with `cargo build --release`, runs on its own (icon, VAD model and onnxruntime are embedded). Settings and the voice bank (`data/`) and generated WAVs (`output/`) are stored in:

1. `STTTS_ROOT`, if the environment variable is set
2. The exe's folder, if it is writable next to the exe (portable use, e.g. on a USB drive)
3. `%LOCALAPPDATA%\sttts-gui`, if it is not writable (Program Files, etc.)

The macOS / Linux builds (`sttts-say` only, experimental) never write next to the executable: without `STTTS_ROOT` they use `~/Library/Application Support/sttts-gui` (macOS) or `$XDG_DATA_HOME/sttts-gui`, falling back to `~/.local/share/sttts-gui` (Linux).

The target machine needs the [Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist) (x64) and a GPU driver with DirectX 12 / Vulkan support.

> [!IMPORTANT]
> **Use headphones.** The mic stays open during playback (there is no echo cancellation). With speakers, the mic picks up the synthesized voice, which is transcribed and spoken again automatically, in a loop.

## How it works

```mermaid
flowchart LR
    mic["🎙️ Mic<br/>cpal → 16kHz"] --> vad["Silero VAD"]
    vad --> asr["ASR worker<br/>Nemotron / kotoba / Gemini"]
    asr -- "partial (in progress)" --> commit["Commit stable<br/>sentences early"]
    asr -- "final" --> commit
    commit --> chunk["Sentence chunking<br/>first chunk 8–12 morae"]
    chunk --> tts["Irodori-TTS<br/>burn / wgpu (GPU)"]
    tts --> play["🔊 Play each chunk<br/>as soon as it is ready"]
```

Irodori-TTS synthesizes whole sentences, without streaming. So the app does pseudo-streaming: **split sentences into chunks → synthesize each chunk → play whatever is ready**. Time to first audio is proportional to the length of the first chunk, so only the first chunk is cut short.

Everything runs in one process. The GUI ([GPUI](https://github.com/zed-industries/zed/tree/main/crates/gpui) / gpui-kit) and the engine are connected by channels, and VAD, ASR and TTS each run on their own thread. The level meter keeps moving even during heavy decoding. See [Advanced settings and tuning](docs/configuration.md) (Japanese) for details.

## Usage

The screen separates *what you said*, *how it is delivered* and *which voice delivers it*.

| Area | What you can do |
|---|---|
| **Stream** (center) | One card = what you said (top) and the voice that delivered it (bottom). After delivery: ▶ play again / 📁 show the saved WAV in its folder / ↻ speak again with the current voice / correct |
| **Input box** (bottom) | Type text and **Speak** (Ctrl+Enter). **Stop** discards audio that is playing or not yet played |
| **Live** | Start/stop the mic, and the input level |
| **Audio queue** | With "Auto play" ON, recognized sentences are read aloud as they are. With it OFF, each stops at its card so you can speak, correct or skip it. "Match tempo and pauses" reflects the speed of the original speech |
| **Voice** | Pick a voice from the bank and give a speaking-style instruction (Irodori's caption) |
| **Recognition** | Switch between cloud (Gemini) and local, and enter the Gemini API key |
| **⚙ Settings** | Settings you decide once per machine: display language, input/output devices, TTS model |

The acting palette and emoji-based expression are described in [Expression instructions for Irodori](docs/irodori-annotations.md), and the mechanism for reproducing the way you speak in [Design for reconstructing delivery](docs/acting-reconstruction-design.md) (both in Japanese).

### Using the audio in a video

Every line the app speaks is saved as one WAV, in a folder per launch, numbered in the order it was spoken and named after the start of the line:

```text
output/2026-10-11_153012/
  001_おはよう。まだ眠いけど.wav   # the line, joined into one file
  001_おはよう。まだ眠いけど.srt   # subtitles (one cue per synthesized chunk)
  001_おはよう。まだ眠いけど.json  # text, caption, seed and timings
  002_ねえ、今日の天気って.wav
```

Drop the folder into a video editor and the clips line up in the order they were spoken. 📁 on a card opens the folder with that line's WAV selected, so you can drag it into the editor, and "Open" under "Audio queue" opens `output/`. Cancelled lines are not saved.

### Voice bank

Drag and drop reference audio (wav / flac, about 10 seconds) onto the window, or pick it with "+" under "Voice". Imported audio goes into `data/voices/` and is selected right away. Drop an image (png / jpg / webp) to make it the icon of the selected voice. The gear next to "+" opens the voice library, where you can preview voices, set their icons and delete them (deleting asks for confirmation).

Thirty-eight preset voices come with the app, so you can speak as a character without preparing a voice sample. Thirty of them are anime-style characters (15 female, 15 male): synthetic voices designed from a caption describing the voice, age and manner, synthesized with [Irodori-TTS v4.1 Anime](https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime), except the four deep ones (Queen, Butler, Villain, Old man), which were made with Irodori-TTS v4.1 Small. The other eight are synthetic voices made with Gemini TTS. None is a recording of a real person.

| Group | Voices (the name in code is what you pass to `sttts-say --voice`) |
|---|---|
| Female (20) | Genki girl `genki`, Kuudere `kuudere`, Tsundere `tsundere`, Older sister `oneesan`, Narrator `narrator`, Idol `idol`, Little sister `imouto`, Catgirl `neko`, Gyaru `gyaru`, Class president `meganekko`, Ojou-sama `ojousama`, Yandere `yandere`, Delinquent girl `sukeban`, Maid `maid`, Shrine maiden `miko`, Female warrior `warrior`, Teacher `sensei`, Witch `witch`, Teasing older girl `koakuma`, Queen `queen` |
| Male (18) | Middle-aged man `ojisan`, Young man `seinen`, Boy `shounen`, Little boy `shota`, Young master `bochama`, Hot-blooded hero `hero`, Geek `otaku`, Big brother (aniki) `aniki`, Delinquent `yankee`, Android `android`, Prince `prince`, Senpai `senpai`, Samurai `samurai`, Intellectual `megane`, Chuunibyou `chuuni`, Old man `elder`, Villain `villain`, Butler `butler` |

They are written to `data/voices/` on first launch and can be used or deleted like your own; a deleted preset does not come back on its own (restore it from the voice library), and a voice of yours with the same name is never overwritten. The voice list and the voice library group the bundled voices under Female and Male (the list can be searched). The 30 Irodori presets also keep the caption they were designed with and their seed in `data/voices/<name>.json`, and `tools/voice-presets/make_irodori_presets.ps1` rebuilds them.

> [!CAUTION]
> Only use reference audio from people who have given their consent. The Irodori-TTS model cards prohibit impersonating real people and creating deepfakes.

### Synthesizing from the command line (sttts-say)

`sttts-say.exe` turns lines into WAV files without opening the GUI. Agents (Agent Skills) and video workflows can use it to have a character "say this line like that".

```powershell
sttts-say speak --text "ねえ、聞いて!" --voice mio --style "興奮気味に" --out s01.wav
sttts-say render ep1.jsonl          # a whole script (JSONL); only changed lines are re-synthesized
sttts-say audition --text "はじめまして" --caption "明るい少女の声" --count 6
sttts-say voice save mio --from <chosen take>.wav   # pin the character with the take as reference audio
sttts-say model use v5-small        # switch to the higher-quality RF model (slower; recorded once)
```

`sttts-say model list` shows the models you can choose:

| Model | Download | Use |
|---|---|---|
| `v5-small-mf` (default) | 4.8 GB | The MeanFlow version of [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small), 4 steps. Fast enough for conversation. Delivery is written as tags in the text (`[cheerful, animated]`, `<whisper>…</whisper>`) instead of emoji. Cannot design a voice from a caption (use reference audio) |
| `v5-small-pdd4` | 4.7 GB | v5 Small distilled by DeNA with [Parallel Decoding Distillation](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step), 4 steps. As fast as `v5-small-mf`, and unlike it, can design a voice from a caption. The number of steps is fixed |
| `v5-small-pdd2` | 4.7 GB | The [2-step version](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step) of the PDD model: half the steps, slightly less accurate and natural |
| `v5-small` | 4.7 GB | The RF version of v5 Small (40 steps with guidance, 1.2B parameters). The most expressive, and can design a voice from a caption. About 20x the computation; up to 60 seconds per chunk |
| `v5-small-int8` | 1.4 GB | `v5-small` with int8 weights, for GPUs with little memory |
| `v4.1-small-mf` | 3.1 GB | The previous default. MeanFlow, 4 steps; delivery is written as emoji. Smaller download and less GPU memory than v5 |
| `v4.1-small` | 3.1 GB | RF, 40 steps with guidance. More accurate kanji reading and voice cloning, about 20x the computation |
| `v4.1-small-int8` | 0.9 GB | `v4.1-small` with int8 weights: about a quarter of the GPU memory for its main layers, for GPUs with little memory |
| `v4.1-anime` | 3.1 GB | `v4.1-small` fine-tuned on anime-style speech by [phasefield-audio](https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime). Captions and emoji may act differently from `v4.1-small` |
| `v4.1-anime-int8` | 0.9 GB | `v4.1-anime` with int8 weights |
| `v4-large` | 13 GB | 3.3B parameters. Follows captions and long reference audio best. Needs about 16 GB of GPU memory |
| `v4-large-int8` | 3.8 GB | `v4-large` with int8 weights, for mid-range GPUs |

The CLI does not have to be real time, so the slower, more accurate models suit it. The choice is stored in `data/backend.json` (`tts.model`); the GUI keeps its own choice under Advanced settings. The v4 Large models are subject to the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) because their text encoder derives from T5Gemma 2.

Prebuilt binaries are on [Releases](https://github.com/kjranyone/sttts-gui/releases) (including a CLI-only zip). Builds of `sttts-say` for macOS (Apple Silicon) and Linux x64 are there too, but they are experimental: built and tested in CI, not yet verified on real hardware (macOS uses Metal; Linux needs a Vulkan driver and OpenSSL 3; if macOS blocks the unsigned binary, run `xattr -d com.apple.quarantine sttts-say`). To build from source, run `.\dev.ps1 say` (Windows) or `./dev.sh say` (macOS / Linux), or `cargo build --release -p sttts-say`. Only one process uses the GPU at a time (it stops with an error while the GUI is synthesizing). `speak` / `render` / `audition` run in a background `sttts-say` process that keeps the model loaded, so after the first call each call skips loading it (about 1 s instead of 6 s for a short line with the default model). It starts by itself, exits after 10 minutes without requests or with `sttts-say stop`, and hands the GPU to the GUI when the GUI starts while it is idle. See [sttts-say](docs/sttts-say.md) (in Japanese) for the design and [`skills/sttts-say/SKILL.md`](skills/sttts-say/SKILL.md) for the Skill.

## Models

| Role | Model | Runs on | Notes |
|---|---|---|---|
| TTS | [Irodori-TTS v5 Small MeanFlow](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) | GPU (burn / wgpu) | Default. 4 steps. Tags in the text, a style caption, several reference audio files, up to 60 seconds per chunk. No CPU inference |
| TTS | [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) (RF) and its [int8 version](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized) | GPU (burn / wgpu) | 40 steps with guidance (CFG). Can design a voice from a caption. For `sttts-say` and other offline use |
| TTS | [Irodori-TTS v4.1 Small MeanFlow](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF) | GPU (burn / wgpu) | The previous default. RTF ≈ 0.07–0.13 (Arc B580) |
| TTS | [Irodori-TTS v4.1 Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small) (RF) and its [int8 version](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-Quantized) | GPU (burn / wgpu) | 40 steps with guidance (CFG): more accurate, about 20x the computation. For `sttts-say` and other offline use |
| TTS | [Irodori-TTS v4 Large](https://huggingface.co/Aratako/Irodori-TTS-v4-Large) (RF) and its [int8 version](https://huggingface.co/Aratako/Irodori-TTS-v4-Large-Quantized) | GPU (burn / wgpu) | 3.3B parameters, T5Gemma 2 text encoder ([Gemma Terms of Use](https://ai.google.dev/gemma/terms)) |
| ASR | Nemotron 3.5 ASR streaming 0.6B | CPU (onnxruntime) | **Outputs punctuation**, whisper large-v3 class accuracy. Partial results continue from the previous computation, so they are cheap. Weak on runs of vowels only (e.g. 「あいうえお」) |
| ASR | [kotoba-whisper-v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) | GPU (burn / wgpu) | Default. No punctuation. About 4 s for a 10-second utterance |
| ASR | Gemini 3.5 Transcribe Live | Cloud | Fastest. Requires an API key (entered in the GUI and stored encrypted with DPAPI) |
| VAD | [Silero VAD](https://github.com/snakers4/silero-vad) | CPU (ONNX) | Embedded in the binary |

## Project layout

```
crates/
├── gui/        GPUI client. Starts the engine in-process
├── say/        CLI (sttts-say): synthesize lines without the GUI
├── engine/     Backend: config, chunking, TTS worker, live session
├── protocol/   GUI ⇄ engine message types
├── i18n/       UI language (en / ja / zh) and inline translations
├── irodori/    Pure Rust inference for Irodori-TTS (design and accuracy → docs/irodori-rs.md)
├── whisper/    Pure Rust inference for kotoba-whisper
├── nemotron/   Nemotron 3.5 ASR (ONNX)
├── gemini/     Gemini Live API client
├── audio/      Mic, resampling, Silero VAD
└── hub/        HuggingFace Hub cache lookup and automatic downloads
```

## Development

```powershell
cargo test -p sttts-engine          # verify the whole pipeline without real models or devices
cargo test --workspace --release    # all crates (parity tests without reference data are skipped)
```

The engine takes the outside world (devices, models) through the `Platform` trait. Tests plug in a fake mic, VAD, ASR and TTS and verify mic-first startup, the stop → restart cooldown, cancellation and incremental reading. The reference data for the PyTorch parity tests can be generated with the scripts in `tools/reference/` (not needed to run the app).

UI text is written inline with all three languages side by side (`tr!("English", "日本語", "中文")`), so a missing translation is a compile error.

Read [AGENTS.md](AGENTS.md) (Japanese) before contributing: it covers the hardware testing policy and the design principles.

The release procedure is in [docs/releasing.md](docs/releasing.md) (Japanese).

## Troubleshooting

| Symptom | Fix |
|---|---|
| The GPU cannot be initialized | Check for a Vulkan-capable GPU and driver (update Intel Arc to the latest driver). There is no automatic fallback to CPU |
| "The speech synthesis device stopped" | The GPU device was lost. Restart the app |
| Speech is cut at short pauses mid-sentence | Raise `asr.vad_min_silence_ms` to 350–400 |
| The synthesized voice is picked up and loops | Use headphones |
| The first utterance takes a long time | The first run downloads models and prepares GPU kernels. From the second run on, loading starts in the background right after launch |
| The mic cannot be opened | Release exclusive use by other apps. The input device can be chosen in ⚙ Settings |
| An ASIO device cannot be opened | Only one ASIO driver can be open at a time, so input and output cannot use different ASIO drivers (use the same driver for both, or WASAPI for one side). Also check that no other app such as a DAW holds it. Sample rate and buffer follow the driver's control panel |
| The build cannot find `asiodrivers.h` | `%TEMP%\asio_sdk` was left behind with its contents gone. Delete the folder and rebuild to fetch the SDK again |
| Recognition is slow | Choose Gemini, or locally use `asr.engine: "nemotron"` |

Logs appear in the bottom panel of the GUI and in `data/gui.log` (recreated on every launch). The list of settings keys is in [docs/configuration.md](docs/configuration.md) (Japanese).

## Code signing policy

Windows releases on [GitHub Releases](https://github.com/kjranyone/sttts-gui/releases) are built from this repository by GitHub Actions ([release workflow](.github/workflows/release.yml)), and each release is approved manually before signing.

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

> Status: the application to SignPath Foundation is in progress. Until it is approved, releases are not signed; verify downloads with `SHA256SUMS.txt`.

Team roles:

- Authors (may change the source without further review): [@kjranyone](https://github.com/kjranyone)
- Reviewers (review changes from other contributors): [@kjranyone](https://github.com/kjranyone)
- Approvers (approve each signing request): [@kjranyone](https://github.com/kjranyone)

Privacy: see the [privacy policy](PRIVACY.md). In short, the programs send nothing except model downloads from Hugging Face (can be disabled with `HF_HUB_OFFLINE=1`) and, only if you choose cloud recognition, your speech to Google Gemini.

## Credits

- [Irodori-TTS](https://github.com/Aratako/Irodori-TTS) (MIT) with [v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) and [Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim) (MIT), and [SilentCipher](https://huggingface.co/sony/silentcipher) for watermarking. Each model card has ethical usage restrictions in addition to its license
- [kotoba-whisper-v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) (Apache-2.0)
- Nemotron 3.5 ASR streaming (code Apache-2.0 / weights OpenMDW-1.1)
- [silero-vad](https://github.com/snakers4/silero-vad) (MIT, `crates/audio/assets/LICENSE`)
- Preset voices (`crates/engine/assets/voices/`, MIT like the rest of this repository): eight generated with Google Gemini TTS, thirty anime-style characters generated with [Irodori-TTS v4.1 Anime](https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime) (MIT, fine-tuned by phasefield-audio) and Irodori-TTS v4.1 Small (`tools/voice-presets/`)
- [burn](https://burn.dev) (Apache-2.0 / MIT), onnxruntime (MIT), gpui-kit / Zed GPUI (Apache-2.0)

## License

[MIT](LICENSE). `crates/nemotron/` is Apache-2.0 (`crates/nemotron/LICENSE`) because it derives from a reference implementation.

Model weights are not included in this repository and are subject to their own licenses and usage restrictions (see Credits above).
