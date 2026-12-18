# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.2] - 2026-12-18

### Added

- Models `v5-small-pdd4` and `v5-small-pdd2`: Irodori-TTS v5 Small distilled by DeNA with Parallel Decoding Distillation (PDD), in 4 and 2 fixed steps (4.7 GB each). They need about as much computation as `v5-small-mf`, and unlike it they can design a voice from a caption (without reference audio). Choose one under Advanced settings or with `sttts-say model use v5-small-pdd4`. `sttts-say model list` reports their `method` as `pdd`.

## [0.2.1] - 2026-12-17

### Fixed

- macOS (Metal): the int8 models, and every model synthesized with `tts.precision` `fp16` (the default for the v5 models), produced noise instead of speech. The matrix-multiply kernel for int8 / 16-bit weights wrote its weight tile one vector component at a time, and on Metal only the first component of each write took effect. The kernel now writes whole vectors; results on other GPUs are unchanged.

## [0.2.0] - 2026-12-14

### Added

- Irodori-TTS v5 Small: three new models, `v5-small-mf` (MeanFlow, 4 steps, 4.8 GB; the new default, see Changed), `v5-small` (RF, 4.7 GB) and `v5-small-int8` (int8 weights, 1.4 GB). Choose one under Advanced settings or with `sttts-say model use v5-small`.
  - Delivery is written as tags in the text instead of emoji: free-form `[cheerful, animated]`, `[pause]`, `[soft inhalation]`, and the range tags `<whisper>` `<emphasis>` `<soft>` `<fast>` `<slow>` `<stress>` `<forceful>` (closed with `</whisper>` etc.). The app's automatic delivery (tempo, emotion) is sent as the matching tag on these models.
  - The style of an utterance (`style` in `sttts-say`, the delivery plan in the GUI) is passed as v5's Style caption, separately from the voice. A voice comes from reference audio or from a caption, not both, and `v5-small-mf` cannot design a voice from a caption. A caption (the GUI's "Speaking style" field, a voice file's `caption`) designs the voice only with `v5-small` / `v5-small-int8` and no reference audio; otherwise it is passed in the Style caption.
  - With a v5 model, the "Acting" palette above the input box offers tags instead of emoji: the seven range tags (they wrap the selected text) and twelve common bracket tags.
  - All reference audio files of a voice are used, concatenated in order (the v4 models use the first one). One chunk can be up to 60 seconds long.
  - New `tts.sampling` keys: `cfg_scale_voice`, `cfg_scale_style`, `cfg_scale_tag`, `cfg_min_t_voice`, `cfg_min_t_style`, `cfg_min_t_tag`, `max_text_len`, `max_voice_len`, `max_style_len`, and `original_text` + `continuation_wav` to generate a line as the continuation of existing audio. `cfg_scale`, `cfg_scale_caption` and `cfg_guidance_mode: "joint"` are v4-only and are an error on v5.
- `tts.sampling.max_seconds` can be left empty (`null`, the new default) to use the model's own limit: 30 seconds for v4, 60 for v5.
- 30 anime-style character voices as bundled presets, 15 female and 15 male: `idol`, `imouto`, `neko`, `gyaru`, `meganekko`, `ojousama`, `yandere`, `sukeban`, `maid`, `miko`, `warrior`, `sensei`, `witch`, `koakuma`, `queen`, `shota`, `bochama`, `hero`, `otaku`, `aniki`, `yankee`, `android`, `prince`, `senpai`, `samurai`, `megane`, `chuuni`, `elder`, `villain`, `butler`. Each was designed from a caption (voice, age, manner) and synthesized with Irodori-TTS v4.1 Anime by phasefield-audio (26 voices) or Irodori-TTS v4.1 Small (the four deep voices); none is a recording of a real person. With the eight existing presets the app now bundles 38 voices, which makes `sttts-gui.exe` and `sttts-say.exe` about 12 MB larger.
- The voice list is grouped into Female / Male / Your voices and has a search box. Bundled voices show a readable name (e.g. ツンデレ); the name `sttts-say` uses (`--voice tsundere`) appears under it in the voice library.
- The Irodori presets keep the caption they were designed with and their seed in `data/voices/<name>.json`, so `sttts-say` can redo their reference audio. `tools/voice-presets/make_irodori_presets.ps1` rebuilds them from `irodori_presets.json`.

### Changed

- **BREAKING: the default TTS model is now `v5-small-mf`** (Irodori-TTS v5 Small MeanFlow) instead of `v4.1-small-mf`. It applies where no model has been chosen: a new GUI install, and `sttts-say` when `tts.model` is not set in `data/backend.json`. The GUI keeps a model you chose under Advanced settings.
  - The first use downloads 4.8 GB.
  - The v5 models keep their weights in 16 bits by default (`tts.precision` unset means `fp16` for v5, `fp32` for v4). v5 has a separate caption backbone and with `fp32` needs about 6.5 GB of GPU memory during synthesis; when that does not fit, synthesis becomes several to dozens of times slower. With `fp16` the speed is the same as `v4.1-small-mf`. Set `tts.precision` to `"fp32"` for the checkpoint's exact values.
  - Emoji in the text no longer steer the delivery; use tags (see Added). Scripts written with emoji need `sttts-say model use v4.1-small-mf`, or rewriting with tags.
  - `sttts-say render` re-synthesizes every line of an existing script once, because the model is part of each take's settings, and seeds do not carry over between models. Run `sttts-say model use v4.1-small-mf` to keep the previous behaviour.
  - A voice made of caption + seed only (no reference audio) has no fixed speaker on this model. Designing a voice from a caption (`sttts-say audition --caption`) needs `sttts-say model use v5-small`.

## [0.1.8] - 2026-10-26

### Changed

- The int8 models (`v4.1-small-int8`, `v4.1-anime-int8`, `v4-large-int8`) synthesize about 3-4x faster on the GPU: their int8 weights are now read directly by the matrix-multiply kernel instead of being converted to a temporary f32 copy for every layer. On an Arc B580, 40-step sampling of a 1.5-second line with `v4-large-int8` went from 10.0 to 2.6 seconds, and the first warm-up from 55 to 18 seconds. The audio is the same as before (within one 16-bit step).

### Fixed

- A sentence longer than `pipeline.chunk_max_chars` (80 by default) is split at a comma or a word boundary near the middle. `sttts-say` used to cut it at exactly 80 characters, often inside a word, leaving a short tail such as `ます。` that was synthesized on its own and drawn out.

## [0.1.7] - 2026-10-22

### Added

- `sttts-say version` (also `--version` / `-V`) prints `{"version": "X.Y.Z"}`.
- Each take in the `sttts-say` results (`speak`, `render`, `audition`) has `synth_ms`, the time spent synthesizing it in that call (`0` for a line `render` left unchanged; model loading is not included).

### Changed

- Paths in `sttts-say` results are always absolute. On Windows they no longer start with `\\?\` (which ffmpeg's concat lists and some other tools reject), and `--out` / `--out-dir` / script paths given as relative paths are reported as absolute paths.
- `sttts-say render` compares reference audio by content only, so moving the app folder no longer re-renders lines whose voice has reference audio.
- Irodori-TTS's notes during synthesis (predicted duration, ignored options, trimmed reference audio, missing watermark) follow the display language in the GUI log and on `sttts-say`'s stderr.

## [0.1.6] - 2026-10-22

### Added

- `tts.precision` in `data/backend.json`. Set it to `"fp16"` to keep the weights of Irodori-TTS's fully connected layers in 16 bits (IEEE half precision) on the GPU, for when GPU memory is short. With the default model, it uses 2.2 GB of resident GPU memory instead of 3.5 GB, and synthesis is slightly faster (8 seconds of audio on an Intel Arc B580: 0.48 s → 0.43 s); loading takes about 0.4 s longer. Computation stays in 32 bits, but the output changes by the rounding of the weights, and in some utterances about half a second of a phrase comes out with a different delivery. The default stays `"fp32"`, so output is unchanged unless you opt in. In `sttts-say`, the precision is part of the incremental-render key, so changing it renders the takes again.

### Fixed

- Watermarking long utterances no longer runs out of GPU memory. The SilentCipher watermark now runs as one GPU pass with its own kernels and needs about 2.1 GB of temporary memory for 30 seconds of audio instead of 5.5 GB. On a 12 GB Intel Arc B580, watermarking 30 seconds of audio took 10–12 s because memory overflowed into system RAM; it now takes about 0.9 s, and peak GPU memory during synthesis drops from 10.8 GB to 6.5 GB. Short utterances are also watermarked faster (7 seconds of audio: 0.22 s → 0.12 s).

## [0.1.5] - 2026-10-21

### Changed

- Irodori-TTS runs about 3–7× faster on the GPU. Matrix multiplication (including attention), the codec's convolutions and parts of the DiT now use hand-written WGSL kernels instead of burn's defaults, CFG passes run as one batch, and the codec decodes in 4-second windows instead of 1-second ones. On an Intel Arc B580, 8 seconds of audio take 0.35 s with the default MeanFlow model (was 1.55 s) and 1.83 s with RF models (was 6.2 s); 30 seconds take 1.1 s (was 6.6 s) and 9 s (was 62 s). Warm-up is also shorter. Decoding uses about 0.45 GB more GPU memory. Output differs from before only at the level of floating-point rounding.

## [0.1.4] - 2026-10-13

### Fixed

- `sttts-say` did not write the bundled preset voices to `data/voices/` (only the GUI did), so a CLI-only install had no voices with reference audio. Any `sttts-say` command now writes the missing presets, like the GUI; deleted presets are still not restored.

## [0.1.3] - 2026-10-12

### Added

- Models `v4.1-anime` and `v4.1-anime-int8`: Irodori-TTS v4.1 Anime by phasefield-audio, v4.1 Small (RF) fine-tuned on anime-style speech. Captions and emoji may act differently from `v4.1-small`. Choose it with `sttts-say model use v4.1-anime` or in the GUI's Advanced settings.

### Changed

- Agent Skill (`skills/sttts-say/SKILL.md`): the agent chooses the model, voice and take itself and reports its choices instead of asking the user, picks takes by checks it can make without hearing them, and always synthesizes with a voice that has reference audio (a bundled preset or one it makes first) so the output stays stable from line to line and across models.

## [0.1.2] - 2026-10-11

### Added

- GUI: each card has 📁, which opens the folder with that line's WAV selected, so it can be dragged into a video editor. "Open" under "Audio queue" opens `output/`.
- GUI: each saved line gets subtitles (`.srt`, one cue per synthesized chunk) and a record (`.json`: text, caption, seed, timings) next to its WAV.

### Changed

- GUI: spoken audio is saved as one WAV per line instead of one per chunk, in a folder per launch, numbered in the order it was spoken and named after the start of the line (`output/2026-10-11_153012/003_そっか、今日もおつかれさま。.wav`). Cancelled or failed lines are no longer saved.

## [0.1.1] - 2026-10-11

### Added

- Model choice: Irodori-TTS v4.1 Small (RF, 40 steps with classifier-free guidance) besides the default v4.1 Small MeanFlow. It reads kanji and clones voices more accurately at about 20 times the computation, which suits `sttts-say`. Choose it with `sttts-say model use v4.1-small` (recorded in `data/backend.json` as `tts.model`) or in the GUI's Advanced settings.
- More models: `v4.1-small-int8` (int8 weights, about a quarter of the GPU memory for the main layers), `v4-large` (Irodori-TTS v4 Large, 3.3B parameters, T5Gemma 2 text encoder; subject to the Gemma Terms of Use) and `v4-large-int8`. Int8 weights stay int8 in GPU memory.
- `sttts-say model list` / `model use NAME`.
- One-line install for AI agents: paste the line from the README into the agent and it installs `sttts-say` and its Agent Skill by following `skills/sttts-say/INSTALL.md` (download, checksum, `PATH`, Skill, check).
- `sttts-say` keeps the model loaded in a background process between calls, so after the first call a short line takes about 1 s instead of 6 s with the default model. It starts by itself, exits after 10 minutes without requests or with the new `sttts-say stop`, and gives the GPU to sttts-gui when the GUI starts while it is idle.
- The RF sampler options of Irodori in `tts.sampling` (and in the GUI's synthesis parameters): `cfg_scale_text`, `cfg_scale_caption`, `cfg_scale_speaker`, `cfg_scale`, `cfg_guidance_mode`, `cfg_min_t`, `cfg_max_t`, `truncation_factor`, `rescale_k`, `rescale_sigma`, `speaker_kv_scale`, `speaker_kv_min_t`, `speaker_kv_max_layers`, `speaker_uncond_mode`, `t_schedule_mode`, `sway_coeff`.
- Eight preset voices (`genki`, `kuudere`, `narrator`, `ojisan`, `oneesan`, `seinen`, `shounen`, `tsundere`), synthetic voices made with Gemini TTS. They are written to `data/voices/` on first launch of the GUI or `sttts-say`; deleted presets are not restored and existing voices with the same name are kept.
- Voice library: a panel opened from the gear next to "+" under Voice, to preview voices, set their icons, delete them (with confirmation) and restore deleted bundled voices. Deleting a voice also removes its `sttts-say` settings (`NAME.json`).
- Each card shows the seed its voice was synthesized with. Click it to make it the fixed seed, so a voice you liked while on random can be used again.

### Changed

- The delete button next to the voice selector is gone; voices are deleted from the voice library instead, so a click meant for "+" cannot delete one.
- `tts.num_steps` and `tts.sampling.num_steps` default to the model's own step count (4 for MeanFlow, 40 for RF) when unset.

### Fixed

- The "loading" bar for speech synthesis disappeared once the model was loaded, although the warm-up synthesis that follows was still running (about a minute with v4 Large), so the app looked unresponsive. The bar now stays until the warm-up is done.

## [0.1.0] - 2026-10-10

### Added

- `sttts-say`: a command-line tool that synthesizes lines with Irodori-TTS without the GUI, for agents (Agent Skills) and video workflows.
  - Voices (`data/voices/NAME.wav` + `NAME.json` with caption / seed / sampling), takes with a reproducible record (`--like`), seed auditions, and promotion of a take to a reference voice (`voice save`).
  - Incremental rendering of JSONL scripts, with per-chunk timings for subtitles.
  - Agent Skill in `skills/sttts-say/SKILL.md`.
- Only one process uses the GPU at a time (sttts-gui and sttts-say exclude each other with a lock file).
- Release builds on GitHub Releases: `sttts-gui` (GUI + CLI) and a CLI-only `sttts-say` archive for Windows x64, with SHA-256 checksums.
- UI in English, Japanese and Simplified Chinese. It follows the Windows display language and can be switched in ⚙ Settings; READMEs in all three languages.
- `HF_HUB_OFFLINE=1` disables model downloads (only models already in the cache are used).
- Windows version information (product name `sttts-gui`, version from `Cargo.toml`) in both executables.
- Privacy policy (`PRIVACY.md`) and code signing policy (README).
- Experimental `sttts-say` builds for macOS (Apple Silicon) and Linux x64. They are built and unit-tested in CI but not yet verified on real hardware. Data goes to `~/Library/Application Support/sttts-gui` (macOS) or `~/.local/share/sttts-gui` / `$XDG_DATA_HOME/sttts-gui` (Linux).
- CI on Windows, macOS and Linux.

### Changed

- `sttts-engine`: the mic, VAD and ASR are behind the `live` feature (on by default); `sttts-say` is built without them.
- After you finish an utterance and start the next one, the previous card shows "Transcribing…" instead of a second "Listening…".

### Fixed

- An utterance too short to be recognized no longer leaves a card stuck in "Listening…"; it is removed.
- Gemini: when the server sends no final transcript or completion signal after an utterance, the text received so far is used 2.5 s later instead of waiting 20 s and failing with "transcription timed out". The following utterances are no longer held up behind it.
- When reading aloud starts while you are still talking (long utterances), the card's text keeps growing with the recognition instead of freezing at the point reading started.
- Reading aloud while you are still talking no longer stops for the rest of a long utterance when the recognizer revises text it has already read (e.g. Gemini adding spaces); it carries on from the same position.
- Expression: "pausing as it goes" (間を取りながら) is no longer added to almost every utterance. Only gaps of 320 ms or more between speech count as pauses (ordinary breaks between phrases and the silence before/after the utterance no longer do), and only longer utterances (1.5 s or more of speech) get it.

[Unreleased]: https://github.com/kjranyone/sttts-gui/compare/v0.2.2...HEAD
[0.2.2]: https://github.com/kjranyone/sttts-gui/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/kjranyone/sttts-gui/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/kjranyone/sttts-gui/compare/v0.1.8...v0.2.0
[0.1.8]: https://github.com/kjranyone/sttts-gui/compare/v0.1.7...v0.1.8
[0.1.7]: https://github.com/kjranyone/sttts-gui/compare/v0.1.6...v0.1.7
[0.1.6]: https://github.com/kjranyone/sttts-gui/compare/v0.1.5...v0.1.6
[0.1.5]: https://github.com/kjranyone/sttts-gui/compare/v0.1.4...v0.1.5
[0.1.4]: https://github.com/kjranyone/sttts-gui/compare/v0.1.3...v0.1.4
[0.1.3]: https://github.com/kjranyone/sttts-gui/compare/v0.1.2...v0.1.3
[0.1.2]: https://github.com/kjranyone/sttts-gui/compare/v0.1.1...v0.1.2
[0.1.1]: https://github.com/kjranyone/sttts-gui/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/kjranyone/sttts-gui/releases/tag/v0.1.0
