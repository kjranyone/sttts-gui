<div align="center">

<img src="assets/app-logo.png" alt="sttts-gui" width="160">

# sttts-gui

[English](README.md) · [日本語](README.ja.md) · **简体中文**

**说出的话,换一个声音传达。**

一款 Windows 语音对话应用:实时转写麦克风中的语音,并用 [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)
以你选择的声音朗读出来。<br>
从界面到麦克风、VAD、ASR、TTS,全部**只在一个 Rust 进程中**运行。不需要 Python,也不需要 PyTorch。

![Rust 1.95+](https://img.shields.io/badge/Rust-1.95%2B-8b6cf0?logo=rust&logoColor=white)
![Windows 11](https://img.shields.io/badge/Windows-11-ff9ec7?logo=windows11&logoColor=white)
![GPU: Vulkan](https://img.shields.io/badge/GPU-Vulkan%20%2F%20wgpu-8b6cf0)
![No Python](https://img.shields.io/badge/Python-not%20required-7ff0c8)
[![License: MIT](https://img.shields.io/badge/License-MIT-ff9ec7)](LICENSE)

<img src="assets/screenshot.webp" alt="sttts-gui 主界面" width="880">

</div>

---

> [!NOTE]
> 语音识别和语音合成面向**日语**。Irodori-TTS 是日语 TTS 模型,本地 ASR 也是日语模型。界面语言设置只改变界面显示。

## 特点

- 🎙️ **话还没说完就开始朗读** — 按确定的句子依次合成、播放。即使你还在继续说,朗读也会从每句结束处跟上
- 🦀 **纯 Rust 推理** — 用 [burn](https://burn.dev) 重新实现了 Irodori-TTS 和 kotoba-whisper,并确认与 PyTorch 数值一致。在 Intel Arc B580 上 RTF ≈ 0.07〜0.13
- 🎭 **声音库** — 拖放约 10 秒的参考音频,就会用那个声音说话。原始说话方式中的语速、停顿等表现也会传给 Irodori
- 🔀 **可选 ASR** — Nemotron 3.5(带标点、本地)/ kotoba-whisper(本地 GPU)/ Gemini Live(云端)
- 🎚️ **支持 ASIO** — 在 ⚙ 详细设置中选择驱动(WASAPI / 各 ASIO 驱动),WASAPI 选择设备,ASIO 选择使用的声道(输入为单声道或 2 声道组合,输出为 2 声道组合或单声道)
- 📦 **自动获取模型** — 首次启动时只从 HuggingFace 下载需要的模型。无需手动准备
- 🌐 **英语 / 日语 / 简体中文界面** — 按 Windows 显示语言启动,可随时在 ⚙ 详细设置中切换
- ⏱️ **始终显示延迟** — 每次都会在标题栏显示从说完话到发出第一个声音的时间(说话结束 → 首音)

## 在 AI 智能体中使用

要让 AI 智能体(Claude Code 等)拥有角色声音,把下面这一行原样粘贴到智能体的对话框中。无需 clone 本仓库,也无需构建:

```text
请按照 https://raw.githubusercontent.com/kjranyone/sttts-gui/main/skills/sttts-say/INSTALL.md 的步骤安装 sttts-say 及其 Agent Skill
```

智能体会从 Releases 下载适合本机的 CLI 并校验。接着它会安装 Skill,确认能运行,并报告改动了什么。之后只需提出请求,例如「このセリフを落ち着いた女性の声で読んで」(用沉稳的女声读这句台词)。首次合成会下载模型(约 3.5 GB)。支持 Windows x64;macOS(Apple Silicon)与 Linux x64 为实验版。需要 GPU。功能详见[从命令行合成](#从命令行合成sttts-say)。

## 快速开始

**需要**:Windows 11 / 支持 Vulkan 的 GPU(Intel Arc、NVIDIA、AMD;已在 Intel Arc B570 上验证)/ Rust 1.95 及以上 + MSVC 构建工具 + [LLVM](https://github.com/llvm/llvm-project/releases)(用于生成 ASIO 绑定的 libclang;ASIO SDK 会在构建时自动获取)

```powershell
git clone https://github.com/kjranyone/sttts-gui.git
cd sttts-gui
.\dev.ps1            # 构建并启动(首次会自动下载模型)
```

| 命令 | 用途 |
|---|---|
| `.\dev.ps1 -Mode real` | 使用真实引擎启动(无交互) |
| `.\dev.ps1 -Mode mock` | 不使用模型,只检查界面和连接 |
| `.\dev.ps1 -DebugBuild` | 以 debug 配置启动 |
| `.\dev.ps1 say` | 只构建 CLI(`target
elease\sttts-say.exe`) |
| `./dev.sh say` | 在 macOS / Linux 上做同样的事(`dev.sh` 接受与 `dev.ps1` 相同的命令;GUI 仅支持 Windows) |
| `cargo run --release -p sttts-gui -- --real` | 不用脚本直接启动 |

模型大小为 Irodori-TTS ≈3GB + 编解码器 ≈0.4GB + 所选 ASR。与 HuggingFace 缓存(`~/.cache/huggingface/hub`)共用。

### 分发 exe

用 `cargo build --release` 生成的 `target/release/sttts-gui.exe` 可以单独运行(内置图标、VAD 模型和 onnxruntime)。设置和声音库(`data/`)、生成的 WAV(`output/`)保存在以下位置:

1. 设置了环境变量 `STTTS_ROOT` 时,保存在那里
2. exe 所在文件夹可写时,保存在 exe 的文件夹(放在 U 盘等处的便携用法)
3. 不可写时(Program Files 等),保存在 `%LOCALAPPDATA%\sttts-gui`

macOS / Linux 版(仅 `sttts-say`,实验性)不会写到可执行文件旁边:未设置 `STTTS_ROOT` 时,macOS 保存在 `~/Library/Application Support/sttts-gui`,Linux 保存在 `$XDG_DATA_HOME/sttts-gui`(未设置时为 `~/.local/share/sttts-gui`)。

分发目标需要 [Visual C++ 可再发行组件](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist)(x64),以及支持 DirectX 12 / Vulkan 的 GPU 驱动。

> [!IMPORTANT]
> **请使用耳机。** 播放期间麦克风保持打开(未实现回声消除)。如果用扬声器,麦克风会收录合成语音,将其转写后再次自动发话,形成循环。

## 工作原理

```mermaid
flowchart LR
    mic["🎙️ 麦克风<br/>cpal → 16kHz"] --> vad["Silero VAD"]
    vad --> asr["ASR 工作线程<br/>Nemotron / kotoba / Gemini"]
    asr -- "partial(中间结果)" --> commit["提前确定<br/>稳定的句子"]
    asr -- "final(最终结果)" --> commit
    commit --> chunk["按句分块<br/>首块 8〜12 拍"]
    chunk --> tts["Irodori-TTS<br/>burn / wgpu (GPU)"]
    tts --> play["🔊 每块合成后<br/>立即播放"]
```

Irodori-TTS 以句子为单位合成,不支持流式。因此采用伪流式:**把句子切成块 → 逐块合成 → 合成好就播放**。首音时间与首块长度成正比,所以只把首块切短。

整个程序在一个进程中运行。GUI([GPUI](https://github.com/zed-industries/zed/tree/main/crates/gpui) / gpui-kit)与引擎通过通道连接,VAD、ASR、TTS 各自在专用线程上运行。即使在繁重的解码期间,电平表也不会停。详情请参阅[高级设置与调优](docs/configuration.md)(日语)。

## 使用方法

界面把「说了什么 / 怎样表达 / 用哪个声音传达」分开显示。

| 位置 | 功能 |
|---|---|
| **流**(中央) | 一张卡片 = 说的内容(上)和传达它的声音(下)。传达后可以 ▶ 重新播放 / 📁 在文件夹中显示已保存的 WAV / ↻ 用当前声音重新发话 / 修改 |
| **输入框**(下方) | 输入文字后按 **发话**(Ctrl+Enter)。**停止** 会丢弃正在播放和尚未播放的音频 |
| **直播** | 开始/停止麦克风,以及输入电平 |
| **音频队列** | 「自动播放」开启时,识别出的句子会直接朗读。关闭时会停在卡片上,可选择发话、修改或不发话。「还原语速与停顿」会反映原始语音的速度 |
| **声音** | 选择声音库中的声音,以及说话方式提示(Irodori 的 caption) |
| **识别** | 切换云端(Gemini)和本地,输入 Gemini 的 API 密钥 |
| **⚙ 详细设置** | 每台电脑设定一次即可的项目:显示语言、输入输出设备、语音合成模型 |

表演调色板和用表情符号指示表现的方法见 [给 Irodori 的表现指示](docs/irodori-annotations.md),还原说话方式的机制见 [重建发话表现的设计](docs/acting-reconstruction-design.md)(均为日语)。

### 在视频中使用说出的语音

应用说出的每句台词都会保存为一个 WAV,放在每次启动的文件夹中。文件名是说话顺序的编号加台词开头:

```text
output/2026-10-11_153012/
  001_おはよう。まだ眠いけど.wav   # 一句台词拼接成的一个文件
  001_おはよう。まだ眠いけど.srt   # 字幕(每个合成块一条)
  001_おはよう。まだ眠いけど.json  # 文本、caption、seed 与时间区间
  002_ねえ、今日の天気って.wav
```

把整个文件夹拖进视频编辑软件,片段就会按说话顺序排列。卡片上的 📁 会打开文件夹并选中该句的 WAV,可以直接拖进编辑软件;「音频队列」中的「打开」会打开 `output/`。被停止的台词不会保存。

### 声音库

将参考音频(wav / flac,约 10 秒)拖放到窗口,或在「声音」中点「＋」选择。导入的音频放在 `data/voices/`,并会立即被选中。拖放图片(png / jpg / webp)会将其设为当前所选声音的图标。点击「＋」旁边的齿轮打开「声音库」,可以试听声音、设置图标和删除声音(删除前会确认)。

内置 38 个预设声音,无需自己准备参考音频即可直接用角色的声音说话。其中 30 个是动漫风格的角色(女性 15、男性 15):用描述音色、年龄和语气的 caption 设计,并以 [Irodori-TTS v4.1 Anime](https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime) 合成;只有 4 个低音(女王、管家、反派、老人)是用 Irodori-TTS v4.1 Small 制作的。其余 8 个是用 Gemini TTS 生成的合成声音。它们都不是真实人物的录音。

| 分组 | 声音(代码中的名称即传给 `sttts-say --voice` 的名称) |
|---|---|
| 女性(20) | 元气少女 `genki`、冷酷娇 `kuudere`、傲娇 `tsundere`、大姐姐 `oneesan`、旁白 `narrator`、偶像 `idol`、妹妹 `imouto`、兽耳娘 `neko`、辣妹 `gyaru`、委员长 `meganekko`、大小姐 `ojousama`、病娇 `yandere`、不良少女 `sukeban`、女仆 `maid`、巫女 `miko`、女战士 `warrior`、女教师 `sensei`、魔女 `witch`、小恶魔姐姐 `koakuma`、女王 `queen` |
| 男性(18) | 大叔 `ojisan`、青年 `seinen`、少年 `shounen`、小男孩 `shota`、小少爷 `bochama`、热血英雄 `hero`、宅男 `otaku`、大哥 `aniki`、不良少年 `yankee`、机器人 `android`、王子 `prince`、前辈 `senpai`、武士 `samurai`、眼镜智囊 `megane`、中二病 `chuuni`、老人 `elder`、反派 `villain`、管家 `butler` |

首次启动时写入 `data/voices/`,可以像自己导入的声音一样使用或删除;删除的预设不会自动恢复(可在声音库中找回),同名的自有声音也不会被覆盖。声音选择框和声音库会按女性、男性分组显示内置声音(选择框支持搜索)。30 个 Irodori 预设还在 `data/voices/<名称>.json` 中保留了设计时使用的 caption 和 seed,可用 `tools/voice-presets/make_irodori_presets.ps1` 重新生成。

> [!CAUTION]
> 参考音频请只使用已获得本人同意的声音。Irodori-TTS 的各模型卡禁止用于冒充真实人物或制作深度伪造。

### 从命令行合成(sttts-say)

`sttts-say.exe` 无需打开 GUI 即可把台词合成为 WAV。可作为智能体(Agent Skills)或视频制作流程中的组件,让角色「用某种方式说某句台词」。

```powershell
sttts-say speak --text "ねえ、聞いて!" --voice mio --style "興奮気味に" --out s01.wav
sttts-say render ep1.jsonl          # 整份脚本(JSONL);只重新合成改动过的行
sttts-say audition --text "はじめまして" --caption "明るい少女の声" --count 6
sttts-say voice save mio --from <选中的录音>.wav   # 以该录音作为参考音频固定角色
sttts-say model use v5-small        # 切换到高质量的 RF 模型(较慢;选择一次即会记录)
```

可选模型可用 `sttts-say model list` 查看:

| 模型 | 下载量 | 用途 |
|---|---|---|
| `v5-small-mf`(默认) | 4.8 GB | [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) 的 MeanFlow 版,4 步。速度足以用于对话。表演不用表情符号,而是用文本中的标签(`[cheerful, animated]`、`<whisper>…</whisper>`)书写。不能根据描述设计声音(请使用参考音频) |
| `v5-small-pdd4` | 4.7 GB | DeNA 用 [Parallel Decoding Distillation](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-4step) 蒸馏的 v5 Small,4 步。速度与 `v5-small-mf` 相同,且与其不同,能根据描述设计声音。步数不可更改 |
| `v5-small-pdd2` | 4.7 GB | PDD 模型的 [2 步版](https://huggingface.co/dena-ai/Irodori-TTS-v5-Small-PDD-2step):步数减半,读音准确度和自然度略低 |
| `v5-small` | 4.7 GB | v5 Small 的 RF 版(40 步 + CFG,12 亿参数)。表现力最强,也能根据描述设计声音。计算量约为 20 倍。每块最长 60 秒 |
| `v5-small-int8` | 1.4 GB | `v5-small` 的 int8 权重版,适合显存较少的环境 |
| `v4.1-small-mf` | 3.1 GB | 以前的默认模型。MeanFlow,4 步。表演用表情符号书写。下载量与显存比 v5 小 |
| `v4.1-small` | 3.1 GB | RF,40 步 + CFG。汉字读音与声音还原更准确,计算量约为 20 倍 |
| `v4.1-small-int8` | 0.9 GB | `v4.1-small` 的 int8 权重版。主要层显存约为四分之一,适合显存较少的环境 |
| `v4.1-anime` | 3.1 GB | 由 [phasefield-audio](https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime) 以动漫风格语音对 `v4.1-small` 微调的模型。描述与表情符号的效果可能与 `v4.1-small` 不同 |
| `v4.1-anime-int8` | 0.9 GB | `v4.1-anime` 的 int8 权重版 |
| `v4-large` | 13 GB | 33 亿参数。对描述和长参考音频的遵循最好。需要约 16GB 显存 |
| `v4-large-int8` | 3.8 GB | `v4-large` 的 int8 权重版,适合中端 GPU |

CLI 无需实时,因此适合较慢但更准确的模型。所选模型记录在 `data/backend.json` 的 `tts.model` 中(GUI 使用其详细设置中的选择)。v4 Large 的文本编码器源自 T5Gemma 2,须遵守 [Gemma 使用条款](https://ai.google.dev/gemma/terms)。

预构建版本见 [Releases](https://github.com/kjranyone/sttts-gui/releases)(另有仅含 CLI 的 zip)。也提供 macOS(Apple Silicon)与 Linux x64 版的 `sttts-say`,但属于实验版:仅在 CI 中构建和测试,尚未在真机上验证。macOS 使用 Metal;Linux 需要 Vulkan 驱动和 OpenSSL 3。macOS 因未签名而拦截时,请运行 `xattr -d com.apple.quarantine sttts-say`。从源码构建请运行 `.\dev.ps1 say`(Windows)或 `./dev.sh say`(macOS / Linux),也可以运行 `cargo build --release -p sttts-say`。同一时间只有一个进程使用 GPU(GUI 正在合成时会报错停止)。`speak` / `render` / `audition` 由保持模型加载的 `sttts-say` 常驻进程合成,因此第二次起可省去模型加载(默认模型合成一句短句约从 6 秒降到 1 秒)。常驻进程会自动启动,10 分钟无请求或执行 `sttts-say stop` 后退出;空闲时启动 GUI 会把 GPU 让给 GUI 并退出。设计见 [sttts-say](docs/sttts-say.md)(日语),Skill 见 [`skills/sttts-say/SKILL.md`](skills/sttts-say/SKILL.md)。

## 模型

| 角色 | 模型 | 运行环境 | 备注 |
|---|---|---|---|
| TTS | [Irodori-TTS v5 Small MeanFlow](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF) | GPU(burn / wgpu) | 默认。4 步。文本中的标签、说话方式的描述、多个参考音频、每块最长 60 秒。不进行 CPU 推理 |
| TTS | [Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small)(RF)及其 [int8 版](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-Quantized) | GPU(burn / wgpu) | 40 步 + CFG。也能根据描述设计声音。适合 `sttts-say` 等非实时用途 |
| TTS | [Irodori-TTS v4.1 Small MeanFlow](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-MF) | GPU(burn / wgpu) | 以前的默认模型。RTF ≈ 0.07〜0.13(Arc B580) |
| TTS | [Irodori-TTS v4.1 Small](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small)(RF)及其 [int8 版](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small-Quantized) | GPU(burn / wgpu) | 40 步 + CFG:更准确,计算量约为 20 倍。适合 `sttts-say` 等非实时用途 |
| TTS | [Irodori-TTS v4 Large](https://huggingface.co/Aratako/Irodori-TTS-v4-Large)(RF)及其 [int8 版](https://huggingface.co/Aratako/Irodori-TTS-v4-Large-Quantized) | GPU(burn / wgpu) | 33 亿参数,T5Gemma 2 文本编码器([Gemma 使用条款](https://ai.google.dev/gemma/terms)) |
| ASR | Nemotron 3.5 ASR streaming 0.6B | CPU(onnxruntime) | **输出标点**,精度接近 whisper large-v3。中间结果从上次的计算继续,开销小。不擅长只有元音的连续(如「あいうえお」) |
| ASR | [kotoba-whisper-v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0) | GPU(burn / wgpu) | 默认。不输出标点。10 秒的发话约需 4 秒 |
| ASR | Gemini 3.5 Transcribe Live | 云端 | 最快。需要 API 密钥(在 GUI 中输入,用 DPAPI 加密保存) |
| VAD | [Silero VAD](https://github.com/snakers4/silero-vad) | CPU(ONNX) | 嵌入在二进制文件中 |

## 项目结构

```
crates/
├── gui/        GPUI 客户端。在进程内启动引擎
├── say/        CLI(sttts-say):无需 GUI 合成台词
├── engine/     后端主体:设置、分块、TTS 工作线程、直播会话
├── protocol/   GUI ⇄ 引擎的消息类型
├── i18n/       显示语言(en / ja / zh)与文案的内联翻译
├── irodori/    Irodori-TTS 的纯 Rust 推理(设计与精度 → docs/irodori-rs.md)
├── whisper/    kotoba-whisper 的纯 Rust 推理
├── nemotron/   Nemotron 3.5 ASR(ONNX)
├── gemini/     Gemini Live API 客户端
├── audio/      麦克风、重采样、Silero VAD
└── hub/        HuggingFace Hub 缓存查找与自动下载
```

## 开发

```powershell
cargo test -p sttts-engine          # 无需真实模型和设备即可验证整个管线
cargo test --workspace --release    # 所有 crate(没有参考数据的一致性测试会跳过)
```

引擎通过 `Platform` trait 注入外部世界(设备、模型)。测试中插入假的麦克风、VAD、ASR、TTS,验证 mic-first、停止→重新开始的冷却、取消以及逐句朗读。与 PyTorch 数值一致性测试所用的参考数据,可以用 `tools/reference/` 中的脚本生成(运行应用不需要)。

界面文案在调用处并列写出三种语言(`tr!("English", "日本語", "中文")`),漏译会导致编译错误。

参与贡献前请阅读 [AGENTS.md](AGENTS.md)(日语),其中包括硬件验证策略和设计前提。

发布流程见 [docs/releasing.md](docs/releasing.md)(日语)。

## 故障排除

| 症状 | 处理 |
|---|---|
| 无法初始化 GPU | 确认 GPU 和驱动支持 Vulkan(Intel Arc 请更新到最新驱动)。不会自动回退到 CPU |
| 「语音合成设备已停止」 | GPU 设备丢失。请重新启动应用 |
| 句中短暂停顿就被切断 | 将 `asr.vad_min_silence_ms` 提高到 350〜400 |
| 收录合成语音导致循环 | 使用耳机 |
| 第一次发话前等待很久 | 首次运行需要下载模型并准备 GPU 内核。从第二次起,启动后会立即在后台开始加载 |
| 无法打开麦克风 | 解除其他应用的独占。可以在 ⚙ 详细设置中选择输入设备 |
| 无法打开 ASIO 设备 | 同一时间只能使用一个 ASIO 驱动,输入和输出不能选择不同的 ASIO 驱动(请使用同一个驱动,或其中一方使用 WASAPI)。另请确认 DAW 等其他应用没有占用。采样率和缓冲区遵循驱动控制面板中的设置 |
| 构建时找不到 `asiodrivers.h` | `%TEMP%\asio_sdk` 以内容丢失的状态残留。删除该文件夹后重新构建,会重新获取 SDK |
| 识别很慢 | 选择 Gemini,或在本地使用 `asr.engine: "nemotron"` |

日志显示在 GUI 下方的面板和 `data/gui.log`(每次启动时重建)中。设置键的列表见 [docs/configuration.md](docs/configuration.md)(日语)。

## Code signing policy(代码签名策略)

[GitHub Releases](https://github.com/kjranyone/sttts-gui/releases) 上的 Windows 版本由本仓库通过 GitHub Actions([发布工作流](.github/workflows/release.yml))构建,每次发布都经手动批准后再签名。

Free code signing provided by [SignPath.io](https://about.signpath.io/), certificate by [SignPath Foundation](https://signpath.org/).

> 状态:正在向 SignPath Foundation 申请。获批之前的发布未签名,请用 `SHA256SUMS.txt` 校验下载的文件。

团队角色:

- Authors(无需审阅即可修改源码):[@kjranyone](https://github.com/kjranyone)
- Reviewers(审阅其他贡献者的改动):[@kjranyone](https://github.com/kjranyone)
- Approvers(逐一批准签名请求):[@kjranyone](https://github.com/kjranyone)

隐私:见[隐私政策](PRIVACY.md)(英语)。要点是:除了从 Hugging Face 下载模型(可用 `HF_HUB_OFFLINE=1` 禁用),以及仅在选择云端识别时把发话发送到 Google Gemini 之外,程序不会发送任何数据。

## 致谢

- [Irodori-TTS](https://github.com/Aratako/Irodori-TTS)(MIT)以及 [v5-Small-MF](https://huggingface.co/Aratako/Irodori-TTS-v5-Small-MF)、[Semantic-DACVAE-Japanese-32dim](https://huggingface.co/Aratako/Semantic-DACVAE-Japanese-32dim)(MIT),水印使用 [SilentCipher](https://huggingface.co/sony/silentcipher)。各模型卡在许可证之外还有道德使用限制
- [kotoba-whisper-v2.0](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.0)(Apache-2.0)
- Nemotron 3.5 ASR streaming(代码 Apache-2.0 / 权重 OpenMDW-1.1)
- [silero-vad](https://github.com/snakers4/silero-vad)(MIT,`crates/audio/assets/LICENSE`)
- 预设声音(`crates/engine/assets/voices/`,与本仓库相同采用 MIT):8 个用 Google Gemini TTS 生成,30 个动漫风格角色用 [Irodori-TTS v4.1 Anime](https://huggingface.co/phasefield-audio/Irodori-TTS-v4.1-Anime)(MIT,由 phasefield-audio 微调)和 Irodori-TTS v4.1 Small 生成(`tools/voice-presets/`)
- [burn](https://burn.dev)(Apache-2.0 / MIT)、onnxruntime(MIT)、gpui-kit / Zed GPUI(Apache-2.0)

## 许可证

[MIT](LICENSE)。但 `crates/nemotron/` 源自参考实现,因此为 Apache-2.0(`crates/nemotron/LICENSE`)。

模型权重不包含在本仓库中,遵循各自的许可证和使用限制(见上方致谢)。
