# AGENTS.md

sttts-gui で作業するエージェントへの指示。人間のコントリビューターにも参考になります。

## プロジェクト概要

音声対話 GUI。Rust(GPUI / gpui-kit)の 1 プロセスで、マイク → Silero VAD → ASR(Nemotron / kotoba-whisper / Gemini)→ Irodori-TTS を動かす。
Python は使わない。ターゲット環境は Windows + Intel Arc GPU(Vulkan / wgpu)。macOS / Linux は `sttts-say`(CLI)だけを実験的に配布している(CI でのビルドとテストのみで実機未検証。データの置き場は `crates/engine/src/root.rs`)。詳細は `README.ja.md`(英語版 `README.md`・中国語版 `README.zh-CN.md`)と `docs/irodori-rs.md` を参照。

- `crates/gui` — GPUI クライアント(`backend.rs` がエンジンをプロセス内で起動する)
- `crates/say` — CLI `sttts-say`(GUI なしの合成。本体は `crates/engine/src/say.rs`、設計は `docs/sttts-say.md`、Skill は `skills/sttts-say/`)
  - 合成はモデルを読み込んだまま待つ常駐プロセス(`crates/engine/src/say_server.rs`)が行う。呼び出し元より長く生きるのは意図どおりで、10 分使われないか `sttts-say stop` で必ず終わる。検証で起動したら最後に `sttts-say stop` で止める
- `crates/engine` — バックエンド本体(設定・チャンク分割・TTS ワーカー・セッション・投機的 TTS)。外界は `Platform` トレイトで注入(テストは偽物)
- `crates/irodori` — Irodori-TTS の純 Rust 推論(burn)
- `crates/whisper` / `crates/nemotron` / `crates/gemini` — ASR エンジン
- `crates/audio` — マイク(cpal)・リサンプル・Silero VAD・WAV ソース
- `crates/protocol` — GUI⇄エンジンのメッセージ型
- `crates/i18n` — 表示言語(en / ja / zh)と `tr!` / `trf!` マクロ

## 開発コマンド

- 起動: `.\dev.ps1`(毎回差分 `cargo build` → GUI 起動。`-Mode mock|real`、`-DebugBuild`)。`.\dev.ps1 say` は CLI(`sttts-say`)を単独でビルドするだけ。`dev.sh` は macOS / Linux 向けの同じコマンド(GUI は Windows のみなので `say` だけ)。2 つは同じ振る舞いに保つ
- テスト: `cargo test -p sttts-engine`(実モデル・実デバイス不要。偽物で全体を検証する設計)
- 各クレートのパリティテスト(`crates/irodori` `crates/whisper` `crates/nemotron` `crates/audio`)は、PyTorch 等の参照データ(`tools/reference/` のスクリプトで作る。Irodori v5 は別環境の `tools/reference/v5/`)が無い環境では `eprintln!` して戻る
- Rust: `cargo check` / `cargo build --release`(MSRV 1.95。`rust-version` 宣言済み)

## リリース

手順は [docs/releasing.md](docs/releasing.md)。要点:

- SemVer、タグは `vX.Y.Z`。変更は `CHANGELOG.md`(Keep a Changelog)の `[Unreleased]` に書きためる(利用者から見える変更をしたら、その場で追記する)。
- タグの push で `.github/workflows/release.yml` がビルドして GitHub Releases に置く。version を上げたら `Cargo.lock` も更新する(`--locked` でビルドするため)。
- `sttts-say` は `-p sttts-say` 単独でビルドする(GUI と同じ cargo 呼び出しだと features が統合され、マイク・ASR が入る)。
- `sttts-say` の引数・出力 JSON・台本の書式は外向けの仕様。非互換にするときはバージョンを上げ、CHANGELOG に BREAKING と書く。

## ハードウェア検証ポリシー(最重要)

**2026-10-08 の事故**: ヘッドレス E2E プローブスクリプトが実マイク + whisper(CPU) + Irodori(XPU 初期化)を同時に起動し、Windows が BugCheck 0xD1 でクラッシュした(イベントログ 22:30、`C:\WINDOWS\Minidump\100826-9171-01.dmp` 参照)。プローブのキャンセル時に子プロセスが残りマイクを掴んだままになったことが競合の疑い。

このため:

1. **実マイク・実GPU に触れる検証スクリプトを新規に書かない。**
   開発段階の検証は `crates/engine` のテスト(偽の `Platform` / 偽の `AudioSource` / 偽の `Vad` / `MockAsr` / `MockTts` を注入)で完結させる。
2. **GUI の実動作確認は Computer Use で行う。** exe を起動し、アクセシビリティ要素の操作とスクリーンショットで観察する。レベルメーターやログの確認にはスクリプトより画面観察が効く。実デバイスに触る検証はユーザーの指示時のみ、他にマイクを使用中のプロセスがないことを確認してから実施する。
3. **やむを得ずプロセスを起動する場合**: 子プロセスは必ず終了させ、一時スクリプトは検証後すぐ削除する。無人ループは回さない。
4. **長時間の自動観測(数十秒以上マイクを開き続ける等)はユーザーの同意を得てから。** 放置中に音声ハウリング(スピーカー音をマイクが拾い auto_speak でループする)が発生しても検知できない。

## 設計の前提(Irodori)

- **Irodori-TTS のフル機能を、このアプリが塞がない。** Irodori 本来できる設定(`SamplingRequest` の全項目等)が、GUI やエンジンの都合でできなくなっている状態を作らない。GUI が未対応の項目も `data/backend.json` の `tts.sampling`(項目名は Irodori と同じ)で必ず指定できること。Irodori 側の項目が増えたら、ラッパで握りつぶさず通す(未知の項目は黙って捨てず、エラーで知らせる)。
- **発話ごとにアプリが決める項目**(`text` / `caption` / `voice_caption` / `style_caption` / `ref_*` / `no_ref` / `seed` / `continuation_latent`)だけは `tts.sampling` で上書きさせない(`RESERVED_SAMPLING_KEYS`)。黙って捨てずエラーにする。
- **既定のモデルは Irodori-TTS v5 Small の MeanFlow 版(`v5-small-mf`)。** v4 系(v4.1 Small / Anime、v4 Large)も選べるので、両方を動く状態に保つ。v5 と v4 系は入力が違う(詳細は `docs/irodori-annotations.md` の「v5 のモデル」、実装は `docs/irodori-rs.md` の「v5」):
  - 文の中の演技は、v5 がテキストのタグ(`[cheerful, animated]`、`<whisper>…</whisper>`。英語)、v4 系が絵文字。アプリが自動で付ける表現(`performance.rs`)と GUI の演技パレットは、選ばれているモデルに合わせて出し分ける(`tts::model_is_v5`)。片方だけに効く書き方を、モデルを見ずに付けない。
  - 声と話し方は、v5 が別々の入力(Voice caption / Style caption)、v4 系が 1 つの caption。エンジン内では声質(`caption`)と話し方(`style`)を分けて運び、`IrodoriTts::synthesize` でモデルに合わせて組み立てる。v5 は参照音声と声の caption を同時に使えず、MeanFlow 版は声の caption を使えないので、使えない caption は捨てずに話し方へ回す(`tts::v5_captions`)。
  - 既定のモデルは caption から声を作れない(RF の `v5-small` が要る)。声は参照音声で決める前提で作る。
- **Irodori の推論は GPU で行い、CPU 推論は実装しない。** 速度のために GPU を使うのが前提で、CPU への既定切替・フォールバックは作らない(codec も同じデバイス)。デバイスの問題は GPU 側で直す。burn の CPU バックエンド(flex)はパリティテスト用の参照実装であり、本番経路ではない。
- **TTS モデルは環境固有で一度決めたら滅多に変えない。** 主画面に出さず、GUI では「詳細設定」(既定は閉)の奥に置く。同様に、環境で一度決まる設定(デバイス・精度・codec)も主画面に増やさない。

## コーディング規約

- **リソースのライフサイクルを最後まで見る。** 「応答を返した」≠「リソースを解放した」。デバイス・セッション・スレッドは、状態遷移の完了(マイクのクローズ、join)を保証してから次の状態へ進めること。具体的には:
  - 停止系 API(`LiveSession::stop` 等)は、戻り時点でデバイス解放を保証する(join タイムアウト時も強制クローズ)。
  - 遷移中(開始中/停止中)の再入・連打を GUI とエンジンの両面で拒否する。デバイスの短時間反復 open/close は BugCheck 0xD1 の実績あり(2026-10 に2度)。
  - 停止→再開にはクールダウン(`SESSION_RESTART_COOLDOWN_S`)を挟む。
  - ライフサイクルを変える変更は `mic_first_*` / `session_restart_cooldown_*` / `live_session_*` 等の該当テストを必ず通す。
- **余計なフラグを立てない。** 必要な処理(モデル取得・ディレクトリ作成など)は既定で自動実行し、ユーザーに手動の前準備やオプション指定を要求しない。設定は一度決まれば記録して再指定を不要にする。フラグを足したくなったら、まず「何も指定しなくても正しく動く」設計にできないかを考える。
- **後方互換シムを書かない。** 依存の破壊的変更はフロア引き上げで対処する。
- エンジンのスレッド構成(マイク → VAD スレッド → ASR ワーカー)は `crates/engine/src/session.rs` の docs を参照。**ASR ロードはマイクオープンと並行**(mic-first)であり、レベルメーターはいかなるブロッキング中も止まらないこと。この挙動のテスト(`mic_first_*`)があるので変更時は通すこと。
- GUI⇄エンジン間のメッセージは `crates/protocol/src/lib.rs` が唯一の定義。
- **利用者に見える文言は 3 言語で書く。** GUI の表示・ログ、エンジンが GUI へ送る状態・ログ・エラーは `sttts_i18n::tr!("English", "日本語", "中文")` / `trf!`(書式付き。変数は `{name}` で埋め込む)を使う。Irodori へ渡す caption や話し方の語(`performance.rs`)は日本語のまま、v5 のタグは英語のまま(モデルの入力であって UI ではない)。GUI が自前で出すエラー行は `[error:…]` / `[warn]` を先頭に付ける(言語に依らず赤字・未読バッジになる)。
- README を変えたら `README.md`(英語)・`README.ja.md`・`README.zh-CN.md` の 3 つをそろえる。
- 自動発話(auto_speak)はスピーカー音の再取り込みでループしうる。挙動を変える際はヘッドセット運用を壊さないこと。
