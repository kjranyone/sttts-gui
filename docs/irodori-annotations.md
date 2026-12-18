# Irodori への表現指示

Irodori-TTS v4.1 は読み上げる `text` 内の絵文字、`caption`、参照音声、`duration_scale` を別々に受け取る。絵文字の意味は[公式対応表](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small/blob/main/EMOJI_ANNOTATIONS.md)、条件の役割は[公式パラメータガイド](https://github.com/Aratako/Irodori-TTS/blob/main/docs/parameters.md)を参照する。絵文字の効果は確定的ではなく、声・前後の文・モデルの版で変わる。

既定のモデル(`v5-small-mf`)を含む v5 は、絵文字ではなくテキストのタグで表現を指示する。違いは末尾の [v5 のモデル](#v5-のモデル)にまとめた。以下の節は v4 / v4.1 のモデルを選んだときの説明。

## このアプリの受け渡し

1. Gemini Transcribe Live の確定文を原文として表示・保持する。表現用の絵文字は原文へ書き戻さない。
2. 元音声から無音と発話速度を測る。発話の途中で Gemini へ PCM を送り、VAD 終了時に確定を要求する。ローカル音響分析と任意の SER は転写と並行する。
3. 表現反映が有効で、観測値が話者内の最近の発話と大きく異なるときだけ、`⏩` / `🐢` と控えめな `duration_scale` を発話単位で選ぶ。最初の数発話では基準がないため速度を変えない。発話内の長い間が多い場合は caption に「間を取りながら」を加える。語の位置までは指定しない。
4. 感情分類器(現在は Rust 版では未対応)が明確な分類を返した場合、次の表の感情絵文字と短いスタイル文を選ぶ。曖昧・未知・期限超過は付与しない。参照音声は選択された声のままにする。
5. TTS のチャンク分割後、各チャンクの先頭へ発話単位の絵文字を付ける。`caption` には声の既定文と今回のスタイル文を結合する。`duration_scale` は今回のジョブだけに渡す。GUI の発話カードには転写文と適用した表現を分けて表示する。

| SER の分類 | 自動付与する絵文字 | caption に付ける短文 |
| --- | --- | --- |
| happy | 😊 | 楽しげに |
| sad | 😭 | 悲しげに |
| angry | 😠 | 不満げに |
| fearful | 😰 | 緊張した話し方で |
| surprised | 😲 | 驚いて |

`neutral`、`unknown`、`other`、`disgusted` は自動で演技を付けない。スコアは校正済みの感情確率として表示しない。録音の音量だけで感情を決めない。投機的 TTS を明示的に有効にした場合は、先頭チャンクの一致を優先し、自動表現付与はその発話で使わない。

## 利用者が入力できる絵文字

文字入力では絵文字をそのまま Irodori の `text` へ送る。入力欄の「演技」パレットは、依存ピン `89f9d8f` の `EMOJI_PALETTE_ITEMS` と同じ 45 種を同じ順で出す。v4 / v4.1 の[公式対応表](https://huggingface.co/Aratako/Irodori-TTS-v4.1-Small/blob/main/EMOJI_ANNOTATIONS.md)と同じ集合である。

長さ予測の `ALLOWED_ANNOTATION_EMOJIS` は 56 種で、この 45 種に ⏱️ 🍭 🎛️ 🎭 🐱 👏 💦 📄 📣 🤢 🥹 を加えたもの。追加の 11 種は公開の演技表に意味が載っていないのでパレットには含めない。入力欄へ直接打つと合成テキストへ渡る。

用途で分けた一覧は次のとおり。

| 用途 | 絵文字 |
| --- | --- |
| 話し方・感情 | 👂 😏 🥺 🫶 😭 😱 😪 ⏩ 🐢 😰 😆 💥 😠 😲 😖 😟 🫣 🙄 😊 😎 🙏 🥴 😌 🤔 💪 📖 |
| 間・息・非言語音 | 😮‍💨 ⏸️ 🤭 🥵 🌬️ 😮 👅 💋 😴 🥤 🤧 😒 🥱 👌 🎵 🤐 👃 |
| 音の効果 | 📢 📞 |

`⏸️` はテキスト内の置いた位置に間を促す指示で、ミリ秒単位の長さを保証しない。入力欄のパレットは、どの絵文字もカーソル位置へ入れる。録音内の無音を自動で特定の語に対応付けるには語単位アラインメントが必要で、Live 転写の発話単位時刻だけでは足りないため、現在は自動挿入しない。

`🤐` は公式表にあるが、[挙動が期待と異なる報告](https://github.com/Aratako/Irodori-TTS/issues/35)がある。自動分類からは挿入しない。笑い・咳・ため息なども、感情分類だけから発生したとみなさない。文中へ手動で入力した場合はそのまま送る。

## ローカル感情モデル(Rust 版では未対応)

emotion2vec+ による感情分類は Python(funasr)専用のモデルだったため、Python バックエンドの廃止とともに外した。
`pipeline.emotion_engine` は `none` のみ有効で、`emotion2vec` を指定すると「未対応」のエラーを一度だけ通知し、音響分析(速さと間)だけで動く。
Rust 製の分類器を足す場合の入り口は `crates/engine/src/performance.rs` の `plan_delivery` の `emotion` 引数。

## v5 のモデル

[Irodori-TTS v5 Small](https://huggingface.co/Aratako/Irodori-TTS-v5-Small) は入力が変わった。`tts.model` が `v5-small-mf`(既定)/ `v5-small` / `v5-small-int8` / `v5-small-pdd4` / `v5-small-pdd2` のとき、このアプリは次のように渡す。

| 指示 | v4 / v4.1 | v5 |
| --- | --- | --- |
| 文の中の演技 | 絵文字 | タグ。自由形式の `[cheerful, animated]`・`[pause]`・`[soft inhalation]` と、範囲タグ `<whisper>` `<emphasis>` `<soft>` `<fast>` `<slow>` `<stress>` `<forceful>`(`</whisper>` のように閉じる) |
| 発話全体の話し方 | caption の後ろに「話し方は…。」と重ねる | 話し方の caption(Style caption)として声とは別に渡す。「。」で終わる文はそのまま、短い言い回しは「話し方は…。」の形にする |
| 声 | 参照音声 + caption(声質) | 参照音声か caption(Voice caption)のどちらか一方。`v5-small-mf` は caption から声を作れない |
| アプリの caption(GUI の「話し方」欄、声のファイルの `caption`) | そのまま caption | 参照音声が無く、RF か PDD のモデルのときは Voice caption。それ以外(参照音声のある声、`v5-small-mf`)は、v4 系と同じ文(「<caption>。話し方は<style>。」)を Style caption にする |
| 参照音声 | 先頭の 1 本 | 全部を指定の順につなぐ(合わせて `max_ref_seconds` まで) |
| 1 回の長さ | 最長 30 秒 | 最長 60 秒 |

- タグは英語で書く。文頭に話し方のタグを 1 つ(`[calm, measured narration]` のように 2〜3 語をカンマで並べる)、息や間のタグは文頭・文末・「、」「。」の後に置く。書き方と例は公式の [タグの例](https://github.com/Aratako/Irodori-TTS/blob/main/docs/tag_examples.md)、使われる語の一覧は [tags.csv](https://github.com/Aratako/Irodori-TTS/blob/main/docs/tags.csv)。
- 範囲タグは 1 つの文の中で閉じる。チャンク分割(`pipeline.chunk_max_chars`)は文の切れ目で分けるので、複数の文をまたぐ範囲タグは後ろのチャンクに効かない。
- 表現反映(自動)の絵文字は、同じ意味のタグに置き換えて文頭に付ける。利用者がタグで書き始めた文には重ねない。

| 絵文字(v4) | タグ(v5) |
| --- | --- |
| 😊 | `[cheerful]` |
| 😭 | `[sorrowful]` |
| 😠 | `[annoyed]` |
| 😰 | `[nervous, tense]` |
| 😲 | `[surprised]` |
| ⏩ | `<fast>…</fast>` |
| 🐢 | `<slow>…</slow>` |

- 入力欄の「演技」パレットは、v5 のモデルではタグになる: 範囲タグ 7 つ(選択範囲を囲む。選択が無ければカーソルをタグの間に置く)と、自由形式のタグ 12 個(公式の Gradio アプリが最初に出す候補と同じ `pause` / `soft inhalation` / `breathy sigh` / `sharp gasp` / `soft breathy giggle` / `calm` / `cheerful` / `gentle` / `serious` / `playful` / `flustered` / `breathy`)。v5 では絵文字は演技の指示にならない。
- 続きの生成: `tts.sampling` の `original_text`(直前の音声で読まれた文)と `continuation_wav`(その音声のパス)を組で指定すると、テキストをその続きとして生成する(声と流れを引き継ぐ)。直前の音声と新しい音声を合わせて 60 秒まで。
- CFG は条件ごとに `cfg_scale_text` / `cfg_scale_speaker` / `cfg_scale_voice` / `cfg_scale_style` / `cfg_scale_tag`。`cfg_scale`(一括)・`cfg_scale_caption`・`cfg_guidance_mode: "joint"` は v4 系だけの項目で、v5 ではエラーになる。
