# sttts-say(ヘッドレス合成 CLI)

GUI を開かずに、Irodori-TTS でセリフを WAV にする CLI。エージェント(Agent Skills)や動画制作のワークフローから
「このキャラクターに、このセリフを、こう喋らせる」部品として呼ぶためのもの。マイクは開かない。

- 本体: `crates/engine/src/say.rs`(テストは偽の TTS で完結。`cargo test -p sttts-engine say::`)
- バイナリ: `crates/say`(`sttts-say.exe`。配布は GitHub Releases、ソースからは `.\dev.ps1 say` / `./dev.sh say`(中身は `cargo build --release -p sttts-say`)。`live` feature なしの engine でビルドし、マイク・ASR のコードを含まない)
- Skill: `skills/sttts-say/SKILL.md`(`~/.claude/skills/` か、使うプロジェクトの `.claude/skills/` へコピーする)

## GPU のプロセス間ロック

GUI と CLI が同時に GPU を初期化しないよう、GPU を使う前に `%TEMP%\sttts-gpu.lock` を排他ロックし、プロセスの終了まで持つ
(`sttts_engine::tts::gpu_device`)。後から来た側は待たずにエラーで止まる。GUI は起動直後のウォームアップで取るので、
GUI を開いている間は `sttts-say` は合成できない。ロックはプロセスが終われば OS が外すので、強制終了しても残らない。

## キャラクターを固定する仕組み

Irodori の声質は「参照音声 > caption + seed」の順に強く効く。参照音声なしの声は caption と seed だけで決まり、
seed が同じでも文が変わると声質が揺れる。そこで CLI は次の 3 つを単位にする。

| 単位 | 実体 | 役割 |
|---|---|---|
| 声 | `data/voices/<名前>.{wav,flac}` と `<名前>.json`(`caption` / `seed` / `sampling` / `source`) | キャラクター。片方だけでもよい。wav は GUI の声バンクと共通。同梱のプリセットのうち Gemini TTS で作った 8 つは参照音声だけで、Irodori-TTS で作ったアニメキャラクターの声は設計に使った `caption` と `seed` も持つ |
| テイク | 出力 `X.wav` と `X.json`(行・解決済みの指定・実際の seed・区間) | 再現(`--like`)と声への昇格(`voice save`)の元 |
| 台本 | JSONL(1 行 = 1 テイク) | 増分レンダリング。指定が前回と同じ行は合成しない |

- **オーディション → 昇格**: `audition` で seed だけを変えた候補を作り、人が聴いて選んだテイクを `voice save` で声にする。
  テイクの音声がそのまま参照音声になり、声質の caption(行の話し方は除く)と seed が `<名前>.json` に残る。既存の声は上書きしない。
- **話し方は行ごと**: 声の caption に行の `style` を重ねる(`<声質>。話し方は<style>。`)。自動発話の表現計画と同じ書き方(`performance::compose_caption`)。
- **seed は 1 テイクで共通**: 長いセリフはチャンクに分けて合成するが、seed はテイク単位で 1 つ(チャンク間で声質が変わらない)。
  ファイル出力では初音を急がないので、先頭の短縮はせず `pipeline.chunk_max_chars` 程度まで文を束ねる。
  それより長い 1 文は、読点か文節の切れ目で、なるべく均等な長さに分ける(語の途中や「ます。」だけの短い切れ端を作らない)。
- **増分レンダリングの比較キー**は解決済みの指定(本文・caption・参照音声の中身のハッシュ・sampling・モデル・重みの精度・決めてある seed)。
  参照音声は中身で比べ、置き場のパスは見ない(ポータブル配置のフォルダを移しても撮り直さない)。
  seed を決めていない行は、前回たまたま出た seed のテイクが保たれる(気に入ったものが勝手に変わらない)。撮り直しは wav を消すか seed を変える。
  行を直すと seed も引き直しになるので、話し方だけ変えたいときは行に seed を書く(`--like` は seed を引き継ぐ)。
- **出力 JSON のパスは絶対パス**(相対パスの指定は呼び出し元の作業フォルダから解決する。Windows の `\\?\` は付けない)。
  各テイクの `synth_ms` はその呼び出しで合成にかかった時間(作り直さなかったテイクは 0。モデルの読み込みは含まないが、読み込んで最初のテイクは GPU のカーネルのコンパイルの分だけ長い)。
- **誤りは合成前に全部出す**: 台本は全行を解決(声の存在・sampling の予約キー/未知のキー・id の重複)してから合成を始める。
  何も変わっていなければ TTS をロードしない(GPU に触れない)。

## 設定

GUI と同じ `data/backend.json` を読む(`tts.model` / `tts.num_steps` / `tts.sampling` / `voice` / `pipeline.chunk_max_chars`)。

## 常駐プロセス

`speak` / `render` / `audition` は常駐プロセス(`sttts_engine::say_server`)に頼む。呼び出しごとにモデルの読み込みと GPU カーネルの
コンパイル(1 回 4〜6 秒。カーネルはディスクに残せない)をやり直さないため。

- 最初の呼び出しで `sttts-say serve` を切り離して起動し(呼び出し元の標準入出力は継がせない。継ぐとパイプで受ける側に出力の終わりが
  届かず、呼び出しが返らない)、以後は 127.0.0.1 の TCP に依頼を送る。接続先と合言葉は一時フォルダの `sttts-say-server.json`。
- 依頼は呼び出し側の作業フォルダ・アプリのルート・設定(backend.json を重ねたもの)・表示言語・コマンドを持ち、常駐プロセスは
  その作業フォルダで実行する。出力 JSON・相対パス・進捗の表示は直接実行したときと同じ。依頼は 1 つずつ処理する。
- 読み込んだモデルは依頼をまたいで使い回し、`tts.model` / `tts.num_steps` / `tts.precision` が変わったら前のモデルを捨ててから読み込む。
- 10 分依頼が無いか `sttts-say stop` で終わる。同時に動く常駐プロセスは 1 つ(サーバーロック)。実行ファイルが変わったら
  (版と更新時刻で判定)古い常駐プロセスを止めて起動し直す。起動できないときは呼び出したプロセスで合成する。
- GUI が GPU を使おうとしてロックが取れないとき、待機中の常駐プロセスには終わってもらう(合成中なら止めず、GUI は従来どおりのエラー)。
- 計測(Arc B580、v4.1-small-mf、短い 1 行): 直接実行は 1 回約 6 秒。常駐プロセスでは 1 回目が約 9 秒、2 回目以降が約 1.3 秒。

モデルは `sttts-say model list` / `model use NAME` で選ぶ(`tts.model` に記録。フラグで毎回指定はしない)。CLI はリアルタイムでなくてよいので、
既定(`v5-small-mf`、MeanFlow、4 ステップ)より遅くても表現豊かな RF(`v5-small`、40 ステップ + CFG)を選べる。重みは最初の合成で取得する。
v5 のモデル(既定の `v5-small-mf` と `v5-small` / `v5-small-int8` / `v5-small-pdd4` / `v5-small-pdd2`)では、行の `style` を話し方の caption として声とは別に渡し、
演技はテキストのタグ(`[cheerful, animated]`、`<whisper>…</whisper>`)で書く。声質の caption は、参照音声が無く RF か PDD のモデルのときだけ
声の caption になり、それ以外(参照音声のある声、`v5-small-mf`)では話し方の caption に含めて渡す
(詳細は `docs/irodori-annotations.md` の「v5 のモデル」)。caption から声を作る(`audition --caption`)には RF か PDD のモデルが要る。出力 JSON の `caption` は v4 系と同じ、声質に話し方を重ねた文のまま。
モデルは増分レンダリングの比較キーに入っているので、切り替えた後の `render` は全行を撮り直す。未知のモデル名は合成前にエラーになる。
GUI は自分の選択(詳細設定)をエンジンへ送るので、`tts.model` は事実上 CLI 用。
sampling は `tts.sampling` → 声 → 行の順に重なる。声を指定しない行は `backend.json` の `voice` を使う。
表示言語(標準エラーの文言)は GUI と同じく `data/config.json` の `language` → OS の表示言語。

使い方の詳細(コマンド・台本の書式・caption の書き方)は `skills/sttts-say/SKILL.md` を参照。
