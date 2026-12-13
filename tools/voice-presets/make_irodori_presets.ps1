# アニメキャラクターの声プリセット(crates/engine/assets/voices/<name>.{flac,json})を Irodori-TTS で作る。
#
#   .\tools\voice-presets\make_irodori_presets.ps1                       # 無いものだけ作る
#   .\tools\voice-presets\make_irodori_presets.ps1 -Only imouto -Force   # 作り直す
#
# 声の元(モデル・caption・seed・読ませる文)は irodori_presets.json に記録してある。候補は seed を変えて作り、
# 声の高さ・長さ・読みの正確さ(ASR)・他の声との違いで選んだ(耳では選んでいない)。
# GPU を使うので GUI は閉じておく。利用者の設定や声バンクに触らないよう、sttts-say には一時フォルダを
# アプリのルート(STTTS_ROOT)として渡す。sttts-say は .\dev.ps1 say でビルドしたものを使う。要 ffmpeg。
# プリセットを増やしたら crates/engine/src/presets.rs の PRESETS にも足す。
param([string[]]$Only, [switch]$Force)
$ErrorActionPreference = 'Stop'
$root = Resolve-Path (Join-Path $PSScriptRoot '../..')
$dir = Join-Path $root 'crates/engine/assets/voices'
$say = Join-Path $root 'target/release/sttts-say.exe'
if (-not (Test-Path $say)) { throw '先に .\dev.ps1 say で sttts-say をビルドしてください' }
$work = Join-Path ([IO.Path]::GetTempPath()) 'sttts-irodori-presets'
New-Item -ItemType Directory -Force -Path $work | Out-Null
# 呼び出し元の環境(アプリのルート)を汚さないよう、終わったら戻す
$savedRoot = [Environment]::GetEnvironmentVariable('STTTS_ROOT', 'Process')
$env:STTTS_ROOT = $work
try {
$utf8 = [Text.UTF8Encoding]::new($false)
$presets = Get-Content (Join-Path $PSScriptRoot 'irodori_presets.json') -Raw -Encoding utf8 | ConvertFrom-Json
$presets = @($presets)
if ($Only) { $presets = @($presets | Where-Object { $_.name -in $Only }) }
# モデルの切り替え(読み込み直し)を最少にするため、モデルごとにまとめる
$presets = @($presets | Group-Object model | ForEach-Object { $_.Group })

foreach ($p in $presets) {
  $flac = Join-Path $dir "$($p.name).flac"
  $conf = Join-Path $dir "$($p.name).json"
  if ((Test-Path $flac) -and (Test-Path $conf) -and -not $Force) { "skip (exists): $($p.name)"; continue }
  & $say model use $p.model | Out-Null
  # 指定は台本(JSONL)で渡す(引数に日本語や JSON を並べない)
  $line = [ordered]@{ id = $p.name; text = $p.text; caption = $p.caption; seed = [long]$p.seed }
  if ($p.voice) { $line.voice = $p.voice }
  if ($p.sampling) { $line.sampling = $p.sampling }
  $script = Join-Path $work "$($p.name).jsonl"
  [IO.File]::WriteAllText($script, (($line | ConvertTo-Json -Depth 5 -Compress) + "`n"), $utf8)
  $takes = Join-Path $work 'takes'
  & $say render $script --out-dir $takes 2> (Join-Path $work "$($p.name).log") | Out-Null
  $wav = Join-Path $takes "$($p.name).wav"
  if ($LASTEXITCODE -ne 0 -or -not (Test-Path $wav)) { throw "sttts-say failed: $($p.name) ($((Get-Content (Join-Path $work "$($p.name).log") -Raw)))" }
  & ffmpeg -loglevel error -y -i $wav -c:a flac -compression_level 12 -sample_fmt s16 $flac
  if ($LASTEXITCODE -ne 0) { throw "ffmpeg failed: $($p.name)" }
  # 声の設定(data/voices/<name>.json と同じ形)。声質の caption と seed があれば sttts-say で同じ声を作り直せる。
  # 口調(2 文面目以降)は参照音声に既に含まれるので、caption には声質(1 文目)だけを書く(行の style と矛盾しないように)
  $json = [ordered]@{ caption = $p.voice_caption; seed = [long]$p.seed; source = "irodori-tts-$($p.model)" }
  if ($p.sampling) { $json['sampling'] = $p.sampling }
  [IO.File]::WriteAllText($conf, ((($json | ConvertTo-Json -Depth 5) -replace "`r`n", "`n") + "`n"), $utf8)
  "$($p.name): $($p.model) seed $($p.seed)"
}
} finally {
  [Environment]::SetEnvironmentVariable('STTTS_ROOT', $savedRoot, 'Process')
  & $say stop | Out-Null
}
