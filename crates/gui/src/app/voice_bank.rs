//! 声バンク(data/voices): 参照音声の取り込み・選択・削除と、声のアイコン画像。
//!
//! ファイル操作は GUI に依存しない関数に分け、`StttsApp` 側は選択欄とエンジンへの反映だけを持つ。
//! 同梱の声は表示名と区分(女性 / 男性)を `sttts_engine::presets` から借りる。設定ファイルには持たせない
//! (参照音声が同梱のものと同じときだけ同梱の声として扱い、同じ名前で差し替えた声は利用者の声のまま)。

use std::path::PathBuf;

use gpui_kit::component::IndexPath;
use gpui_kit::component::searchable_list::{SearchableListDelegate, SearchableListItem};
use gpui_kit::*;
use sttts_engine::presets::{self, Gender};
use sttts_i18n::{tr, trf};

use super::StttsApp;

impl StttsApp {
    /// 声バンクの選択適用。参照音声が変わるとウォームアップもやり直される。
    pub(super) fn apply_voice(&mut self, name: String, cx: &mut Context<Self>) {
        self.selected_voice_name = (name != default_voice_label()).then_some(name.clone());
        self.send_voice_config(cx);
        match &self.selected_voice_name {
            Some(n) => {
                let n = self.voice_label(n);
                self.push_log(trf!(
                    "Voice: {n} (synthesizing from the reference audio)",
                    "声を切替: {n}(参照音声で合成します)",
                    "已切换声音:{n}(使用参考音频合成)"
                ));
            }
            None => self.push_log(
                tr!(
                    "Back to the default voice (synthesizing from the style prompt / automatic voice)",
                    "声を既定に戻しました(話し方の指示/自動音質で合成)",
                    "已恢复默认声音(按说话方式提示/自动音色合成)"
                ),
            ),
        }
        self.persist_settings(cx);
    }

    /// 声ライブラリへ取り込む(ドロップ/ファイル選択の共通入口)。
    /// 音声(wav/flac)は data/voices へコピーして選択し、画像は選択中の声のアイコンにする。
    /// 音声を先に処理するので、音声と画像を同時に渡せば新しい声に画像が付く。
    pub(super) fn import_voice_files(&mut self, paths: &[PathBuf], window: &mut Window, cx: &mut Context<Self>) {
        let dir = self.root.join("data").join("voices");
        if let Err(e) = std::fs::create_dir_all(&dir) {
            self.push_log(trf!(
                "[error:voice] Cannot create the voice folder: {e}",
                "[error:voice] 声フォルダを作れません: {e}",
                "[error:voice] 无法创建声音文件夹:{e}"
            ));
            return;
        }
        let (audio, rest): (Vec<_>, Vec<_>) = paths.iter().partition(|p| is_voice_audio(p));
        let mut imported = None;
        for src in audio {
            match copy_into_voice_bank(src, &dir) {
                Ok(name) => {
                    self.push_log(trf!("Voice added: {name}", "声を追加: {name}", "已添加声音:{name}"));
                    imported = Some(name);
                }
                Err(e) => self.push_log(format!("[error:voice] {}: {e}", src.display())),
            }
        }
        self.refresh_voices(imported.as_deref(), window, cx);
        if let Some(name) = imported {
            self.apply_voice(name, cx);
        }
        for src in rest {
            if !is_voice_image(src) {
                let file = src.display();
                self.push_log(trf!(
                    "[error:voice] Unsupported file: {file}",
                    "[error:voice] 非対応のファイル: {file}",
                    "[error:voice] 不支持的文件:{file}"
                ));
                continue;
            }
            let Some(name) = self.selected_voice_name.clone() else {
                self.push_log(
                    tr!(
                        "[error:voice] Select a voice before adding an image",
                        "[error:voice] 画像は声を選んでから追加してください",
                        "[error:voice] 请先选择声音再添加图片"
                    ),
                );
                continue;
            };
            match set_voice_image(src, &dir, &name) {
                Ok(()) => self.push_log(trf!("Voice icon set: {name}", "声のアイコンを設定: {name}", "已设置声音图标:{name}")),
                Err(e) => self.push_log(format!("[error:voice] {}: {e}", src.display())),
            }
        }
        cx.notify();
    }

    /// ファイル選択ダイアログから声を追加する。
    pub(super) fn pick_voice_files(&mut self, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions {
            files: true,
            directories: false,
            multiple: true,
            prompt: None,
        });
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(paths))) = rx.await {
                let _ = this.update(cx, |this, cx| {
                    // Window が要るので、取り込みは次の render で実行する
                    this.pending_voice_import = Some(paths);
                    cx.notify();
                });
            }
        })
        .detach();
    }

    /// 声をライブラリから削除する(参照音声・アイコン・sttts-say の設定 json)。選択中なら既定の声に戻す。
    /// 確認は呼び出し側(声のライブラリの行)で済ませておく。
    pub(super) fn delete_voice(&mut self, name: &str, window: &mut Window, cx: &mut Context<Self>) {
        let dir = self.voices_dir();
        if self.previewing_voice.as_deref() == Some(name) {
            self.stop_voice_preview(cx);
        }
        let mut failed = None;
        if let Some((_, path)) = self.voices.iter().find(|(n, _)| n == name) {
            failed = std::fs::remove_file(path).err();
        }
        if failed.is_none() {
            remove_voice_images(&dir, name);
            let _ = std::fs::remove_file(dir.join(format!("{name}.json")));
            self.push_log(trf!("Voice deleted: {name}", "声を削除: {name}", "已删除声音:{name}"));
        }
        if let Some(e) = failed {
            self.push_log(trf!(
                "[error:voice] Could not delete {name}: {e}",
                "[error:voice] {name} を削除できませんでした: {e}",
                "[error:voice] 无法删除 {name}:{e}"
            ));
        }
        let was_selected = self.selected_voice_name.as_deref() == Some(name);
        self.refresh_voices(None, window, cx);
        if was_selected {
            self.apply_voice(default_voice_label().to_string(), cx);
        }
        cx.notify();
    }

    /// 削除した同梱の声を書き戻す(同じ名前の声があるものは上書きしない)。
    pub(super) fn restore_preset_voices(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        match sttts_engine::presets::restore_presets(&self.root) {
            Ok(names) => {
                let names = names.iter().map(|n| presets::find(n).map_or_else(|| n.as_str(), |p| p.label())).collect::<Vec<_>>().join(", ");
                self.push_log(trf!(
                    "Restored the bundled voices: {names}",
                    "同梱の声を戻しました: {names}",
                    "已恢复内置声音:{names}"
                ));
            }
            Err(e) => self.push_log(trf!(
                "[error:voice] Could not restore the bundled voices: {e:#}",
                "[error:voice] 同梱の声を戻せませんでした: {e:#}",
                "[error:voice] 无法恢复内置声音:{e:#}"
            )),
        }
        self.refresh_voices(None, window, cx);
        cx.notify();
    }

    /// 参照音声を試聴する(合成音の再生とは別に鳴らす)。同じ声をもう一度押すと止める。
    pub(super) fn toggle_voice_preview(&mut self, name: &str, cx: &mut Context<Self>) {
        if self.previewing_voice.as_deref() == Some(name) {
            self.stop_voice_preview(cx);
            return;
        }
        let Some((_, path)) = self.voices.iter().find(|(n, _)| n == name) else { return };
        let Some(audio) = &self.audio else {
            self.push_log(tr!(
                "[error:audio] No output device to play on",
                "[error:audio] 再生できる出力デバイスがありません",
                "[error:audio] 没有可用于播放的输出设备"
            ));
            return;
        };
        let played = std::fs::read(path).map_err(anyhow::Error::from).and_then(|bytes| audio.preview(bytes));
        if let Err(e) = played {
            self.push_log(trf!(
                "[error:audio] Could not play {name}: {e:#}",
                "[error:audio] {name} を再生できませんでした: {e:#}",
                "[error:audio] 无法播放 {name}:{e:#}"
            ));
            return;
        }
        self.previewing_voice = Some(name.to_string());
        cx.notify();
        // 鳴り終わったら再生ボタンを戻す
        cx.spawn(async move |this, cx| loop {
            cx.background_executor().timer(std::time::Duration::from_millis(200)).await;
            let done = this.update(cx, |app, cx| {
                let playing = app.previewing_voice.is_some() && app.audio.as_ref().is_some_and(|a| a.is_previewing());
                if !playing {
                    app.previewing_voice = None;
                    cx.notify();
                }
                !playing
            });
            if done.unwrap_or(true) {
                break;
            }
        })
        .detach();
    }

    pub(super) fn stop_voice_preview(&mut self, cx: &mut Context<Self>) {
        if let Some(audio) = &self.audio {
            audio.stop_preview();
        }
        self.previewing_voice = None;
        cx.notify();
    }

    /// 画像を選んで、その声のアイコンにする。
    pub(super) fn pick_voice_icon(&mut self, name: String, cx: &mut Context<Self>) {
        let rx = cx.prompt_for_paths(PathPromptOptions { files: true, directories: false, multiple: false, prompt: None });
        cx.spawn(async move |this, cx| {
            let Ok(Ok(Some(paths))) = rx.await else { return };
            let Some(src) = paths.into_iter().next() else { return };
            let _ = this.update(cx, |this, cx| {
                if !is_voice_image(&src) {
                    let file = src.display();
                    this.push_log(trf!(
                        "[error:voice] Choose an image (png / jpg / webp): {file}",
                        "[error:voice] 画像(png / jpg / webp)を選んでください: {file}",
                        "[error:voice] 请选择图片(png / jpg / webp):{file}"
                    ));
                    return;
                }
                match set_voice_image(&src, &this.voices_dir(), &name) {
                    Ok(()) => this.push_log(trf!("Voice icon set: {name}", "声のアイコンを設定: {name}", "已设置声音图标:{name}")),
                    Err(e) => this.push_log(format!("[error:voice] {}: {e}", src.display())),
                }
                cx.notify();
            });
        })
        .detach();
    }

    pub(super) fn open_voice_folder(&mut self, cx: &mut Context<Self>) {
        let dir = self.voices_dir();
        let _ = std::fs::create_dir_all(&dir);
        cx.open_with_system(&dir);
    }

    pub(super) fn voices_dir(&self) -> PathBuf {
        self.root.join("data").join("voices")
    }

    /// data/voices を再スキャンして選択肢を更新する(`select` が None なら現在の選択を維持)。
    pub(super) fn refresh_voices(&mut self, select: Option<&str>, window: &mut Window, cx: &mut Context<Self>) {
        self.voices = scan_voice_bank(&self.root);
        self.voice_secs = voice_durations(&self.voices);
        let menu = VoiceMenu::new(&self.voices);
        let selected = select
            .map(str::to_string)
            .or_else(|| self.selected_voice_name.clone())
            .filter(|n| self.voices.iter().any(|(vn, _)| vn == n))
            .unwrap_or_else(|| default_voice_label().to_string());
        self.voice_select.update(cx, |s, cx| {
            s.set_items(menu, window, cx);
            s.set_selected_value(&selected, window, cx);
        });
    }

    /// 声のアイコン画像(あれば)。
    pub(super) fn voice_image(&self, name: &str) -> Option<PathBuf> {
        find_voice_image(&self.root.join("data").join("voices"), name)
    }

    /// 声の表示名(同梱の声は表示名、それ以外は名前。未登録の名前はそのまま)。
    pub(super) fn voice_label(&self, name: &str) -> String {
        self.voices.iter().find(|(n, _)| n == name).map_or_else(|| name.to_string(), |(n, path)| voice_label(n, path))
    }

    /// 声 `name` の言い方(「既定の声」/「ツンデレ の声」)。カードの下段に続けて使う
    pub(super) fn voice_phrase_of(&self, name: Option<&str>) -> String {
        let Some(name) = name else { return default_voice_label().to_string() };
        let n = self.voice_label(name);
        trf!("Voice: {n}", "{n} の声", "{n} 的声音")
    }
}

/// 声の選択欄で「声の見本を使わない」を表す項目
pub(crate) fn default_voice_label() -> &'static str {
    tr!("Default voice", "既定の声", "默认声音")
}

/// 声の表示名。同梱の声(参照音声が同梱のものと同じ)は表示名、それ以外は名前(ファイル名)。
pub(crate) fn voice_label(name: &str, path: &std::path::Path) -> String {
    presets::find(name).filter(|_| presets::is_preset_audio(name, path)).map_or_else(|| name.to_string(), |p| p.label().to_string())
}

/// 声の区分。同梱の声は女性・男性に分け、それ以外は利用者の声として並べる。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum VoiceGroup {
    Bundled(Gender),
    Own,
}

impl VoiceGroup {
    pub(crate) fn title(self) -> &'static str {
        match self {
            Self::Bundled(gender) => gender.label(),
            Self::Own => tr!("Your voices", "自分の声", "自己的声音"),
        }
    }
}

/// 声を選択欄・ライブラリの並びに分ける: 同梱の声(女性 → 男性、各々 `presets::all` の順)→ 自分の声(名前順)。
/// 空の区分は返さない。
pub(crate) fn group_voices(voices: &[(String, PathBuf)]) -> Vec<(VoiceGroup, Vec<(String, PathBuf)>)> {
    let mut own: Vec<(String, PathBuf)> = voices.to_vec();
    let mut groups = Vec::new();
    for gender in [Gender::Female, Gender::Male] {
        let mut bundled = Vec::new();
        for preset in presets::all().iter().filter(|p| p.gender == gender) {
            if let Some(i) = own.iter().position(|(n, _)| n == preset.name)
                && presets::is_preset_audio(&own[i].0, &own[i].1)
            {
                bundled.push(own.remove(i));
            }
        }
        if !bundled.is_empty() {
            groups.push((VoiceGroup::Bundled(gender), bundled));
        }
    }
    if !own.is_empty() {
        groups.push((VoiceGroup::Own, own));
    }
    groups
}

/// 声の選択欄の項目。値は声の名前(既定の声なら `default_voice_label`)で、表示は [`voice_label`]。
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoiceItem {
    name: String,
    label: String,
}

impl SearchableListItem for VoiceItem {
    type Value = String;

    fn title(&self) -> SharedString {
        self.label.clone().into()
    }

    fn value(&self) -> &String {
        &self.name
    }

    fn matches(&self, query: &str) -> bool {
        let q = query.trim().to_lowercase();
        q.is_empty() || self.label.to_lowercase().contains(&q) || self.name.to_lowercase().contains(&q)
    }
}

#[derive(Clone, Debug)]
struct VoiceSection {
    title: Option<&'static str>,
    items: Vec<VoiceItem>,
}

/// 声の選択欄の一覧: 既定の声(見出しなし)→ [`group_voices`] の各区画。検索語は表示名と名前のどちらにも当たる。
#[derive(Clone, Debug)]
pub(crate) struct VoiceMenu {
    sections: Vec<VoiceSection>,
    /// 検索で残った区画(`sections` の番号)と、その中で残った行(`items` の番号)
    matched: Vec<(usize, Vec<usize>)>,
}

impl VoiceMenu {
    pub(crate) fn new(voices: &[(String, PathBuf)]) -> Self {
        let default = default_voice_label().to_string();
        let mut sections = vec![VoiceSection {
            title: None,
            items: vec![VoiceItem { name: default.clone(), label: default }],
        }];
        for (group, voices) in group_voices(voices) {
            let items = voices.into_iter().map(|(name, path)| VoiceItem { label: voice_label(&name, &path), name }).collect();
            sections.push(VoiceSection { title: Some(group.title()), items });
        }
        let matched = sections.iter().enumerate().map(|(i, s)| (i, (0..s.items.len()).collect())).collect();
        Self { sections, matched }
    }

    /// 名前の位置(見つからなければ None)
    pub(crate) fn index_of(&self, name: &str) -> Option<IndexPath> {
        self.position(&name.to_string())
    }

    /// 見えている区画の数
    fn section_count(&self) -> usize {
        self.matched.len()
    }

    /// 区画 `section` に見えている行の数
    fn row_count(&self, section: usize) -> usize {
        self.rows(section).map_or(0, |(_, rows, _)| rows.len())
    }

    /// 検索語に当たる行だけを残す(当たる行の無い区画は隠れる)。空の検索語ですべて戻る
    fn filter(&mut self, query: &str) {
        self.matched = self
            .sections
            .iter()
            .enumerate()
            .filter_map(|(i, s)| {
                let rows: Vec<usize> = s.items.iter().enumerate().filter(|(_, item)| item.matches(query)).map(|(row, _)| row).collect();
                (!rows.is_empty()).then_some((i, rows))
            })
            .collect();
    }

    fn rows(&self, section: usize) -> Option<(Option<&'static str>, &[usize], &[VoiceItem])> {
        let (i, rows) = self.matched.get(section)?;
        let s = self.sections.get(*i)?;
        Some((s.title, rows, &s.items))
    }
}

impl SearchableListDelegate for VoiceMenu {
    type Item = VoiceItem;

    fn sections_count(&self, _: &App) -> usize {
        self.section_count()
    }

    fn items_count(&self, section: usize) -> usize {
        self.row_count(section)
    }

    #[allow(deprecated)]
    fn section(&self, section: usize) -> Option<AnyElement> {
        let title = self.rows(section)?.0?;
        Some(title.into_any_element())
    }

    fn item(&self, ix: IndexPath) -> Option<&Self::Item> {
        let (_, rows, items) = self.rows(ix.section)?;
        items.get(*rows.get(ix.row)?)
    }

    fn position<V>(&self, value: &V) -> Option<IndexPath>
    where
        Self::Item: SearchableListItem<Value = V>,
        V: PartialEq,
    {
        for (section, (i, rows)) in self.matched.iter().enumerate() {
            let items = &self.sections[*i].items;
            for (row, ix) in rows.iter().enumerate() {
                if items[*ix].value() == value {
                    return Some(IndexPath::new(row).section(section));
                }
            }
        }
        None
    }

    fn perform_search(&mut self, query: &str, _: &mut Window, _: &mut App) -> Task<()> {
        self.filter(query);
        Task::ready(())
    }
}

const VOICE_AUDIO_EXT: &[&str] = &["wav", "flac"];
const VOICE_IMAGE_EXT: &[&str] = &["png", "jpg", "jpeg", "webp"];

fn has_ext(p: &std::path::Path, exts: &[&str]) -> bool {
    p.extension()
        .and_then(|x| x.to_str())
        .is_some_and(|x| exts.iter().any(|e| x.eq_ignore_ascii_case(e)))
}

fn is_voice_audio(p: &std::path::Path) -> bool {
    has_ext(p, VOICE_AUDIO_EXT)
}

fn is_voice_image(p: &std::path::Path) -> bool {
    has_ext(p, VOICE_IMAGE_EXT)
}

/// data/voices の音声(wav/flac)を声バンクとして読み込む(ファイル名=話者名)。
pub(super) fn scan_voice_bank(root: &std::path::Path) -> Vec<(String, PathBuf)> {
    let dir = root.join("data").join("voices");
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for e in entries.flatten() {
            let p = e.path();
            if is_voice_audio(&p)
                && let Some(name) = p.file_stem().and_then(|s| s.to_str()).filter(|n| !n.is_empty())
            {
                out.push((name.to_string(), p.clone()));
            }
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// 参照音声の長さ(秒)。読めないものは載せない。ヘッダだけを読む
pub(super) fn voice_durations(voices: &[(String, PathBuf)]) -> std::collections::HashMap<String, f32> {
    voices
        .iter()
        .filter_map(|(name, path)| {
            let file = std::io::BufReader::new(std::fs::File::open(path).ok()?);
            let secs = rodio::Source::total_duration(&rodio::Decoder::new(file).ok()?)?.as_secs_f32();
            Some((name.clone(), secs))
        })
        .collect()
}

fn find_voice_image(dir: &std::path::Path, name: &str) -> Option<PathBuf> {
    VOICE_IMAGE_EXT
        .iter()
        .map(|e| dir.join(format!("{name}.{e}")))
        .find(|p| p.is_file())
}

fn remove_voice_images(dir: &std::path::Path, name: &str) {
    for e in VOICE_IMAGE_EXT {
        let _ = std::fs::remove_file(dir.join(format!("{name}.{e}")));
    }
}

/// 音声を声バンクへコピーし、声の名前(拡張子なし)を返す。同名があれば連番を付ける。
fn copy_into_voice_bank(src: &std::path::Path, dir: &std::path::Path) -> std::io::Result<String> {
    let stem = src
        .file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.trim().replace(['/', '\\', ':', '*', '?', '"', '<', '>', '|'], "_"))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "voice".to_string());
    let ext = src
        .extension()
        .and_then(|x| x.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "wav".to_string());
    let taken = |n: &str| VOICE_AUDIO_EXT.iter().any(|e| dir.join(format!("{n}.{e}")).exists());
    let mut name = stem.clone();
    let mut i = 2;
    while taken(&name) {
        name = format!("{stem} ({i})");
        i += 1;
    }
    std::fs::copy(src, dir.join(format!("{name}.{ext}")))?;
    Ok(name)
}

/// 画像を声のアイコンとして data/voices/<name>.<ext> へコピーする(既存のアイコンは置換)。
fn set_voice_image(src: &std::path::Path, dir: &std::path::Path, name: &str) -> std::io::Result<()> {
    let ext = src
        .extension()
        .and_then(|x| x.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_else(|| "png".to_string());
    remove_voice_images(dir, name);
    std::fs::copy(src, dir.join(format!("{name}.{ext}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    // super::* は gpui の #[test] を持ち込むので個別に使う
    use super::{copy_into_voice_bank, find_voice_image, scan_voice_bank, set_voice_image};
    use std::path::{Path, PathBuf};

    /// テストごとの空フォルダ(終了時に消す)
    struct TempDir(PathBuf);

    impl TempDir {
        fn new(name: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("sttts-gui-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn touch(path: &Path) {
        std::fs::write(path, b"x").unwrap();
    }

    #[test]
    fn import_names_voices_after_the_file_and_numbers_duplicates() {
        let tmp = TempDir::new("voice-import");
        let (src, bank) = (tmp.0.join("src"), tmp.0.join("data").join("voices"));
        std::fs::create_dir_all(&src).unwrap();
        std::fs::create_dir_all(&bank).unwrap();
        let a = src.join("Sakura.WAV");
        let b = src.join("Sakura.flac");
        touch(&a);
        touch(&b);

        assert_eq!(copy_into_voice_bank(&a, &bank).unwrap(), "Sakura");
        // 拡張子が違っても同じ名前の声は連番で区別する
        assert_eq!(copy_into_voice_bank(&b, &bank).unwrap(), "Sakura (2)");
        touch(&bank.join("notes.txt"));

        let names: Vec<String> = scan_voice_bank(&tmp.0).into_iter().map(|(n, _)| n).collect();
        assert_eq!(names, ["Sakura", "Sakura (2)"]);
    }

    #[test]
    fn voice_image_is_replaced_not_duplicated() {
        let tmp = TempDir::new("voice-image");
        let (png, jpg) = (tmp.0.join("a.png"), tmp.0.join("b.JPG"));
        touch(&png);
        touch(&jpg);
        let bank = tmp.0.join("bank");
        std::fs::create_dir_all(&bank).unwrap();

        assert_eq!(find_voice_image(&bank, "v"), None);
        set_voice_image(&png, &bank, "v").unwrap();
        assert_eq!(find_voice_image(&bank, "v"), Some(bank.join("v.png")));
        set_voice_image(&jpg, &bank, "v").unwrap();
        assert_eq!(find_voice_image(&bank, "v"), Some(bank.join("v.jpg")));
        assert!(!bank.join("v.png").exists());
    }

    mod grouping {
        use super::super::{VoiceGroup, VoiceMenu, default_voice_label, group_voices, scan_voice_bank};
        use super::{TempDir, touch};
        use gpui_kit::component::IndexPath;
        use gpui_kit::component::searchable_list::{SearchableListDelegate as _, SearchableListItem as _};
        use sttts_engine::presets::{self, Gender};
        use std::path::PathBuf;

        fn bundled(gender: Gender) -> Vec<String> {
            presets::all().iter().filter(|p| p.gender == gender).map(|p| p.name.to_string()).collect()
        }

        fn names(group: &(VoiceGroup, Vec<(String, PathBuf)>)) -> Vec<String> {
            group.1.iter().map(|(n, _)| n.clone()).collect()
        }

        fn bank_with_own_voice(tag: &str) -> TempDir {
            let tmp = TempDir::new(tag);
            presets::install_presets(&tmp.0).unwrap();
            touch(&tmp.0.join("data").join("voices").join("sakura.wav"));
            tmp
        }

        #[test]
        fn bundled_voices_are_grouped_by_gender_in_table_order() {
            let tmp = bank_with_own_voice("voice-groups");
            let groups = group_voices(&scan_voice_bank(&tmp.0));
            assert_eq!(
                groups.iter().map(|(g, _)| *g).collect::<Vec<_>>(),
                [VoiceGroup::Bundled(Gender::Female), VoiceGroup::Bundled(Gender::Male), VoiceGroup::Own]
            );
            assert_eq!(names(&groups[0]), bundled(Gender::Female));
            assert_eq!(names(&groups[1]), bundled(Gender::Male));
            assert_eq!(names(&groups[2]), ["sakura"]);
        }

        #[test]
        fn replaced_preset_audio_counts_as_your_own_voice() {
            let tmp = TempDir::new("voice-replaced");
            presets::install_presets(&tmp.0).unwrap();
            std::fs::write(tmp.0.join("data").join("voices").join("genki.flac"), b"fLaC replaced").unwrap();
            let groups = group_voices(&scan_voice_bank(&tmp.0));
            assert_eq!(names(&groups[0]), bundled(Gender::Female)[1..]);
            assert_eq!(names(&groups[2]), ["genki"]);
        }

        #[test]
        fn menu_starts_with_the_default_voice_and_searches_labels_and_names() {
            let tmp = bank_with_own_voice("voice-menu");
            let mut menu = VoiceMenu::new(&scan_voice_bank(&tmp.0));
            let default = default_voice_label().to_string();
            assert_eq!(menu.section_count(), 4);
            assert_eq!(menu.item(IndexPath::new(0)).unwrap().value(), &default);
            assert_eq!(menu.index_of(&default), Some(IndexPath::new(0)));
            // 同梱の女性は 2 番目の区画に、PRESETS と同じ並びで入る
            assert_eq!(menu.index_of(&bundled(Gender::Female)[1]), Some(IndexPath::new(1).section(1)));
            assert_eq!(menu.index_of("sakura"), Some(IndexPath::new(0).section(3)));
            assert_eq!(menu.index_of("nope"), None);

            let genki = presets::find("genki").unwrap();
            let label = genki.label().to_string();
            for query in [label.as_str(), "genki", " GENKI "] {
                menu.filter(query);
                assert_eq!((menu.section_count(), menu.row_count(0)), (1, 1));
                let found = menu.item(IndexPath::new(0)).unwrap();
                assert_eq!(found.value(), "genki");
                assert_eq!(&*found.title(), label);
            }
            menu.filter("zzz");
            assert_eq!(menu.section_count(), 0);
            assert_eq!(menu.index_of("genki"), None);
            menu.filter("");
            assert_eq!(menu.section_count(), 4);
        }
    }

    // 声の選択欄をヘッドレスのウィンドウで開く試験(gpui-kit の test-support)
    mod select_window {
        use super::TempDir;
        use super::super::{VoiceMenu, default_voice_label, scan_voice_bank};
        use gpui_kit::component::IndexPath;
        use gpui_kit::component::select::{Select, SelectEvent, SelectState};
        use gpui_kit::test::{TestAppContextExt, TestWindowExt};
        use gpui_kit::{
            AnyWindowHandle, AppContext as _, Bounds, Context, Entity, Point, TestAppContext, Window, WindowBounds, WindowOptions,
            base::Root, div, prelude::*, px, size,
        };
        use sttts_engine::presets::{self, Gender};
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::time::Duration;

        struct VoiceForm {
            select: Entity<SelectState<VoiceMenu>>,
        }

        impl Render for VoiceForm {
            fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
                div().size_full().child(Select::new(&self.select).id("voice").w(px(240.)))
            }
        }

        async fn wait_closed(cx: &mut TestAppContext, window: AnyWindowHandle) {
            cx.wait_for(window, Duration::from_secs(2), |window, _| window.find("voice").expanded() == Some(false))
                .await;
        }

        /// 選択欄が示している表示名
        fn shown(cx: &mut TestAppContext, window: AnyWindowHandle) -> Option<String> {
            cx.update_window(window, |_, window, _| window.find("voice").value().map(str::to_owned)).unwrap()
        }

        #[gpui_kit::test]
        async fn voice_select_lists_the_groups_and_confirms_voice_names(cx: &mut TestAppContext) {
            let tmp = TempDir::new("voice-select");
            presets::install_presets(&tmp.0).unwrap();
            let voices = scan_voice_bank(&tmp.0);
            let confirmed = Rc::new(RefCell::new(Vec::new()));
            cx.update(gpui_kit::init);
            let (window, form) = cx.update(|cx| {
                let bounds = Bounds { origin: Point::default(), size: size(px(480.), px(600.)) };
                let (window, form) = gpui_kit::open_window(
                    WindowOptions { window_bounds: Some(WindowBounds::Windowed(bounds)), ..Default::default() },
                    cx,
                    |window, cx| {
                        let select = cx.new(|cx| SelectState::new(VoiceMenu::new(&voices), Some(IndexPath::new(0)), window, cx).searchable(true));
                        cx.new(|_| VoiceForm { select })
                    },
                )
                .expect("open test window");
                (AnyWindowHandle::from(window.downcast::<Root>().expect("Base Root")), form)
            });
            let select = cx.update_window(window, |_, _, cx| form.update(cx, |form, _| form.select.clone())).unwrap();
            let _subscription = cx.update(|cx| {
                let confirmed = confirmed.clone();
                cx.subscribe(&select, move |_, event: &SelectEvent<VoiceMenu>, _| {
                    let SelectEvent::Confirm(value) = event;
                    if let Some(value) = value {
                        confirmed.borrow_mut().push(value.clone());
                    }
                })
            });
            let female = |n: usize| presets::all().iter().filter(|p| p.gender == Gender::Female).nth(n).unwrap();

            // 開く → 下へ 1 つ(同梱の女性の先頭)→ 決定。表示は表示名、届くのは名前
            cx.update_window(window, |_, window, cx| {
                window.render_frame(cx);
                assert_eq!(window.find("voice").value(), Some(default_voice_label()));
                assert_eq!(window.find("voice").expanded(), Some(false));
                window.within("voice").click("input", cx);
                assert_eq!(window.find("voice").expanded(), Some(true));
                window.press("down", cx);
                window.press("enter", cx);
            })
            .unwrap();
            wait_closed(cx, window).await;
            assert_eq!(*confirmed.borrow(), vec![female(0).name.to_string()]);
            assert_eq!(shown(cx, window), Some(female(0).label().to_string()));

            // 開く → 名前で検索(sttts-say の声の名前)→ 決定
            confirmed.borrow_mut().clear();
            cx.update_window(window, |_, window, cx| {
                window.within("voice").click("input", cx);
                window.input(female(3).name, cx);
            })
            .unwrap();
            cx.run_until_parked();
            cx.update_window(window, |_, window, cx| window.press("enter", cx)).unwrap();
            wait_closed(cx, window).await;
            assert_eq!(*confirmed.borrow(), vec![female(3).name.to_string()]);
            assert_eq!(shown(cx, window), Some(female(3).label().to_string()));
        }
    }
}
