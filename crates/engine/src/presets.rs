//! 同梱の声プリセット(参照音声)。起動時に `data/voices` へ書き出す。
//!
//! - 声の中身は `crates/engine/assets/voices/<name>.{flac,json}`(合成音声。実在の人物ではない)。
//!   `genki` 〜 `tsundere` の 8 つは Gemini TTS、アニメキャラクターの 30 声は Irodori-TTS
//!   (v4.1 Anime。低い声 4 つだけ v4.1 Small)で作った(いずれも `tools/voice-presets/`)。
//! - 書き出した名前は `data/voices/.presets.json` に記録し、利用者が消したプリセットは次の起動で復活させない。
//! - 同名の声(wav / flac / json のどれか)が既にあれば上書きしない(利用者の声が優先)。
//! - 新しいバージョンで増えたプリセットだけが、次の起動で追加される。

use std::path::Path;

use anyhow::{Context, Result};
use sttts_i18n::tr;

use crate::say::voices_dir;

macro_rules! preset {
    ($name:literal, $gender:ident, $en:literal, $ja:literal, $zh:literal) => {
        Preset {
            name: $name,
            gender: Gender::$gender,
            label: [$en, $ja, $zh],
            flac: include_bytes!(concat!("../assets/voices/", $name, ".flac")),
            json: include_str!(concat!("../assets/voices/", $name, ".json")),
        }
    };
}

/// 声の性別(選択欄の区分と表示に使う)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gender {
    Female,
    Male,
}

impl Gender {
    /// 表示名(英語 / 日本語 / 簡体字中国語)
    fn titles(self) -> [&'static str; 3] {
        match self {
            Self::Female => ["Female", "女性", "女性"],
            Self::Male => ["Male", "男性", "男性"],
        }
    }

    pub fn label(self) -> &'static str {
        tr!(self.titles()[0], self.titles()[1], self.titles()[2])
    }
}

pub struct Preset {
    pub name: &'static str,
    pub gender: Gender,
    /// 表示名(英語 / 日本語 / 簡体字中国語)。ファイル名より読みやすい呼び名
    label: [&'static str; 3],
    flac: &'static [u8],
    /// 声の設定 JSON(`data/voices/<name>.json`)
    json: &'static str,
}

impl Preset {
    pub fn label(&self) -> &'static str {
        tr!(self.label[0], self.label[1], self.label[2])
    }
}

/// 同梱プリセット。並びはそのまま選択欄・ライブラリでの並びになる
const PRESETS: &[Preset] = &[
    preset!("genki", Female, "Genki girl", "元気な少女", "元气少女"),
    preset!("kuudere", Female, "Kuudere", "クーデレ", "冷酷娇"),
    preset!("narrator", Female, "Narrator", "ナレーター", "旁白"),
    preset!("ojisan", Male, "Middle-aged man", "おじさん", "大叔"),
    preset!("oneesan", Female, "Older sister", "お姉さん", "大姐姐"),
    preset!("seinen", Male, "Young man", "青年", "青年"),
    preset!("shounen", Male, "Boy", "少年", "少年"),
    preset!("tsundere", Female, "Tsundere", "ツンデレ", "傲娇"),
    preset!("idol", Female, "Idol", "アイドル", "偶像"),
    preset!("imouto", Female, "Little sister", "妹", "妹妹"),
    preset!("neko", Female, "Catgirl", "獣耳っ子", "兽耳娘"),
    preset!("gyaru", Female, "Gyaru", "ギャル", "辣妹"),
    preset!("meganekko", Female, "Class president", "委員長", "委员长"),
    preset!("ojousama", Female, "Ojou-sama", "お嬢様", "大小姐"),
    preset!("yandere", Female, "Yandere", "ヤンデレ", "病娇"),
    preset!("sukeban", Female, "Delinquent girl", "不良少女", "不良少女"),
    preset!("maid", Female, "Maid", "メイド", "女仆"),
    preset!("miko", Female, "Shrine maiden", "巫女", "巫女"),
    preset!("warrior", Female, "Female warrior", "女戦士", "女战士"),
    preset!("sensei", Female, "Teacher", "女教師", "女教师"),
    preset!("witch", Female, "Witch", "魔女", "魔女"),
    preset!("koakuma", Female, "Teasing older girl", "小悪魔お姉さん", "小恶魔姐姐"),
    preset!("queen", Female, "Queen", "女王", "女王"),
    preset!("shota", Male, "Little boy", "男の子", "小男孩"),
    preset!("bochama", Male, "Young master", "坊ちゃま", "小少爷"),
    preset!("hero", Male, "Hot-blooded hero", "熱血ヒーロー", "热血英雄"),
    preset!("otaku", Male, "Geek", "オタク", "宅男"),
    preset!("aniki", Male, "Big brother (aniki)", "兄貴", "大哥"),
    preset!("yankee", Male, "Delinquent", "不良", "不良少年"),
    preset!("android", Male, "Android", "アンドロイド", "机器人"),
    preset!("prince", Male, "Prince", "王子", "王子"),
    preset!("senpai", Male, "Senpai", "先輩", "前辈"),
    preset!("samurai", Male, "Samurai", "侍", "武士"),
    preset!("megane", Male, "Intellectual", "眼鏡のインテリ", "眼镜智囊"),
    preset!("chuuni", Male, "Chuunibyou", "中二病", "中二病"),
    preset!("elder", Male, "Old man", "老人", "老人"),
    preset!("villain", Male, "Villain", "悪役", "反派"),
    preset!("butler", Male, "Butler", "執事", "管家"),
];

const MARKER: &str = ".presets.json";

/// 同梱プリセットの一覧
pub fn all() -> &'static [Preset] {
    PRESETS
}

/// 名前から同梱プリセットを探す
pub fn find(name: &str) -> Option<&'static Preset> {
    PRESETS.iter().find(|p| p.name == name)
}

/// 同梱プリセットの名前。
pub fn preset_names() -> impl Iterator<Item = &'static str> {
    PRESETS.iter().map(|p| p.name)
}

/// まだ書き出していないプリセットを `data/voices` へ書き出し、書き出した名前を返す。
pub fn install_presets(root: &Path) -> Result<Vec<String>> {
    write_presets(root, false)
}

/// 消したプリセットも含め、`data/voices` に無いプリセットを書き戻す(利用者の操作で呼ぶ)。
/// 同名の声があるものは上書きしない。
pub fn restore_presets(root: &Path) -> Result<Vec<String>> {
    write_presets(root, true)
}

/// `data/voices` に無いプリセットの名前(`restore_presets` で戻せるもの)。
pub fn missing_presets(root: &Path) -> Vec<&'static str> {
    let dir = voices_dir(root);
    preset_names().filter(|n| !name_taken(&dir, n)).collect()
}

/// `path` が同梱プリセットの参照音声そのものか(利用者が同じ名前で置いた声と区別する)
pub fn is_preset_audio(name: &str, path: &Path) -> bool {
    find(name).is_some_and(|p| std::fs::metadata(path).is_ok_and(|m| m.len() == p.flac.len() as u64))
}

fn name_taken(dir: &Path, name: &str) -> bool {
    ["wav", "flac", "json"].iter().any(|e| dir.join(format!("{name}.{e}")).exists())
}

fn write_presets(root: &Path, include_done: bool) -> Result<Vec<String>> {
    let dir = voices_dir(root);
    let marker = dir.join(MARKER);
    let mut done: Vec<String> = match std::fs::read_to_string(&marker) {
        Ok(text) => serde_json::from_str(&text).with_context(|| marker.display().to_string())?,
        Err(_) => Vec::new(),
    };
    let pending: Vec<_> = PRESETS.iter().filter(|p| include_done || !done.iter().any(|d| d == p.name)).collect();
    if pending.is_empty() {
        return Ok(Vec::new());
    }
    std::fs::create_dir_all(&dir).with_context(|| dir.display().to_string())?;
    let mut installed = Vec::new();
    for preset in pending {
        let name = preset.name;
        if !name_taken(&dir, name) {
            let audio = dir.join(format!("{name}.flac"));
            std::fs::write(&audio, preset.flac).with_context(|| audio.display().to_string())?;
            let conf = dir.join(format!("{name}.json"));
            std::fs::write(&conf, preset.json).with_context(|| conf.display().to_string())?;
            installed.push(name.to_string());
        }
        if !done.iter().any(|d| d == name) {
            done.push(name.to_string());
        }
    }
    std::fs::write(&marker, serde_json::to_string_pretty(&done)? + "\n").with_context(|| marker.display().to_string())?;
    Ok(installed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::say::{VoiceFile, list_voices};

    #[test]
    fn presets_are_valid_voices() {
        for preset in PRESETS {
            assert!(preset.flac.starts_with(b"fLaC"), "{}: not FLAC", preset.name);
            serde_json::from_str::<VoiceFile>(preset.json).unwrap_or_else(|e| panic!("{}: {e}", preset.name));
        }
    }

    #[test]
    fn presets_have_distinct_names_and_labels() {
        // 表示言語はプロセス全体で 1 つなので、言語を切り替えずに 3 言語分を並べて確かめる
        for i in 0..3 {
            let mut seen: Vec<&str> = [Gender::Female.titles()[i], Gender::Male.titles()[i]].into();
            for preset in PRESETS {
                let label = preset.label[i];
                assert!(!label.trim().is_empty(), "{}: empty label", preset.name);
                assert!(!seen.contains(&label), "duplicate label: {label}");
                seen.push(label);
            }
        }
        let mut names: Vec<&str> = preset_names().collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), PRESETS.len());
    }

    #[test]
    fn install_writes_all_presets_once() {
        let tmp = tempfile::tempdir().unwrap();
        let installed = install_presets(tmp.path()).unwrap();
        assert_eq!(installed, preset_names().map(String::from).collect::<Vec<_>>());
        let voices = list_voices(tmp.path()).unwrap();
        assert_eq!(voices.len(), PRESETS.len());
        assert!(voices.iter().all(|v| v.ref_wav.as_ref().is_some_and(|p| p.extension().unwrap() == "flac")));
        assert!(install_presets(tmp.path()).unwrap().is_empty());
    }

    #[test]
    fn deleted_preset_is_not_restored() {
        let tmp = tempfile::tempdir().unwrap();
        install_presets(tmp.path()).unwrap();
        let dir = voices_dir(tmp.path());
        std::fs::remove_file(dir.join("genki.flac")).unwrap();
        std::fs::remove_file(dir.join("genki.json")).unwrap();
        assert!(install_presets(tmp.path()).unwrap().is_empty());
        assert!(!dir.join("genki.flac").exists());
    }

    #[test]
    fn user_voice_with_same_name_is_kept() {
        let tmp = tempfile::tempdir().unwrap();
        let dir = voices_dir(tmp.path());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("genki.wav"), b"mine").unwrap();
        let installed = install_presets(tmp.path()).unwrap();
        assert!(!installed.iter().any(|n| n == "genki"));
        assert_eq!(std::fs::read(dir.join("genki.wav")).unwrap(), b"mine");
        assert!(!dir.join("genki.flac").exists());
    }

    #[test]
    fn restore_brings_back_deleted_presets_but_keeps_user_voices() {
        let tmp = tempfile::tempdir().unwrap();
        install_presets(tmp.path()).unwrap();
        let dir = voices_dir(tmp.path());
        for e in ["flac", "json"] {
            std::fs::remove_file(dir.join(format!("genki.{e}"))).unwrap();
            std::fs::remove_file(dir.join(format!("kuudere.{e}"))).unwrap();
        }
        std::fs::write(dir.join("kuudere.wav"), b"mine").unwrap();
        assert_eq!(missing_presets(tmp.path()), ["genki"]);
        assert_eq!(restore_presets(tmp.path()).unwrap(), ["genki"]);
        assert!(is_preset_audio("genki", &dir.join("genki.flac")));
        assert!(!is_preset_audio("kuudere", &dir.join("kuudere.wav")));
        assert!(missing_presets(tmp.path()).is_empty());
        // 記録は重複しない
        let marker: Vec<String> = serde_json::from_str(&std::fs::read_to_string(dir.join(MARKER)).unwrap()).unwrap();
        assert_eq!(marker.len(), PRESETS.len());
    }

    #[test]
    fn new_presets_are_added_on_upgrade() {
        // 古いバージョンが一部だけ書き出した状態
        let tmp = tempfile::tempdir().unwrap();
        let dir = voices_dir(tmp.path());
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(MARKER), r#"["genki"]"#).unwrap();
        let installed = install_presets(tmp.path()).unwrap();
        assert!(!installed.iter().any(|n| n == "genki"));
        assert_eq!(installed.len(), PRESETS.len() - 1);
    }
}
