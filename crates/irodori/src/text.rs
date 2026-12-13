//! テキスト前処理。`normalize_text` は `irodori_tts/text_normalization.py` の移植。

use std::sync::LazyLock;

use regex::Regex;
use unicode_normalization::UnicodeNormalization;

/// `SIMPLE_REPLACE_MAP`(順序は原典の dict 順)
const SIMPLE_REPLACE: &[(&str, &str)] = &[
    ("\t", ""),
    ("[n]", ""),
    (r"\[n\]", ""),
    ("\u{3000}", ""),
    ("？", "?"),
    ("！", "!"),
    ("♥", "♡"),
    ("●", "○"),
    ("◯", "○"),
    ("〇", "○"),
];

/// `REGEX_REPLACE_MAP`(順序は原典の dict 順)
static REGEX_REPLACE: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    let table: [(&str, &str); 4] = [
        ("[;▼♀♂《》≪≫①②③④⑤⑥]", ""),
        (
            r"[\x{02d7}\x{2010}-\x{2015}\x{2043}\x{2212}\x{23af}\x{23e4}\x{2500}\x{2501}\x{2e3a}\x{2e3b}]",
            "",
        ),
        (r"[\x{ff5e}\x{301c}]", "ー"),
        ("…{3,}", "……"),
    ];
    table.iter().map(|(p, r)| (Regex::new(p).expect("static regex"), *r)).collect()
});

fn closing_bracket(c: char) -> Option<char> {
    match c {
        '「' => Some('」'),
        '『' => Some('』'),
        '（' => Some('）'),
        '【' => Some('】'),
        '(' => Some(')'),
        _ => None,
    }
}

/// 全体を囲む対応した括弧を外側から繰り返し外す。
fn strip_outer_brackets(text: &str) -> String {
    let mut chars: Vec<char> = text.chars().collect();
    loop {
        if chars.len() < 2 {
            break;
        }
        let start = chars[0];
        let end = chars[chars.len() - 1];
        if closing_bracket(start) == Some(end) {
            let mut depth: i64 = 0;
            let mut encloses_all = true;
            for (i, &c) in chars.iter().enumerate() {
                if c == start {
                    depth += 1;
                } else if c == end {
                    depth -= 1;
                }
                if depth == 0 && i < chars.len() - 1 {
                    encloses_all = false;
                    break;
                }
            }
            if encloses_all && depth == 0 {
                chars = chars[1..chars.len() - 1].to_vec();
                continue;
            }
        }
        break;
    }
    chars.into_iter().collect()
}

/// 発話テキストの正規化(原典 `normalize_text`)。呼び出し側が続けて `.trim()` する(runtime と同じ)。
pub fn normalize_text(s: &str) -> String {
    let mut text = s.to_string();
    for (old, new) in SIMPLE_REPLACE {
        text = text.replace(old, new);
    }
    for (re, rep) in REGEX_REPLACE.iter() {
        text = re.replace_all(&text, *rep).into_owned();
    }
    let text = strip_outer_brackets(&text);
    let text: String = text.nfkc().collect();
    text.replace("...", "…").replace("..", "…")
}

// ---------------------------------------------------------------- v5(タグつきテキスト)

/// v5 の `SIMPLE_REPLACE_MAP`(タブと全角空白は消さずに半角空白にする)
const SIMPLE_REPLACE_V5: &[(&str, &str)] = &[
    ("\t", " "),
    (r"\[n\]", ""),
    ("[n]", ""),
    ("\u{3000}", " "),
    ("？", "?"),
    ("！", "!"),
    ("♥", "♡"),
    ("●", "○"),
    ("◯", "○"),
    ("〇", "○"),
];

/// v5 の `REGEX_REPLACE_MAP`(ハイフン類は消さずに `-`、ダッシュ類は `—` にそろえる)
static REGEX_REPLACE_V5: LazyLock<Vec<(Regex, &'static str)>> = LazyLock::new(|| {
    let table: [(&str, &str); 6] = [
        ("[▼♀♂《》≪≫①②③④⑤⑥]", ""),
        (r"[\x{02d7}\x{2010}-\x{2012}\x{2043}\x{2212}]", "-"),
        (r"[\x{2015}\x{2e3a}\x{2e3b}]", "—"),
        (r"[\x{23af}\x{23e4}\x{2500}\x{2501}]", ""),
        (r"[\x{ff5e}\x{301c}]", "ー"),
        ("…{3,}", "……"),
    ];
    table.iter().map(|(p, r)| (Regex::new(p).expect("static regex"), *r)).collect()
});

/// 書かれたままの `[説明]` か `<タグ>`(原典 `ANNOTATION_TAG_PATTERN`)
static ANNOTATION_TAG: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"\[[^\[\]]*\]|<[^<>]*>").expect("static regex"));

/// タグ(`[...]` と `<...>`)を取り除き、読む文字だけを残す(原典 `strip_annotation_tags`)
pub fn strip_annotation_tags(text: &str) -> String {
    ANNOTATION_TAG.replace_all(text, "").into_owned()
}

/// タグを外したテキスト。タグが無いか、外すと読む文字が残らないときは None(原典 `tag_dropout_text`)。
/// タグの CFG で「タグなし」の枝に使う。
pub fn tag_dropout_text(text: &str) -> Option<String> {
    let stripped = strip_annotation_tags(text);
    (stripped != text && !stripped.trim().is_empty()).then_some(stripped)
}

/// v5 の発話テキストの正規化(原典 `normalize_text(text, preserve_tags=True)`)。
/// タグは正規化から守り、書かれたままトークナイザへ渡す(全体を囲む括弧を外す処理が、タグの前後の断片ごとに
/// 働かないよう、先にタグを目印に置き換えてから全体を正規化する)。
pub fn normalize_text_v5(s: &str) -> String {
    // 目印は私用領域の文字(本文に出てくるなら次の文字へずらす)
    let mut marker = '\u{e000}';
    while s.contains(marker) {
        marker = char::from_u32(marker as u32 + 1).unwrap_or('\u{e000}');
    }
    let mut tags: Vec<String> = Vec::new();
    let mut text = ANNOTATION_TAG
        .replace_all(s, |c: &regex::Captures| {
            tags.push(c[0].to_string());
            format!("{marker}{}{marker}", tags.len() - 1)
        })
        .into_owned();
    for (old, new) in SIMPLE_REPLACE_V5 {
        text = text.replace(old, new);
    }
    for (re, rep) in REGEX_REPLACE_V5.iter() {
        text = re.replace_all(&text, *rep).into_owned();
    }
    let text = strip_outer_brackets(&text);
    let text: String = text.nfkc().collect();
    let mut text = text.replace("...", "…").replace("..", "…");
    for (i, tag) in tags.iter().enumerate() {
        text = text.replace(&format!("{marker}{i}{marker}"), tag);
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v5_keeps_tags_verbatim() {
        // タグの中の全角・連続ピリオドは正規化しない。本文は正規化する
        assert_eq!(normalize_text_v5("[soft　breath..]ＡＢＣ！<whisper>はい...</whisper>"), "[soft　breath..]ABC!<whisper>はい…</whisper>");
        // 全体を囲む括弧は、タグが間にあっても全体として外す
        assert_eq!(normalize_text_v5("「[pause]こんにちは」"), "[pause]こんにちは");
        // タブと全角空白は半角空白に、ハイフン類は "-" に
        assert_eq!(normalize_text_v5("a\tb　c‐d"), "a b c-d");
    }

    #[test]
    fn v5_tag_dropout() {
        assert_eq!(tag_dropout_text("[calm]はい<slow>どうぞ</slow>").as_deref(), Some("はいどうぞ"));
        assert_eq!(tag_dropout_text("タグなし"), None);
        assert_eq!(tag_dropout_text("[laugh]"), None);
    }
}
