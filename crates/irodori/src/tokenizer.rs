//! テキスト/キャプション用トークナイザ(`tokenizer/tokenizer.json`, Unigram + Metaspace)。
//! 原典 `irodori_tts/tokenizer.py` の `PretrainedTextTokenizer.batch_encode` 相当。

use std::path::Path;

use anyhow::{Result, anyhow, bail};

/// `[batch][max_length]` のトークン ID とマスク
pub type Encoded = (Vec<Vec<i64>>, Vec<Vec<bool>>);

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
    bos_id: Option<i64>,
    pad_id: i64,
}

impl Tokenizer {
    /// `tokenizer.json` のパス、またはそれを含むディレクトリ(チェックポイントの `tokenizer/`)
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = if path.is_dir() { path.join("tokenizer.json") } else { path.to_path_buf() };
        let inner = tokenizers::Tokenizer::from_file(&file)
            .map_err(|e| anyhow!("load tokenizer {}: {e}", file.display()))?;
        // 特殊トークンの名前は tokenizer_config.json にある(ModernBERT-ja は <s> / <pad>、Gemma は <bos> / <pad>)
        let config: serde_json::Value = file
            .parent()
            .map(|d| d.join("tokenizer_config.json"))
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default();
        let special = |key: &str, fallback: &str| -> Option<u32> {
            let v = &config[key];
            let name = v.as_str().or_else(|| v["content"].as_str()).unwrap_or(fallback);
            inner.token_to_id(name)
        };
        let bos_id = special("bos_token", "<s>").map(i64::from);
        // 原典は pad_token が無ければ eos を使う
        let pad_id = special("pad_token", "<pad>")
            .or_else(|| special("eos_token", "</s>"))
            .ok_or_else(|| anyhow!("tokenizer has neither a pad nor an eos token"))?;
        Ok(Self { inner, bos_id, pad_id: i64::from(pad_id) })
    }

    pub fn bos_id(&self) -> Option<i64> {
        self.bos_id
    }

    pub fn pad_id(&self) -> i64 {
        self.pad_id
    }

    /// `add_special_tokens=False` のトークン ID。
    pub fn encode(&self, text: &str) -> Result<Vec<i64>> {
        let enc = self.inner.encode(text, false).map_err(|e| anyhow!("tokenize: {e}"))?;
        Ok(enc.get_ids().iter().map(|&i| i64::from(i)).collect())
    }

    /// v5 のトークナイズ(原典 `encode_strict`): 先頭に BOS(`add_bos`)を付けるだけで、切り詰めもパディングもしない。
    /// トークンが無いか `limit` を超えるときはエラー(黙って切らない)。`name` はエラーに出す項目名。
    pub fn encode_strict(&self, text: &str, limit: usize, add_bos: bool, name: &str) -> Result<Vec<i64>> {
        if limit == 0 {
            bail!("{name} token limit must be positive");
        }
        let mut ids = Vec::new();
        if add_bos {
            ids.push(self.bos_id.ok_or_else(|| anyhow!("tokenizer has no bos token but add_bos=true"))?);
        }
        ids.extend(self.encode(text)?);
        if ids.is_empty() || ids.len() > limit {
            bail!("{name}: {} tokens outside [1,{limit}]; truncation is disabled", ids.len());
        }
        Ok(ids)
    }

    /// 文字列 → トークン ID(語彙に無ければ None)
    pub fn token_to_id(&self, token: &str) -> Option<i64> {
        self.inner.token_to_id(token).map(i64::from)
    }

    /// 先頭に BOS(`add_bos`)を付け、`max_length` まで右パディング(長すぎれば右を切る)。
    /// 戻り値は `[batch][max_length]` の ID とマスク。
    pub fn batch_encode(
        &self,
        texts: &[String],
        max_length: usize,
        add_bos: bool,
    ) -> Result<Encoded> {
        if texts.is_empty() {
            bail!("texts must contain at least one item");
        }
        if max_length == 0 {
            bail!("max_length must be > 0");
        }
        let bos = if add_bos {
            Some(self.bos_id.ok_or_else(|| anyhow!("tokenizer has no bos token but add_bos=true"))?)
        } else {
            None
        };
        if let (Some(b), 1) = (bos, max_length) {
            return Ok((vec![vec![b]; texts.len()], vec![vec![true]; texts.len()]));
        }
        let body_max = if bos.is_some() { max_length - 1 } else { max_length };
        let mut ids = Vec::with_capacity(texts.len());
        let mut masks = Vec::with_capacity(texts.len());
        for t in texts {
            let mut body = self.encode(t)?;
            body.truncate(body_max);
            let mut row = Vec::with_capacity(max_length);
            let mut mask = Vec::with_capacity(max_length);
            if let Some(b) = bos {
                row.push(b);
                mask.push(true);
            }
            mask.extend(std::iter::repeat_n(true, body.len()));
            row.extend(body);
            row.resize(max_length, self.pad_id);
            mask.resize(max_length, false);
            ids.push(row);
            masks.push(mask);
        }
        Ok((ids, masks))
    }
}
