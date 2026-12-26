use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;
use tokenizers::Tokenizer;

use crate::{TokenBatch, TokenIds, TruncationDisclosure};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizerConfig {
    pub max_tokens: usize,
}

impl Default for TokenizerConfig {
    fn default() -> Self {
        Self { max_tokens: 512 }
    }
}

#[derive(Clone, Debug, Error)]
pub enum TokenizationError {
    #[error("load tokenizer {path}: {message}")]
    Load { path: String, message: String },
    #[error("sanitize tokenizer: {0}")]
    Sanitize(String),
    #[error("encode item {index}: {message}")]
    Encode { index: usize, message: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizedItem {
    pub ids: TokenIds,
    pub disclosure: TruncationDisclosure,
    /// The exact text the vector will represent. Equal to the submitted text
    /// unless token-level truncation dropped content, in which case it is the
    /// decode of the kept tokens. Consumers compare its hash against their own
    /// stored-content hash as a divergence detector, so a truncated item must
    /// hash differently from the full submitted text.
    pub embedded_text: String,
    /// The SHA-256 hex digest of the raw submitted text bytes before tokenization
    /// or truncation.
    pub submitted_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenizedBatch {
    pub batch: TokenBatch,
    pub disclosures: Vec<TruncationDisclosure>,
    pub real_token_counts: Vec<u32>,
    pub embedded_texts: Vec<String>,
    pub submitted_sha256s: Vec<String>,
}

#[derive(Clone)]
pub struct SanitizedTokenizer {
    tokenizer: Tokenizer,
    max_tokens: usize,
    sanitized_sha256: String,
}

impl SanitizedTokenizer {
    pub fn from_file(
        path: impl AsRef<Path>,
        config: TokenizerConfig,
    ) -> Result<Self, TokenizationError> {
        let path = path.as_ref();
        Self::from_bytes(path, &Self::read(path)?, config)
    }

    /// Read a tokenizer file, for a caller that needs its digest as well.
    pub fn read(path: &Path) -> Result<Vec<u8>, TokenizationError> {
        std::fs::read(path).map_err(|error| TokenizationError::Load {
            path: path.display().to_string(),
            message: error.to_string(),
        })
    }

    /// Build a tokenizer from the contents of the file at `path`.
    pub fn from_bytes(
        path: &Path,
        bytes: &[u8],
        config: TokenizerConfig,
    ) -> Result<Self, TokenizationError> {
        let mut tokenizer =
            Tokenizer::from_bytes(bytes).map_err(|error| TokenizationError::Load {
                path: path.display().to_string(),
                message: error.to_string(),
            })?;
        tokenizer.with_padding(None);
        tokenizer
            .with_truncation(None)
            .map_err(|error| TokenizationError::Sanitize(error.to_string()))?;
        let sanitized_sha256 = tokenizer_sha256(&tokenizer)?;
        Ok(Self {
            tokenizer,
            max_tokens: config.max_tokens.max(1),
            sanitized_sha256,
        })
    }

    #[must_use]
    pub fn sanitized_sha256(&self) -> &str {
        &self.sanitized_sha256
    }

    #[must_use]
    pub fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    /// Decode generated token IDs with the same sanitized tokenizer that encoded
    /// the prompt. Owned decode returns IDs over the worker boundary so response
    /// text remains module-owned.
    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizationError> {
        self.tokenizer
            .decode(ids, true)
            .map_err(|error| TokenizationError::Encode {
                index: 0,
                message: format!("decode generated ids: {error}"),
            })
    }

    /// Read-only access for deriving the exact byte-level vocabulary identity
    /// used by constrained owned decode.
    #[must_use]
    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn tokenize(&self, text: &str) -> Result<TokenizedItem, TokenizationError> {
        self.tokenize_one(0, text, true)
    }

    pub fn tokenize_batch<'text, I>(&self, texts: I) -> Result<TokenizedBatch, TokenizationError>
    where
        I: IntoIterator<Item = &'text str>,
    {
        self.tokenize_batch_with_special_tokens(texts, true)
    }

    /// Encode embedding inputs using the tokenizer's batch API. On an encode
    /// failure, replay the per-text path to report the original item and error.
    pub fn tokenize_batch_parallel(
        &self,
        texts: &[&str],
    ) -> Result<TokenizedBatch, TokenizationError> {
        let Ok(encodings) = self.tokenizer.encode_batch(texts.to_vec(), true) else {
            return self.tokenize_batch(texts.iter().copied());
        };
        let items = texts
            .iter()
            .zip(encodings)
            .enumerate()
            .map(|(index, (text, encoding))| self.finish_item(index, text, encoding.get_ids()))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::batch_from_items(items))
    }

    pub fn tokenize_batch_without_special_tokens<'text, I>(
        &self,
        texts: I,
    ) -> Result<TokenizedBatch, TokenizationError>
    where
        I: IntoIterator<Item = &'text str>,
    {
        self.tokenize_batch_with_special_tokens(texts, false)
    }

    fn tokenize_batch_with_special_tokens<'text, I>(
        &self,
        texts: I,
        add_special_tokens: bool,
    ) -> Result<TokenizedBatch, TokenizationError>
    where
        I: IntoIterator<Item = &'text str>,
    {
        let items = texts
            .into_iter()
            .enumerate()
            .map(|(index, text)| self.tokenize_one(index, text, add_special_tokens))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self::batch_from_items(items))
    }

    fn batch_from_items(items: Vec<TokenizedItem>) -> TokenizedBatch {
        let mut batch = TokenBatch {
            items: Vec::with_capacity(items.len()),
        };
        let mut disclosures = Vec::with_capacity(items.len());
        let mut real_token_counts = Vec::with_capacity(items.len());
        let mut embedded_texts = Vec::with_capacity(items.len());
        let mut submitted_sha256s = Vec::with_capacity(items.len());
        for item in items {
            batch.items.push(item.ids);
            real_token_counts.push(item.disclosure.effective_tokens);
            disclosures.push(item.disclosure);
            embedded_texts.push(item.embedded_text);
            submitted_sha256s.push(item.submitted_sha256);
        }
        TokenizedBatch {
            batch,
            disclosures,
            real_token_counts,
            embedded_texts,
            submitted_sha256s,
        }
    }

    fn tokenize_one(
        &self,
        index: usize,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<TokenizedItem, TokenizationError> {
        let encoding = self
            .tokenizer
            .encode(text, add_special_tokens)
            .map_err(|error| TokenizationError::Encode {
                index,
                message: error.to_string(),
            })?;
        self.finish_item(index, text, encoding.get_ids())
    }

    fn finish_item(
        &self,
        index: usize,
        text: &str,
        ids: &[u32],
    ) -> Result<TokenizedItem, TokenizationError> {
        let submitted_tokens = ids.len();
        let ids = ids[..submitted_tokens.min(self.max_tokens)].to_vec();
        let effective_tokens = ids.len();
        let embedded_text = if effective_tokens < submitted_tokens {
            self.tokenizer
                .decode(&ids, true)
                .map_err(|error| TokenizationError::Encode {
                    index,
                    message: format!("decode truncated ids: {error}"),
                })?
        } else {
            text.to_string()
        };
        let submitted_sha256 = sha256_text(text);
        Ok(TokenizedItem {
            ids,
            embedded_text,
            submitted_sha256,
            disclosure: TruncationDisclosure {
                submitted_tokens: submitted_tokens.min(u32::MAX as usize) as u32,
                effective_tokens: effective_tokens.min(u32::MAX as usize) as u32,
                truncated: submitted_tokens > effective_tokens,
            },
        })
    }
}

fn sha256_text(text: &str) -> String {
    hex::encode(Sha256::digest(text.as_bytes()))
}

fn tokenizer_sha256(tokenizer: &Tokenizer) -> Result<String, TokenizationError> {
    let serialized = tokenizer
        .to_string(false)
        .map_err(|error| TokenizationError::Sanitize(error.to_string()))?;
    let mut hasher = Sha256::new();
    hasher.update(serialized.as_bytes());
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use ahash::AHashMap;

    use super::*;
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::pre_tokenizers::whitespace::Whitespace;
    use tokenizers::{PaddingParams, PaddingStrategy};

    #[test]
    fn tokenizer_strips_padding_and_reports_our_truncation() {
        let path = std::env::temp_dir().join(format!(
            "synapse-tokenizer-{}-{}.json",
            std::process::id(),
            unique_suffix()
        ));
        write_wordlevel_tokenizer(&path);

        let tokenizer = SanitizedTokenizer::from_file(&path, TokenizerConfig { max_tokens: 3 })
            .expect("load sanitized tokenizer");
        let tokenized = tokenizer
            .tokenize_batch(["a b", "a b c d e"])
            .expect("tokenize texts");
        let _ = std::fs::remove_file(&path);

        assert_eq!(tokenized.real_token_counts, vec![2, 3]);
        assert_eq!(
            tokenized.batch.items[0].len(),
            2,
            "saved padding must not leak into ids"
        );
        assert_eq!(
            tokenized.disclosures[1],
            TruncationDisclosure {
                submitted_tokens: 5,
                effective_tokens: 3,
                truncated: true,
            }
        );
        assert_eq!(
            tokenized.embedded_texts[0], "a b",
            "untruncated items must carry the submitted text verbatim"
        );
        assert_eq!(
            tokenized.embedded_texts[1], "a b c",
            "truncated items must carry the decode of the kept tokens, not the submitted text"
        );
        assert_eq!(
            tokenized.submitted_sha256s[0],
            sha256_text("a b"),
            "untruncated items must hash the submitted text"
        );
        assert_eq!(
            tokenized.submitted_sha256s[1],
            sha256_text("a b c d e"),
            "truncated items must hash the original submitted text before truncation"
        );
        assert_ne!(
            tokenized.submitted_sha256s[1],
            sha256_text(&tokenized.embedded_texts[1]),
            "truncated item submitted hash must differ from embedded text hash"
        );
    }

    #[test]
    fn unbounded_tokenization_preserves_overlength_input_without_disclosure() {
        let path = std::env::temp_dir().join(format!(
            "synapse-unbounded-tokenizer-{}.json",
            unique_suffix()
        ));
        write_wordlevel_tokenizer(&path);
        let tokenizer = SanitizedTokenizer::from_file(
            &path,
            TokenizerConfig {
                max_tokens: usize::MAX,
            },
        )
        .unwrap();
        let text = std::iter::repeat_n("a", 8193).collect::<Vec<_>>().join(" ");
        let item = tokenizer.tokenize(&text).unwrap();
        assert_eq!(item.ids.len(), 8193);
        assert_eq!(item.disclosure.submitted_tokens, 8193);
        assert_eq!(item.disclosure.effective_tokens, 8193);
        assert!(!item.disclosure.truncated);
        assert_eq!(item.embedded_text, text);
        std::fs::remove_file(path).unwrap();
    }

    fn write_wordlevel_tokenizer(path: &Path) {
        let mut vocab = AHashMap::new();
        for (index, token) in ["[UNK]", "a", "b", "c", "d", "e"].iter().enumerate() {
            vocab.insert((*token).to_string(), index as u32);
        }
        let model = WordLevel::builder()
            .vocab(vocab)
            .unk_token("[UNK]".to_string())
            .build()
            .expect("build wordlevel tokenizer");
        let mut tokenizer = Tokenizer::new(model);
        tokenizer.with_pre_tokenizer(Some(Whitespace));
        tokenizer.with_padding(Some(PaddingParams {
            strategy: PaddingStrategy::Fixed(128),
            ..Default::default()
        }));
        tokenizer.save(path, false).expect("save tokenizer fixture");
    }

    fn unique_suffix() -> u128 {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system time is after unix epoch")
            .as_nanos()
    }
}
