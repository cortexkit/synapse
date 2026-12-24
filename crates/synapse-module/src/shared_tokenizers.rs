//! One tokenizer for all lanes that use the same one.
//!
//! A loaded tokenizer is millions of small allocations, hundreds of megabytes
//! for the larger vocabularies, and the lanes of one model all name the same
//! file. It never changes after loading, so they can share it.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex, PoisonError, Weak};

use sha2::{Digest, Sha256};
use synapse_core::{SanitizedTokenizer, TokenizationError, TokenizerConfig};

/// The digest of the tokenizer file, and the settings it was loaded with.
type Key = ([u8; 32], usize);

/// Only the lanes own a tokenizer: it is gone with the last of them.
static LOADED: LazyLock<Mutex<HashMap<Key, Weak<SanitizedTokenizer>>>> =
    LazyLock::new(Mutex::default);

/// The tokenizer from the file at `path`, shared with every user that loaded a
/// file with the same contents and the same settings.
pub(crate) fn shared_tokenizer(
    path: &Path,
    config: TokenizerConfig,
) -> Result<Arc<SanitizedTokenizer>, TokenizationError> {
    // The digest comes from the bytes that are parsed, so a file that is being
    // replaced cannot be filed under the digest of the other version.
    let bytes = SanitizedTokenizer::read(path)?;
    let TokenizerConfig { max_tokens } = config;
    let key = (Sha256::digest(&bytes).into(), max_tokens);
    if let Some(tokenizer) = loaded().get(&key).and_then(Weak::upgrade) {
        return Ok(tokenizer);
    }
    // Parsing takes up to a second, so other models may load meanwhile. If two
    // lanes parse the same file at once, the second takes the first one's.
    let parsed = SanitizedTokenizer::from_bytes(path, &bytes, config)?;
    let mut loaded = loaded();
    if let Some(tokenizer) = loaded.get(&key).and_then(Weak::upgrade) {
        return Ok(tokenizer);
    }
    let tokenizer = Arc::new(parsed);
    loaded.retain(|_, tokenizer| tokenizer.strong_count() > 0);
    loaded.insert(key, Arc::downgrade(&tokenizer));
    Ok(tokenizer)
}

fn loaded() -> std::sync::MutexGuard<'static, HashMap<Key, Weak<SanitizedTokenizer>>> {
    // No code that holds the lock leaves the map half changed.
    LOADED.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(all(test, feature = "test-support"))]
mod tests {
    use crate::*;

    const FIRST: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"shared-tokenizer-test":1},"unk_token":"[UNK]"}}"#;

    fn load_lane(folder: &Path, tokenizer: &str, max_tokens: usize) -> Arc<EmbeddingModel> {
        let config = ModuleConfig::default();
        let preload = serde_json::from_value(json!({
            "model_id": format!("lane-{tokenizer}-{max_tokens}"),
            "engine": test_deterministic::NAME,
            "task": "embed",
            "profile": test_deterministic::PROFILE,
            "model_path": folder.join("model.safetensors"),
            "tokenizer_path": folder.join(tokenizer),
            "max_tokens": max_tokens,
        }))
        .unwrap();
        let spec = build_preload_catalog_model(0, preload, &config.inline, &config.jobs).unwrap();
        let model = load_catalog_model_blocking(
            CatalogAwareModelSpec {
                stored: spec,
                catalog_lane: None,
                worker_load_context: WorkerLoadContext::new(0),
            },
            Arc::new(ModelCache::new(folder.join("cache"))),
            16,
            None,
        )
        .unwrap();
        Arc::new(model)
    }

    #[test]
    fn lanes_share_a_tokenizer_until_the_last_one_is_unloaded() {
        let folder = tempfile::tempdir().unwrap();
        let folder = folder.path();
        fs::write(folder.join("model.safetensors"), "weights").unwrap();
        fs::write(folder.join("first.json"), FIRST).unwrap();
        fs::write(folder.join("copy.json"), FIRST).unwrap();
        fs::write(
            folder.join("other.json"),
            FIRST.replace("shared-tokenizer-test", "other-tokenizer-test"),
        )
        .unwrap();

        let first = load_lane(folder, "first.json", 16);
        let copy = load_lane(folder, "copy.json", 16);
        assert!(Arc::ptr_eq(&first.tokenizer, &copy.tokenizer));
        for different in [
            load_lane(folder, "other.json", 16),
            load_lane(folder, "first.json", 8),
        ] {
            assert!(!Arc::ptr_eq(&first.tokenizer, &different.tokenizer));
        }

        let tokenizer = Arc::downgrade(&first.tokenizer);
        unload_embedding_model_blocking(first).unwrap();
        assert!(
            tokenizer.upgrade().is_some(),
            "the second lane still uses it"
        );
        unload_embedding_model_blocking(copy).unwrap();
        assert!(tokenizer.upgrade().is_none(), "nobody uses it any more");
        let again = load_lane(folder, "first.json", 16);
        assert_eq!(
            again
                .tokenizer
                .tokenize("shared-tokenizer-test")
                .unwrap()
                .ids,
            [1]
        );
    }
}
