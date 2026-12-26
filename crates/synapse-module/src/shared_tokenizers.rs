//! One tokenizer for all lanes that use the same one.
//!
//! A loaded tokenizer is millions of small allocations, hundreds of megabytes
//! for the larger vocabularies, and the lanes of one model all name the same
//! file. It never changes after loading, so they can share it.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError, Weak};

use sha2::{Digest, Sha256};
use synapse_core::{SanitizedTokenizer, TokenizationError, TokenizerConfig};

/// The digest of the tokenizer file, and the settings it was loaded with.
type Key = ([u8; 32], usize);

type Parsed = Result<Arc<SanitizedTokenizer>, TokenizationError>;

#[derive(Default)]
struct Tokenizers {
    /// Only the lanes own a tokenizer: it is gone with the last of them.
    loaded: HashMap<Key, Weak<SanitizedTokenizer>>,
    /// The parses that run now.
    parsing: HashMap<Key, Arc<OnceLock<Parsed>>>,
}

static TOKENIZERS: LazyLock<Mutex<Tokenizers>> = LazyLock::new(Mutex::default);

/// The tokenizer from the file at `path`, shared with every user that loaded a
/// file with the same contents and the same settings.
pub(crate) fn shared_tokenizer(path: &Path, config: TokenizerConfig) -> Parsed {
    // The digest comes from the bytes that are parsed, so a file that is being
    // replaced cannot be filed under the digest of the other version.
    let bytes = SanitizedTokenizer::read(path)?;
    let key = (Sha256::digest(&bytes).into(), config.max_tokens);
    share(key, || SanitizedTokenizer::from_bytes(path, &bytes, config))
}

fn share(
    key: Key,
    parse: impl FnOnce() -> Result<SanitizedTokenizer, TokenizationError>,
) -> Parsed {
    let parsing = {
        let mut tokenizers = tokenizers();
        if let Some(tokenizer) = tokenizers.loaded.get(&key).and_then(Weak::upgrade) {
            return Ok(tokenizer);
        }
        Arc::clone(tokenizers.parsing.entry(key).or_default())
    };
    // Every request to a cold model comes through here before anything limits
    // their number, and each parse needs hundreds of megabytes. So the callers
    // for one tokenizer wait for one parse. Others are parsed meanwhile.
    let parsed = parsing.get_or_init(|| parse().map(Arc::new)).clone();
    let mut tokenizers = tokenizers();
    // The first one back files the result. A failed parse is only forgotten, so
    // that the next caller tries again.
    if tokenizers
        .parsing
        .get(&key)
        .is_some_and(|current| Arc::ptr_eq(current, &parsing))
    {
        tokenizers.parsing.remove(&key);
        if let Ok(tokenizer) = &parsed {
            tokenizers
                .loaded
                .retain(|_, tokenizer| tokenizer.strong_count() > 0);
            tokenizers.loaded.insert(key, Arc::downgrade(tokenizer));
        }
    }
    parsed
}

fn tokenizers() -> MutexGuard<'static, Tokenizers> {
    // No code that holds the lock leaves the maps half changed.
    TOKENIZERS.lock().unwrap_or_else(PoisonError::into_inner)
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
                copy_digest: None,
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

    #[test]
    fn a_burst_of_callers_parses_a_tokenizer_once() {
        use std::sync::atomic::AtomicUsize;
        const CALLERS: usize = 8;
        let config = || TokenizerConfig { max_tokens: 16 };
        // The digest of no file, so no other test shares this tokenizer.
        let key = ([5; 32], 16);
        let parses = AtomicUsize::new(0);
        let burst = |fails: bool| {
            let arrived = AtomicUsize::new(0);
            let call = || {
                arrived.fetch_add(1, Ordering::SeqCst);
                super::share(key, || {
                    parses.fetch_add(1, Ordering::SeqCst);
                    while arrived.load(Ordering::SeqCst) < CALLERS {
                        std::thread::yield_now();
                    }
                    // The last one is still between its arrival and the lock.
                    std::thread::sleep(Duration::from_millis(50));
                    if fails {
                        return Err(TokenizationError::Sanitize("broken".into()));
                    }
                    SanitizedTokenizer::from_bytes(Path::new("burst"), FIRST.as_bytes(), config())
                })
            };
            std::thread::scope(|scope| {
                let callers = [(); CALLERS].map(|()| scope.spawn(call));
                callers.map(|caller| caller.join().unwrap())
            })
        };
        for refused in burst(true) {
            assert!(matches!(refused, Err(TokenizationError::Sanitize(_))));
        }
        assert_eq!(parses.load(Ordering::SeqCst), 1);
        let shared = burst(false).map(Result::unwrap);
        assert_eq!(parses.load(Ordering::SeqCst), 2, "a failure is not kept");
        assert!(shared.iter().all(|one| Arc::ptr_eq(one, &shared[0])));
    }
}
