#![cfg(target_os = "macos")]

use std::fs;
use std::path::PathBuf;

use synapse_core::{EmbedEngine, RuntimeConfig, TokenBatch, ValidatedArtifact};
use synapse_engine_owned::{ModelFamily, OwnedDType, OwnedMetalEmbedEngine};

#[test]
#[ignore = "requires a local gte-modernbert-base safetensors snapshot"]
fn gte_public_load_and_inference_cover_8192_context() {
    let snapshot = gte_snapshot().expect(
        "set SYNAPSE_GTE_MODERNBERT_SAFETENSORS_SNAPSHOT or cache Alibaba-NLP/gte-modernbert-base",
    );
    for required in ["model.safetensors", "config.json"] {
        assert!(
            snapshot.join(required).is_file(),
            "{required} is missing from {}",
            snapshot.display()
        );
    }

    let cache = unique_temp_dir("owned-metal-gte-full-context");
    let mut runtime = RuntimeConfig::default();
    runtime.values.insert(
        "model_path".to_string(),
        snapshot.join("model.safetensors").display().to_string(),
    );
    runtime.values.insert(
        "package_cache_root".to_string(),
        cache.display().to_string(),
    );
    runtime
        .values
        .insert("execution".to_string(), "explicit".to_string());
    runtime
        .values
        .insert("max_tokens".to_string(), "8192".to_string());
    runtime
        .values
        .insert("attention_units".to_string(), "67108864".to_string());

    let mut engine = OwnedMetalEmbedEngine::new(ModelFamily::GteModernBert, OwnedDType::F16);
    let loaded = engine
        .load(
            &ValidatedArtifact {
                digest: "sha256:full-context-fixture".to_string(),
                format: "safetensors-package".to_string(),
            },
            &runtime,
        )
        .expect("public owned-metal load accepts the certified 8192-token budget");
    assert_eq!(
        package_count(&cache),
        10,
        "full-context load keeps the established short-shape eager set"
    );
    let batch = TokenBatch {
        items: vec![vec![1_u32; 8192]],
    };
    let vectors = engine
        .embed_batch(&loaded, batch.clone())
        .expect("public owned-metal inference covers 8192 tokens");
    assert_eq!(package_count(&cache), 11);
    let repeated = engine
        .embed_batch(&loaded, batch)
        .expect("full-context graph is reused");
    assert_eq!(package_count(&cache), 11);
    assert_eq!(vectors, repeated);
    assert_eq!(vectors.len(), 1);
    assert_eq!(vectors[0].len(), 768);
    let _ = fs::remove_dir_all(cache);
}

#[test]
#[ignore = "requires a local gte-modernbert-base safetensors snapshot"]
fn gte_reuses_precompiled_packages_across_calls() {
    let snapshot = gte_snapshot().expect(
        "set SYNAPSE_GTE_MODERNBERT_SAFETENSORS_SNAPSHOT or cache Alibaba-NLP/gte-modernbert-base",
    );
    let cache = unique_temp_dir("owned-metal-gte-packages");
    let mut runtime = RuntimeConfig::default();
    runtime.values.insert(
        "model_path".into(),
        snapshot.join("model.safetensors").display().to_string(),
    );
    runtime
        .values
        .insert("package_cache_root".into(), cache.display().to_string());
    runtime.values.insert("execution".into(), "explicit".into());
    runtime.values.insert("max_tokens".into(), "512".into());
    let mut engine = OwnedMetalEmbedEngine::new(ModelFamily::GteModernBert, OwnedDType::F16);
    let loaded = engine
        .load(
            &ValidatedArtifact {
                digest: "sha256:fixture".into(),
                format: "safetensors-package".into(),
            },
            &runtime,
        )
        .expect("load owned-metal GTE ModernBERT");
    assert_eq!(package_count(&cache), 10);

    // Both calls pad to 64 tokens. Two rows use the precompiled eight-row graph;
    // the single-row graph compiles on demand.
    let batch = TokenBatch {
        items: vec![vec![50281, 100, 50282], vec![50281, 200, 300, 50282]],
    };
    let first = engine.embed_batch(&loaded, batch.clone()).unwrap();
    assert_eq!(first, engine.embed_batch(&loaded, batch).unwrap());
    assert_eq!(first.iter().map(Vec::len).collect::<Vec<_>>(), [768, 768]);
    assert_eq!(package_count(&cache), 10);

    let singleton = TokenBatch {
        items: vec![vec![50281, 400, 50282]],
    };
    let first = engine.embed_batch(&loaded, singleton.clone()).unwrap();
    assert_eq!(first.iter().map(Vec::len).collect::<Vec<_>>(), [768]);
    assert_eq!(package_count(&cache), 11);
    assert_eq!(first, engine.embed_batch(&loaded, singleton).unwrap());
    assert_eq!(package_count(&cache), 11);
    fs::remove_dir_all(cache).unwrap();
}

#[test]
fn encode_hidden_cls_normalized_matches_gte_embed() {
    let snapshot = gte_snapshot().expect("GTE fixture required for hidden-state equivalence");
    let cache = unique_temp_dir("owned-metal-gte-hidden");
    let mut runtime = RuntimeConfig::default();
    runtime.values.insert(
        "model_path".into(),
        snapshot.join("model.safetensors").display().to_string(),
    );
    runtime
        .values
        .insert("package_cache_root".into(), cache.display().to_string());
    runtime.values.insert("max_tokens".into(), "64".into());
    runtime
        .values
        .insert("attention_units".into(), "8192".into());
    let mut engine = OwnedMetalEmbedEngine::new(ModelFamily::GteModernBert, OwnedDType::F32);
    let loaded = engine
        .load(
            &ValidatedArtifact {
                digest: "sha256:hidden-fixture".into(),
                format: "safetensors-package".into(),
            },
            &runtime,
        )
        .unwrap();
    let sequences = vec![vec![50281, 100, 200, 50282], vec![50281, 300, 50282]];
    let hidden = engine
        .encode_hidden(&loaded, &sequences, Some((2, 64)))
        .unwrap();
    assert_eq!((hidden.batch, hidden.seq, hidden.hidden), (2, 64, 768));
    assert_eq!(
        hidden
            .attention_mask
            .iter()
            .map(|&x| usize::from(x))
            .sum::<usize>(),
        7
    );
    let embedded = engine
        .embed_batch(&loaded, TokenBatch { items: sequences })
        .unwrap();
    // GTE embedding uses the CLS token followed by L2 normalization, not mean pooling.
    for (row, expected) in embedded.iter().enumerate() {
        let start = row * hidden.seq * hidden.hidden;
        let cls = &hidden.data[start..start + hidden.hidden];
        let norm = cls.iter().map(|x| x * x).sum::<f32>().sqrt();
        for (&actual, &expected) in cls.iter().zip(expected) {
            assert!((actual / norm - expected).abs() <= 1e-5);
        }
    }
    fs::remove_dir_all(cache).unwrap();
}

fn gte_snapshot() -> Option<PathBuf> {
    if let Ok(path) = std::env::var("SYNAPSE_GTE_MODERNBERT_SAFETENSORS_SNAPSHOT") {
        return Some(PathBuf::from(path));
    }
    let snapshots = PathBuf::from(std::env::var("HOME").ok()?)
        .join(".cache/huggingface/hub/models--Alibaba-NLP--gte-modernbert-base/snapshots");
    fs::read_dir(snapshots)
        .ok()?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|path| path.join("model.safetensors").is_file())
}

fn package_count(root: &std::path::Path) -> usize {
    fs::read_dir(root)
        .into_iter()
        .flatten()
        .filter_map(Result::ok)
        .flat_map(|entry| fs::read_dir(entry.path()).into_iter().flatten())
        .filter_map(Result::ok)
        .filter(|entry| {
            entry.path().extension().and_then(|value| value.to_str()) == Some("mpsgraphpackage")
        })
        .count()
}

fn unique_temp_dir(label: &str) -> PathBuf {
    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("synapse-{label}-{}-{nonce}", std::process::id()))
}
