use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, ensure, Context, Result};
use serde_json::Value;
use sha2::{Digest, Sha256};
use synapse_core::{EmbedEngine, LoadedModel, ModelCache, RuntimeConfig, ValidatedArtifact};
use synapse_engine_owned::{
    ModelFamily, OwnedDType, OwnedMetalEmbedEngine, PROJECTION_DTYPE_CONFIG_KEY,
};
use synapse_parity::manifest::Manifest;

#[path = "measure.rs"]
mod measure;
#[path = "quality.rs"]
mod quality;

const MODEL: &str = "gte-reranker-modernbert-base";
const CATALOG: &str = include_str!("../../../synapse-module/src/catalog/models.json");

pub(super) fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [mode, cache, packages, output] = args.as_slice() else {
        bail!("usage: metal_rerank_f16_probe MODE MODEL_CACHE PACKAGE_CACHE OUTPUT_DIR");
    };
    let cache = if cache == "-" {
        ModelCache::default_root()?
    } else {
        PathBuf::from(cache)
    }
    .canonicalize()
    .context("locating the installed model cache")?;
    let packages = Path::new(packages)
        .canonicalize()
        .context("create PACKAGE_CACHE first")?;
    let output = Path::new(output)
        .canonicalize()
        .context("create OUTPUT_DIR first")?;
    ensure!(
        !packages.starts_with(&cache) && !output.starts_with(&cache),
        "package cache and output must be outside the installed model cache"
    );
    let manifest =
        Manifest::from_slice(&fs::read(synapse_parity::parity_dir().join("models.json"))?)?;
    let catalog: Value = serde_json::from_str(CATALOG)?;
    let entry = catalog["models"]
        .as_array()
        .and_then(|entries| entries.iter().find(|entry| entry["id"] == MODEL))
        .context("missing catalog model")?;
    let installed = Installed::verify(&ModelCache::new(cache), &manifest, entry)?;

    match mode.as_str() {
        "parity" => quality::run(&installed, &manifest, &packages, &output),
        "latency" => measure::latency(&installed, &packages, &output),
        "memory-f32" => measure::memory(&installed, OwnedDType::F32, &packages, &output),
        "memory-f16" => measure::memory(&installed, OwnedDType::F16, &packages, &output),
        _ => bail!("unknown mode {mode}"),
    }
}

struct Installed {
    model_path: PathBuf,
    digest: String,
    metal: Value,
}

impl Installed {
    fn verify(cache: &ModelCache, manifest: &Manifest, entry: &Value) -> Result<Self> {
        let files = &manifest.model(MODEL)?.files;
        // The module keys the installed package by the sorted role/digest pairs.
        let roles = BTreeMap::from([
            ("config", format!("sha256:{}", files["config.json"])),
            ("model", format!("sha256:{}", files["model.safetensors"])),
            ("tokenizer", format!("sha256:{}", files["tokenizer.json"])),
        ]);
        let key = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&roles.iter().collect::<Vec<_>>())?)
        );
        let model_path = cache.root().join("owned-metal-models").join(key);
        for (path, name) in [
            (model_path.join("model.safetensors"), "model.safetensors"),
            (model_path.join("config.json"), "config.json"),
            (cache.blob_path(&roles["tokenizer"]), "tokenizer.json"),
        ] {
            let mut reader = BufReader::with_capacity(
                1024 * 1024,
                File::open(&path)
                    .with_context(|| format!("open installed file {}", path.display()))?,
            );
            let mut hash = Sha256::new();
            loop {
                let bytes = reader.fill_buf()?;
                if bytes.is_empty() {
                    break;
                }
                hash.update(bytes);
                let count = bytes.len();
                reader.consume(count);
            }
            ensure!(
                format!("{:x}", hash.finalize()) == files[name],
                "digest mismatch: {}",
                path.display()
            );
        }
        let metal = entry["backends"]
            .as_array()
            .and_then(|items| items.iter().find(|backend| backend["backend"] == "metal"))
            .context("missing catalog Metal lane")?;
        ensure!(
            metal["dtype"] == "f32",
            "expected the legacy f32 Metal lane"
        );
        Ok(Self {
            model_path,
            digest: manifest.model(MODEL)?.checkpoint_digest.clone(),
            metal: metal.clone(),
        })
    }
}

struct Runner {
    engine: OwnedMetalEmbedEngine,
    model: LoadedModel,
}

impl Runner {
    fn load(installed: &Installed, dtype: OwnedDType, packages: &Path) -> Result<Self> {
        let mut cfg = RuntimeConfig::default();
        for (name, value) in [
            ("model_path", installed.model_path.display().to_string()),
            ("package_cache_root", packages.display().to_string()),
            (
                "execution",
                installed.metal["execution"]
                    .as_str()
                    .context("Metal execution")?
                    .into(),
            ),
            ("max_tokens", installed.metal["max_tokens"].to_string()),
            (
                "attention_units",
                installed.metal["attention_units"].to_string(),
            ),
        ] {
            cfg.values.insert(name.into(), value);
        }
        if dtype == OwnedDType::F16 {
            cfg.values
                .insert(PROJECTION_DTYPE_CONFIG_KEY.into(), "f16".into());
        }
        // Both runs use the same verified checkpoint config. There is no catalog
        // profile for the experimental f16 lane, so scores are raw logits here.
        let mut engine = OwnedMetalEmbedEngine::new(ModelFamily::GteModernBert, dtype);
        let model = engine
            .load(
                &ValidatedArtifact {
                    digest: installed.digest.clone(),
                    format: "safetensors-package".into(),
                },
                &cfg,
            )
            .map_err(|error| anyhow!("{dtype:?} load: {error:?}"))?;
        engine
            .validate_rerank(&model)
            .map_err(|error| anyhow!("{dtype:?} rerank validation: {error:?}"))?;
        Ok(Self { engine, model })
    }

    fn scores(&self, ids: Vec<Vec<u32>>) -> Result<Vec<f32>> {
        let rows = ids.len();
        let max_tokens = ids.iter().map(Vec::len).max().unwrap_or_default();
        let scores = self
            .engine
            .rerank_pairs(&self.model, ids)
            .map_err(|error| {
                anyhow!(
                    "{:?} rerank {rows}x{max_tokens}: {error:?}",
                    self.engine.dtype()
                )
            })?
            .scores;
        ensure!(
            scores.len() == rows && scores.iter().all(|score| score.is_finite()),
            "{:?} returned invalid logits for {rows}x{max_tokens}",
            self.engine.dtype()
        );
        Ok(scores)
    }
}
