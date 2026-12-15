//! Opt-in hardware probe; Cargo tests do not run it. Run one lane at a time:
//! `metal_residency_probe LANE MODEL_CACHE SCRATCH_CACHE [IDLE_SECONDS|simulate]`
//! MODEL_CACHE is read-only. SCRATCH_CACHE is a separate, writable Metal package cache.
//! `simulate` requires `--features test-support`; it advances only the idle cutoff.
//! Output gives phase, rows, sequence, runtime (ms), total/graphics/malloc bytes,
//! graphics regions, and SHA-256 of exact output bits (if any).

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("metal_residency_probe requires macOS and Metal");
}

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    probe::run()
}

#[cfg(target_os = "macos")]
mod probe {
    use std::collections::BTreeMap;
    use std::path::{Path, PathBuf};
    use std::process::{self, Command};
    use std::time::{Duration, Instant};

    use anyhow::{bail, Context, Result};
    use serde_json::Value;
    use sha2::{Digest, Sha256};
    use synapse_core::{
        EmbedEngine, LoadedModel, ModelCache, RuntimeConfig, SanitizedTokenizer, TokenBatch,
        TokenizerConfig, ValidatedArtifact, Vectors,
    };
    use synapse_engine_owned::{ModelFamily, OwnedDType, OwnedMetalEmbedEngine};

    pub fn run() -> Result<()> {
        let args = std::env::args().skip(1).collect::<Vec<_>>();
        if !(3..=4).contains(&args.len()) {
            bail!("usage: metal_residency_probe LANE MODEL_CACHE SCRATCH_CACHE [IDLE_SECONDS|simulate]");
        }
        let cache = ModelCache::new(PathBuf::from(&args[1]));
        let scratch = Path::new(&args[2])
            .canonicalize()
            .context("create SCRATCH_CACHE first")?;
        anyhow::ensure!(
            !scratch.starts_with(cache.root().canonicalize()?),
            "SCRATCH_CACHE must be outside MODEL_CACHE"
        );
        let idle = args.get(3).map(String::as_str);
        let catalog: Value =
            serde_json::from_str(include_str!("../../synapse-module/src/catalog/models.json"))?;
        let entry = catalog["models"]
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["id"] == args[0])
            .context("unknown catalog model")?;
        let rerank = match args[0].as_str() {
            "gte-reranker-modernbert-base" => true,
            "qwen3-embedding-0.6b" => false,
            _ => bail!("this probe supports only the Metal GTE reranker and Qwen3 embedder"),
        };
        let metal = entry["backends"]
            .as_array()
            .unwrap()
            .iter()
            .find(|backend| backend["backend"] == "metal")
            .context("missing Metal backend")?;

        // Match the module's installed package layout: model and config live
        // together under the sorted-role digest; the tokenizer is a separate blob.
        let roles = entry["files"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|file| {
                file["backends"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|b| b == "metal")
            })
            .map(|file| {
                (
                    file["role"].as_str().unwrap(),
                    format!("sha256:{}", file["sha256"].as_str().unwrap()),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let key = format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(&roles.iter().collect::<Vec<_>>())?)
        );
        let package = cache.root().join("owned-metal-models").join(&key);
        let tokenizer = SanitizedTokenizer::from_file(
            cache.blob_path(&roles["tokenizer"]),
            TokenizerConfig {
                max_tokens: metal["max_tokens"].as_u64().unwrap() as usize,
            },
        )?;
        let mut cfg = RuntimeConfig::default();
        for (name, value) in [
            ("model_path", package.display().to_string()),
            ("package_cache_root", scratch.display().to_string()),
            ("execution", metal["execution"].as_str().unwrap().into()),
            ("max_tokens", metal["max_tokens"].to_string()),
            ("attention_units", metal["attention_units"].to_string()),
        ] {
            cfg.values.insert(name.into(), value);
        }
        let mut engine = OwnedMetalEmbedEngine::new(
            ModelFamily::parse(metal["family"].as_str().unwrap())?,
            OwnedDType::parse(metal["dtype"].as_str().unwrap())?,
        );
        println!(
            "# lane={} pid={} package={}",
            args[0],
            process::id(),
            package.display()
        );
        println!("phase,rows,seq,ms,footprint_bytes,graphics_bytes,malloc_large_bytes,malloc_small_bytes,graphics_regions,output_sha256");
        snapshot("before_load", 0, 0, Duration::ZERO, "")?;
        let start = Instant::now();
        let loaded = engine
            .load(
                &ValidatedArtifact {
                    digest: format!("sha256:{key}"),
                    format: "safetensors-package".into(),
                },
                &cfg,
            )
            .map_err(|error| anyhow::anyhow!("load {}: {error:?}", package.display()))?;
        snapshot("load", 0, 0, start.elapsed(), "")?;

        let terminal = engine
            .tokenizer_policy(&loaded)
            .map_err(|error| anyhow::anyhow!("tokenizer policy: {error:?}"))?
            .terminal_token_id;
        let attention_units = metal["attention_units"].as_u64().unwrap() as usize;
        let mut cases = Vec::new();
        for seq in engine
            .model_info(&loaded)
            .context("missing loaded buckets")?
            .buckets
        {
            let capacity = 8.min(attention_units / (seq * seq));
            for rows in [1, capacity]
                .into_iter()
                .take(if capacity == 1 { 1 } else { 2 })
            {
                // Non-padding token IDs kept identical for the post-idle call.
                let inputs = (0..rows)
                    .map(|row| {
                        let mut ids = vec![42 + row as u32; seq];
                        if let Some(terminal) = terminal {
                            ids[seq - 1] = terminal;
                        }
                        ids
                    })
                    .collect::<Vec<_>>();
                let digest = measure(&engine, &loaded, rerank, "first", inputs.clone(), seq)?;
                cases.push((seq, inputs, digest));
            }
        }
        for (i, fixture) in entry["self_check"]["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .enumerate()
        {
            let inputs = if rerank {
                let query = fixture["query"].as_str().unwrap();
                fixture["candidates"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|text| {
                        tokenizer
                            .tokenizer()
                            .encode((query, text.as_str().unwrap()), true)
                            .map(|encoding| encoding.get_ids().to_vec())
                            .map_err(|error| anyhow::anyhow!(error))
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                let mut ids = tokenizer.tokenize(fixture.as_str().unwrap())?.ids;
                if let Some(terminal) = terminal {
                    if ids.last() == Some(&terminal) {
                        ids.pop();
                    }
                    ids.truncate(tokenizer.max_tokens());
                    ids.push(terminal);
                }
                vec![ids]
            };
            measure(&engine, &loaded, rerank, &format!("fixture_{i}"), inputs, 0)?;
        }
        if let Some(idle) = idle {
            let elapsed = if idle == "simulate" {
                simulate_idle(
                    &engine,
                    &loaded,
                    cases.iter().filter(|(seq, _, _)| *seq > 512).count(),
                )?;
                Duration::ZERO
            } else {
                let elapsed = Duration::from_secs(idle.parse()?);
                std::thread::sleep(elapsed);
                elapsed
            };
            snapshot("idle", 0, 0, elapsed, "")?;
            for (seq, inputs, before) in cases {
                let after = measure(&engine, &loaded, rerank, "after_idle", inputs, seq)?;
                anyhow::ensure!(
                    after == before,
                    "changed output bits after idle at sequence {seq}"
                );
            }
        }
        engine.unload(&loaded);
        snapshot("unload", 0, 0, Duration::ZERO, "")
    }

    fn simulate_idle(
        engine: &OwnedMetalEmbedEngine,
        loaded: &LoadedModel,
        expected: usize,
    ) -> Result<()> {
        #[cfg(not(feature = "test-support"))]
        {
            let _ = (engine, loaded, expected);
            bail!("simulate requires --features test-support");
        }
        #[cfg(feature = "test-support")]
        {
            anyhow::ensure!(
                engine.test_sweep_idle_plans(loaded, Duration::ZERO) == 0,
                "fresh plans were removed"
            );
            let removed = engine.test_sweep_idle_plans(loaded, Duration::from_secs(600));
            anyhow::ensure!(
                removed == expected as u64,
                "released {removed} plans, expected {expected}"
            );
            anyhow::ensure!(
                engine.test_sweep_idle_plans(loaded, Duration::from_secs(600)) == 0,
                "removed a plan twice"
            );
            println!("# released {removed} idle plans");
            Ok(())
        }
    }

    fn measure(
        engine: &OwnedMetalEmbedEngine,
        loaded: &LoadedModel,
        rerank: bool,
        phase: &str,
        inputs: Vec<Vec<u32>>,
        seq: usize,
    ) -> Result<String> {
        let rows = inputs.len();
        let start = Instant::now();
        let output: Vectors = if rerank {
            let scores = engine
                .rerank_pairs(loaded, inputs)
                .map_err(|error| anyhow::anyhow!("rerank {rows}x{seq}: {error:?}"))?;
            let probabilities = scores
                .scores
                .iter()
                .map(|&logit| 1.0 / (1.0 + (-logit).exp()))
                .collect();
            vec![scores.scores, probabilities]
        } else {
            engine
                .embed_batch(loaded, TokenBatch { items: inputs })
                .map_err(|error| anyhow::anyhow!("embed {rows}x{seq}: {error:?}"))?
        };
        let elapsed = start.elapsed();
        let mut digest = Sha256::new();
        for vector in output {
            digest.update((vector.len() as u64).to_le_bytes());
            for value in vector {
                digest.update(value.to_bits().to_le_bytes());
            }
        }
        let digest = format!("{:x}", digest.finalize());
        snapshot(phase, rows, seq, elapsed, &digest)?;
        Ok(digest)
    }

    fn snapshot(
        phase: &str,
        rows: usize,
        seq: usize,
        elapsed: Duration,
        digest: &str,
    ) -> Result<()> {
        let output = Command::new("/usr/bin/footprint")
            .args(["-f", "bytes", &process::id().to_string()])
            .output()?;
        anyhow::ensure!(
            output.status.success(),
            "footprint: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report = String::from_utf8(output.stdout)?;
        let total: u64 = report
            .lines()
            .find_map(|line| line.trim().strip_prefix("phys_footprint: "))
            .and_then(|value| value.split_whitespace().next())
            .context("footprint output did not report phys_footprint")?
            .parse()?;
        let category = |name| -> Result<(u64, u64)> {
            let Some(line) = report
                .lines()
                .find_map(|line| line.trim().strip_suffix(name))
            else {
                return Ok((0, 0));
            };
            let fields = line.split_whitespace().collect::<Vec<_>>();
            Ok((fields[0].parse()?, fields[6].parse()?))
        };
        let (graphics, regions) = category("IOAccelerator (graphics)")?;
        let (large, _) = category("Malloc Large")?;
        let (small, _) = category("Malloc Small")?;
        println!(
            "{phase},{rows},{seq},{:.3},{total},{graphics},{large},{small},{regions},{digest}",
            elapsed.as_secs_f64() * 1_000.0
        );
        Ok(())
    }
}
