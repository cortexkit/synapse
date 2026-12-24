#![cfg(target_os = "macos")]

use std::{env, path::PathBuf};

use anyhow::{ensure, Context, Result};
use synapse_engine_owned::qwen3_asr::MetalDecoder;
use synapse_quant::{
    q8asr::{hash_file, load_verified_asr_artifacts},
    q8ingest::Q8IngestRegistry,
};

#[test]
#[ignore = "requires a Metal GPU, pinned local ASR files, and explicit memory bounds"]
fn qwen3_asr_metal_post_load_residency() -> Result<()> {
    ensure!(
        env::var("SYNAPSE_ASR_METAL_GPU").as_deref() == Ok("1"),
        "explicit Metal opt-in required"
    );
    let checkpoint =
        PathBuf::from(env::var_os("SYNAPSE_ASR_CHECKPOINT").context("set SYNAPSE_ASR_CHECKPOINT")?);
    let cache = PathBuf::from(
        env::var_os("SYNAPSE_ASR_ARTIFACT_CACHE").context("set SYNAPSE_ASR_ARTIFACT_CACHE")?,
    );
    let host_bound: u64 = env::var("SYNAPSE_ASR_MAX_LOAD_RSS_DELTA_BYTES")?.parse()?;
    let device_bound: u64 = env::var("SYNAPSE_ASR_MAX_DECODER_WEIGHT_BYTES")?.parse()?;
    let mut registry = Q8IngestRegistry::default();
    let artifacts = load_verified_asr_artifacts(&checkpoint, &cache, &mut registry, &hash_file)?;
    let decoder = MetalDecoder::load(&checkpoint, &artifacts)?;
    let memory = decoder.load_memory();
    let delta = memory
        .host_rss_after_bytes
        .saturating_sub(memory.host_rss_before_bytes);
    let device_delta = memory
        .device_allocated_after_bytes
        .saturating_sub(memory.device_allocated_before_bytes);
    eprintln!("Qwen3-ASR post-LOAD: {memory:?}, host RSS delta {delta}, Metal allocation delta {device_delta}");
    ensure!(
        delta <= host_bound,
        "Qwen3-ASR post-LOAD host RSS delta exceeds bound"
    );
    // The decoder keeps all Q8 weights and its f16 input embedding on Metal.
    let expected_minimum = artifacts.q8.object_path.metadata()?.len() + 151_936 * 2_048 * 2;
    ensure!(
        (expected_minimum..=device_bound).contains(&memory.device_weight_bytes),
        "Qwen3-ASR post-LOAD Metal weight bytes outside bounds"
    );
    ensure!(
        device_delta <= device_bound,
        "Qwen3-ASR post-LOAD Metal allocation delta exceeds bound"
    );
    Ok(())
}
