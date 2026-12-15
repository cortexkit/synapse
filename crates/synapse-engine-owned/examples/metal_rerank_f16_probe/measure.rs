use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::process::{self, Command};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use serde_json::json;
use synapse_engine_owned::OwnedDType;

use super::{Installed, Runner};

const SHAPES: [(usize, usize); 7] = [
    (20, 270),
    (1, 512),
    (8, 512),
    (20, 512),
    (1, 2048),
    (8, 2048),
    (20, 2048),
];
const REPEATS: usize = 20;

fn name(dtype: OwnedDType) -> &'static str {
    match dtype {
        OwnedDType::F32 => "f32",
        OwnedDType::F16 => "f16",
    }
}

fn inputs(rows: usize, tokens: usize) -> Vec<Vec<u32>> {
    (0..rows)
        .map(|row| {
            // A fixed query/candidate split, varied candidate IDs, no padding, and
            // real ModernBERT framing. Tokenization is outside the measurement.
            let mut ids = (0..tokens)
                .map(|i| (1000 + (row * 211 + i * 19) % 42_000) as u32)
                .collect::<Vec<_>>();
            ids[1..16].copy_from_slice(&[2000; 15]);
            ids[0] = 50281;
            ids[16] = 50282;
            ids[tokens - 1] = 50282;
            ids
        })
        .collect()
}

pub(super) fn latency(installed: &Installed, packages: &Path, output: &Path) -> Result<()> {
    let f32 = Runner::load(installed, OwnedDType::F32, packages)?;
    let f16 = Runner::load(installed, OwnedDType::F16, packages)?;
    let mut raw = File::create(output.join("latency-samples.csv"))?;
    writeln!(raw, "rows,tokens,trial,dtype,elapsed_ms")?;
    let mut summary = Vec::new();
    for (rows, tokens) in SHAPES {
        let ids = inputs(rows, tokens);
        // Warm both explicit graphs for each request shape, including tails
        // when an API request splits into several native bucket batches.
        for runner in [&f32, &f16, &f32, &f16] {
            runner.scores(ids.clone())?;
        }
        let mut f32_ms = Vec::new();
        let mut f16_ms = Vec::new();
        for trial in 0..REPEATS {
            // Balance the first slot in each pair to control for drift/heat.
            let mut pair = [(&f32, &mut f32_ms), (&f16, &mut f16_ms)];
            if trial % 2 == 1 {
                pair.reverse();
            }
            for (runner, samples) in pair {
                let ids = ids.clone();
                let start = Instant::now();
                runner.scores(ids)?;
                let ms = start.elapsed().as_secs_f64() * 1_000.0;
                samples.push(ms);
                writeln!(
                    raw,
                    "{rows},{tokens},{trial},{},{ms:.3}",
                    name(runner.engine.dtype())
                )?;
            }
        }
        f32_ms.sort_by(f64::total_cmp);
        f16_ms.sort_by(f64::total_cmp);
        let median = |times: &[f64]| (times[REPEATS / 2 - 1] + times[REPEATS / 2]) / 2.0;
        let p95 = |times: &[f64]| times[(REPEATS * 95).div_ceil(100) - 1];
        let speedup = median(&f32_ms) / median(&f16_ms);
        summary.push(json!({
            "rows": rows, "tokens_per_pair": tokens, "samples_per_dtype": REPEATS,
            "f32_p50_ms": median(&f32_ms), "f16_p50_ms": median(&f16_ms), "p50_speedup": speedup,
            "f32_p95_ms": p95(&f32_ms), "f16_p95_ms": p95(&f16_ms),
        }));
        println!(
            "{rows}x{tokens}: f32={:.3}ms f16={:.3}ms p50, {speedup:.3}x",
            median(&f32_ms),
            median(&f16_ms)
        );
    }
    serde_json::to_writer_pretty(File::create(output.join("latency.json"))?, &summary)?;
    Ok(())
}

pub(super) fn memory(
    installed: &Installed,
    dtype: OwnedDType,
    packages: &Path,
    output: &Path,
) -> Result<()> {
    let before = footprint(dtype, "before_load", output)?;
    let runner = Runner::load(installed, dtype, packages)?;
    let loaded = footprint(dtype, "after_load", output)?;
    runner.scores(inputs(20, 512))?;
    let after = footprint(dtype, "after_20x512", output)?;
    serde_json::to_writer_pretty(
        File::create(output.join(format!("memory-{}.json", name(dtype))))?,
        &json!({
            "pid": process::id(), "dtype": name(dtype), "before_load": before,
            "after_load": loaded, "after_20x512": after,
        }),
    )?;
    Ok(())
}

fn footprint(dtype: OwnedDType, phase: &str, output: &Path) -> Result<serde_json::Value> {
    let result = Command::new("/usr/bin/footprint")
        .args(["-f", "bytes", &process::id().to_string()])
        .output()?;
    ensure!(
        result.status.success(),
        "footprint: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    fs::write(
        output.join(format!("memory-{}-{phase}.txt", name(dtype))),
        &result.stdout,
    )?;
    let report = String::from_utf8(result.stdout)?;
    let total: u64 = report
        .lines()
        .find_map(|line| line.trim().strip_prefix("phys_footprint: "))
        .and_then(|value| value.split_whitespace().next())
        .context("footprint missing phys_footprint")?
        .parse()?;
    let category = |name| -> Result<u64> {
        report
            .lines()
            .find(|line| line.trim().ends_with(name))
            .and_then(|line| line.split_whitespace().next())
            .map(str::parse)
            .transpose()
            .map(|value| value.unwrap_or(0))
            .map_err(Into::into)
    };
    Ok(json!({
        "phys_footprint_bytes": total,
        "graphics_bytes": category("IOAccelerator (graphics)")?,
        "malloc_large_bytes": category("Malloc Large")?,
        "malloc_small_bytes": category("Malloc Small")?,
    }))
}
