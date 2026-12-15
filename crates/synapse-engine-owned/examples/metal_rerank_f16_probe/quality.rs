use std::collections::BTreeMap;
use std::fs::File;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use synapse_engine_owned::OwnedDType;
use synapse_parity::evaluator::{evaluate, FixtureSet, ObservedCase, Output};
use synapse_parity::manifest::Manifest;

use super::{Installed, Runner, MODEL};

const F32_PROFILE: &str = "gte-reranker-modernbert-base.owned-metal";
const TRIAL_PROFILE: &str = "metal-rerank-f16-probe";

pub(super) fn run(
    installed: &Installed,
    manifest: &Manifest,
    packages: &Path,
    output: &Path,
) -> Result<()> {
    let fixtures = FixtureSet::load(&synapse_parity::parity_dir(), manifest, MODEL)?;
    let fp16 = manifest.profiles[&format!("{MODEL}.owned-cuda")].rerank_tolerance_class;
    ensure!(
        fp16 == manifest.profiles[&format!("{MODEL}.owned-vulkan")].rerank_tolerance_class,
        "CUDA and Vulkan must agree on the tolerance class"
    );

    let collect = |dtype| -> Result<_> {
        let runner = Runner::load(installed, dtype, packages)?;
        let mut observed = BTreeMap::new();
        for chunk in fixtures.cases().chunks(8) {
            let ids = chunk.iter().map(|case| case.input_ids.clone()).collect();
            for (case, score) in chunk.iter().zip(probabilities(&runner, ids)?) {
                observed.insert(
                    case.id.clone(),
                    ObservedCase {
                        output: Output::Score(score),
                        input_ids: case.input_ids.clone(),
                        readout: None,
                    },
                );
            }
        }
        Ok(observed)
    };
    let observed32 = collect(OwnedDType::F32)?;
    let observed16 = collect(OwnedDType::F16)?;
    let baseline = evaluate(
        manifest,
        F32_PROFILE,
        installed.metal["fingerprint"]
            .as_str()
            .context("legacy fingerprint")?,
        &fixtures,
        &observed32,
    )?;

    // Keep the sealed manifest unchanged on disk. The trial uses only the GPU
    // f16 tolerance class, not the CUDA/Vulkan weights, profile identity or fingerprint.
    let mut trial_manifest = manifest.clone();
    let mut trial_profile = manifest.profiles[F32_PROFILE].clone();
    trial_profile.rerank_tolerance_class = fp16;
    trial_manifest
        .profiles
        .insert(TRIAL_PROFILE.into(), trial_profile);
    let trial = evaluate(
        &trial_manifest,
        TRIAL_PROFILE,
        "unregistered-probe",
        &fixtures,
        &observed16,
    )?;

    let mut pools: BTreeMap<&str, Vec<_>> = BTreeMap::new();
    for case in fixtures.cases() {
        if let Some(pool) = &case.pool {
            pools.entry(pool).or_default().push(case.id.as_str());
        }
    }
    let mut rankings = BTreeMap::new();
    for (pool, ids) in pools {
        let scores = |observed: &BTreeMap<String, ObservedCase>| -> Vec<f64> {
            ids.iter()
                .map(|&id| match observed[id].output {
                    Output::Score(score) => score,
                    Output::Embedding(_) => unreachable!("rerank collects scores only"),
                })
                .collect()
        };
        rankings.insert(
            pool,
            order_agreement(&ids, &scores(&observed32), &scores(&observed16)),
        );
    }
    let all_top1 = rankings.values().all(|row| row["top1_agrees"] == true);
    let all_full_order = rankings
        .values()
        .all(|row| row["full_order_agrees"] == true);
    let passed = baseline.failures.is_empty() && trial.failures.is_empty() && all_top1;
    let path = output.join("parity.json");
    serde_json::to_writer_pretty(
        File::create(&path)?,
        &json!({
            "passed": passed,
            "all_top1_agree": all_top1,
            "all_full_orders_agree": all_full_order,
            "sealed_f32": baseline,
            "sealed_f16": trial,
            "sealed_pool_agreement": rankings,
        }),
    )?;
    println!(
        "{}: passed={passed}, all_top1_agree={all_top1}, all_full_orders_agree={all_full_order}",
        path.display()
    );
    ensure!(
        passed,
        "reference or top-1 gate failed; see {}",
        path.display()
    );
    Ok(())
}

fn probabilities(runner: &Runner, ids: Vec<Vec<u32>>) -> Result<Vec<f64>> {
    Ok(runner
        .scores(ids)?
        .into_iter()
        .map(|logit| f64::from(1.0 / (1.0 + (-logit).exp())))
        .collect())
}

fn order_agreement(ids: &[&str], f32: &[f64], f16: &[f64]) -> Value {
    let order = |scores: &[f64]| {
        let mut indices: Vec<_> = (0..scores.len()).collect();
        // Use input order to break exact ties. Unlike the manifest evaluator's
        // reference gate, this comparison counts changes between near ties.
        indices.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        indices
    };
    let f32_order = order(f32);
    let f16_order = order(f16);
    json!({
        "top1_agrees": f32_order.first() == f16_order.first(),
        "full_order_agrees": f32_order == f16_order,
        "f32_order": f32_order.iter().map(|&i| &ids[i]).collect::<Vec<_>>(),
        "f16_order": f16_order.iter().map(|&i| &ids[i]).collect::<Vec<_>>(),
    })
}
