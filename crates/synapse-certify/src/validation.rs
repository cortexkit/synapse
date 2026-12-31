//! Offline validation using candidate-owned catalog pins and embedded references.
use crate::{
    derive_cells, hex, identity, refuse, row_backend, safe_file, self_check, Catalog,
    CertificationRecord, Record, Result, RECORD_SCHEMA,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use synapse_parity::evaluator::{fixture_set_id, FixtureSet};
use synapse_parity::manifest::ToleranceClass;
use synapse_parity::qwen_asr_certification as parity;

/// Rechecks a record's claims without executing the candidate or running Git.
/// Only fixture corpus bytes come from the checkout; their paths and digests,
/// profile settings and architecture come from the candidate's embedded data.
pub fn validate_record(
    record: &Record,
    checkout: &Path,
    assets: &Path,
    catalog: &Catalog,
) -> Result<()> {
    validate_record_claims(record, checkout, catalog)?;
    for artifact in &record.executed_artifacts {
        if crate::digest(assets, &artifact.file)? != artifact.sha256 {
            return Err(refuse(format!(
                "executed artifact digest mismatch: {}",
                artifact.file
            )));
        }
    }
    Ok(())
}

pub(crate) fn validate_record_claims(
    record: &Record,
    checkout: &Path,
    catalog: &Catalog,
) -> Result<()> {
    identity(record)?;
    if record.operation == "transcribe" {
        return Err(refuse("transcribe_requires_task_record"));
    }
    let cells = derive_cells(&catalog.lanes);
    let cell = cells
        .iter()
        .find(|cell| cell.row_id == record.row_id && cell.key() == record.cell_key())
        .ok_or_else(|| {
            refuse(format!(
                "undeclared_certification_cell: {}/{}",
                record.row_id, record.model
            ))
        })?;
    if record.status != "passed" {
        return Err(refuse("invalid_certification_status"));
    }
    if !record.parity.passed() {
        return Err(refuse("parity_gate_failed"));
    }
    if !record.admission.passed() {
        return Err(refuse("admission_gate_failed"));
    }
    let manifest = self_check::manifest()?;
    let model = manifest
        .model(&record.model)
        .map_err(|error| refuse(error.to_string()))?;
    let expected_id = fixture_set_id(&manifest, &record.model);
    if record.parity.fixture_set_id != expected_id {
        return Err(refuse("fixture_set_id_mismatch"));
    }
    let index = self_check::source_index()?;
    let entry = &index[&expected_id];
    let path = entry["path"]
        .as_str()
        .ok_or_else(|| refuse("embedded_fixture_index_invalid"))?;
    let digest = entry["sha256"]
        .as_str()
        .ok_or_else(|| refuse("embedded_fixture_index_invalid"))?;
    safe_file(path)?;
    let bytes = std::fs::read(checkout.join("bench/parity").join(path))
        .map_err(|error| refuse(format!("fixture_file_unavailable: {path}: {error}")))?;
    let fixtures = FixtureSet::from_bytes(&manifest, &record.model, &bytes, digest)
        .map_err(|error| refuse(error.to_string()))?;
    let count = fixtures.cases().len();
    if record.parity.completed_fixtures != count || record.parity.expected_fixtures != count {
        return Err(refuse("fixture_count_mismatch"));
    }
    if record.fingerprint != cell.fingerprint {
        return Err(refuse("catalog_fingerprint_mismatch"));
    }
    let expected_profile = &cell.profile_id;
    if &record.profile_id != expected_profile || &record.parity.profile_id != expected_profile {
        return Err(refuse("catalog_profile_mismatch"));
    }
    let profile = manifest
        .profiles
        .get(expected_profile)
        .ok_or_else(|| refuse("embedded_profile_missing"))?;
    let tolerance = match profile.rerank_tolerance_class {
        ToleranceClass::Fp32 => "fp32",
        ToleranceClass::Fp16 => "fp16",
    };
    if record.parity.tolerance_class != tolerance {
        return Err(refuse("tolerance_class_mismatch"));
    }
    let task = catalog
        .tasks
        .get(&record.model)
        .ok_or_else(|| refuse("catalog_task_missing"))?;
    if record.operation != *task || record.parity.operation != *task {
        return Err(refuse("catalog_operation_mismatch"));
    }
    if record.row_id == "ane-m5" {
        let placement = record
            .placement
            .as_ref()
            .ok_or_else(|| refuse("placement_missing"))?;
        let layers = model
            .architecture
            .int("num_hidden_layers")
            .map_err(|error| refuse(error.to_string()))? as usize;
        if placement.layer_count != layers {
            return Err(refuse("placement_layer_count_mismatch"));
        }
        if placement.admitted_count == 0 {
            return Err(refuse("placement_admission_missing"));
        }
        if placement.inventories.len() != placement.admitted_count {
            return Err(refuse("placement_inventory_count_mismatch"));
        }
        if !placement
            .inventories
            .iter()
            .all(|inventory| inventory.passed(layers, &record.model))
        {
            return Err(refuse("placement_inventory_failed"));
        }
    }
    Ok(())
}

/// Models for which one hardware row per engine is enough. The full test of the
/// speech model with name lists takes hours. The two models for many languages run
/// the same ModernBERT code as the GTE models, which have passed on every row.
fn one_row_proves_the_engine(model: &str) -> bool {
    [
        parity::MODEL,
        "bekko-embedding-a25m",
        "mmbert-reranker-base",
    ]
    .contains(&model)
}

/// Requires a passing result for every cell the compiled catalog declares.
///
/// A result counts for as long as the engine code it tested ships: the
/// catalog's fingerprint changes with that code, and only a record with the
/// same fingerprint is evidence. The commit it was measured at doesn't matter,
/// so a new package doesn't need the hardware again. Records of retired lanes,
/// of earlier engine code and of an earlier sealed Qwen3-ASR profile are history
/// and are passed over.
///
/// Returns each proven cell with the commit of its first accepted record.
pub fn validate_records(
    records: &[CertificationRecord],
    checkout: &Path,
    catalog: &Catalog,
) -> Result<Vec<Proven>> {
    let cells = derive_cells(&catalog.lanes);
    let mut proven = BTreeMap::new();
    for record in records {
        let (row, model, commit) = record.key();
        let current = cells.iter().any(|cell| {
            cell.row_id == row && cell.key() == model && cell.fingerprint == record.fingerprint()
        }) && record.measured_with_current_profile();
        if !current {
            continue;
        }
        record.validate_claims(checkout, catalog)?;
        proven
            .entry((row.to_string(), model.to_string()))
            .or_insert_with(|| commit.to_string());
    }
    for cell in &cells {
        if proven.contains_key(&(cell.row_id.clone(), cell.key().to_string())) {
            continue;
        }
        let proven_elsewhere = one_row_proves_the_engine(&cell.model)
            && proven.keys().any(|(row, model)| {
                model == cell.key() && row_backend(row) == row_backend(&cell.row_id)
            });
        if !proven_elsewhere {
            return Err(refuse(format!(
                "missing_certification_cell: {}/{}",
                cell.row_id,
                cell.key()
            )));
        }
    }
    Ok(proven
        .into_iter()
        .map(|((row_id, model), source_commit)| Proven {
            row_id,
            model,
            source_commit,
        })
        .collect())
}

/// A catalog cell with a passing result and the commit it was measured at.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Proven {
    pub row_id: String,
    pub model: String,
    pub source_commit: String,
}

/// Neural Engine stress report kept at the root of a commit's evidence folder.
pub const COMMIT_STRESS_REPORT: &str = "ane-direct-stress.json";

/// Reads every commit's evidence folder and requires a result for each cell.
/// A file that isn't where its own content says it belongs is refused.
pub fn validate_checkout(checkout: &Path, catalog: &Catalog) -> Result<Vec<Proven>> {
    let mut records = Vec::new();
    for commit in entries(&checkout.join("docs/evidence/certification"))? {
        let source = name(&commit)?;
        if !hex(&source, 40) {
            return Err(refuse("record_path_mismatch"));
        }
        for row in entries(&commit)? {
            // The release gate's Python check reads this report. Any other
            // loose file is refused.
            if row.is_file() && name(&row)? == COMMIT_STRESS_REPORT {
                continue;
            }
            if !row.is_dir() {
                return Err(refuse("record_path_mismatch"));
            }
            for file in entries(&row)? {
                if !file.is_file() || file.extension().is_none_or(|suffix| suffix != "json") {
                    return Err(refuse("record_path_mismatch"));
                }
                let bytes = std::fs::read(&file).map_err(|error| refuse(error.to_string()))?;
                let value: serde_json::Value =
                    serde_json::from_slice(&bytes).map_err(|error| refuse(error.to_string()))?;
                // Earlier record formats lack fields that today's checks need.
                if value["schema"] != RECORD_SCHEMA && value["schema"] != crate::qwen_asr::SCHEMA {
                    continue;
                }
                let record: CertificationRecord =
                    serde_json::from_value(value).map_err(|error| refuse(error.to_string()))?;
                let (record_row, model, record_commit) = record.key();
                if record_row != name(&row)?
                    || Some(model) != file.file_stem().and_then(|stem| stem.to_str())
                    || record_commit != source
                {
                    return Err(refuse("record_path_mismatch"));
                }
                records.push(record);
            }
        }
    }
    validate_records(&records, checkout, catalog)
}

/// The paths in `directory`, sorted so that a refusal always names the same file.
fn entries(directory: &Path) -> Result<Vec<PathBuf>> {
    let mut paths = std::fs::read_dir(directory)
        .and_then(|entries| {
            entries
                .map(|entry| entry.map(|entry| entry.path()))
                .collect::<std::io::Result<Vec<_>>>()
        })
        .map_err(|error| refuse(format!("{}: {error}", directory.display())))?;
    paths.sort();
    Ok(paths)
}

fn name(path: &Path) -> Result<String> {
    path.file_name()
        .and_then(|name| name.to_str())
        .map(str::to_string)
        .ok_or_else(|| refuse("record_path_mismatch"))
}
