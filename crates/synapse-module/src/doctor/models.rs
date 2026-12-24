use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Read,
    path::{Path, PathBuf},
};

use cortexkit_doctor::{Evidence, EvidenceValue, Finding, Mode, Severity};
use rusqlite::{params, Connection};
use synapse_core::ModelCache;

use super::{code, data_path, finding};
use crate::{
    catalog::{Catalog, CatalogFile},
    integrity::sha256_reader,
};

/// One backend's install record and its files, as the engine wrote them.
pub(super) struct Install {
    catalog_id: String,
    manifest_digest: String,
    backend: String,
    /// File path in the catalog and its recorded digest.
    members: Vec<(String, String)>,
}

pub(super) fn read_installs(conn: &Connection) -> rusqlite::Result<Vec<Install>> {
    let mut installs = conn
        .prepare("SELECT catalog_id, manifest_digest, backend FROM catalog_installs ORDER BY catalog_id, backend")?
        .query_map([], |row| {
            Ok(Install {
                catalog_id: row.get(0)?,
                manifest_digest: row.get(1)?,
                backend: row.get(2)?,
                members: Vec::new(),
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut members = conn.prepare(
        "SELECT path, digest FROM catalog_install_members
         WHERE catalog_id = ?1 AND manifest_digest = ?2 AND backend = ?3 ORDER BY path",
    )?;
    for install in &mut installs {
        install.members = members
            .query_map(
                params![install.catalog_id, install.manifest_digest, install.backend],
                |row| Ok((row.get(0)?, row.get(1)?)),
            )?
            .collect::<rusqlite::Result<_>>()?;
    }
    Ok(installs)
}

pub(super) fn check(
    installs: &[Install],
    root: &Path,
    catalog: &Catalog,
    mode: Mode,
) -> Vec<Finding> {
    let cache = ModelCache::new(root);
    // The folder itself may be a link to another disk. Its files may not lead
    // out of the place it links to.
    let resolved_root = root.canonicalize().unwrap_or_else(|_| root.to_path_buf());
    let root = resolved_root.as_path();
    let mut findings = Vec::new();
    let mut hashes = BTreeMap::new();
    for model in &catalog.models {
        let manifest = model.manifest_digest();
        let mut files = BTreeMap::new();
        let mut problem = None;
        for install in installs
            .iter()
            .filter(|row| row.catalog_id == model.id && row.manifest_digest == manifest)
        {
            let Some(backend) = model
                .backends
                .iter()
                .find(|row| row.backend == install.backend)
            else {
                continue;
            };
            let backend = backend.backend.as_str();
            let pins = model
                .backend_named_files(backend)
                .collect::<BTreeMap<_, _>>();
            let mut seen = BTreeSet::new();
            for (path, digest) in &install.members {
                if let Some(file) = pins
                    .get(path.as_str())
                    .filter(|file| file.sha256 == *digest)
                {
                    // Only trusted catalog pins become filesystem paths; a row's
                    // recorded digest must match the pin before it is used.
                    seen.insert(file.path.as_str());
                    files.insert(cache.blob_path(&file.sha256), *file);
                } else {
                    problem.get_or_insert_with(|| vec![code("reason", "invalid_install_member")]);
                }
            }
            if let Some((_, file)) = pins.iter().find(|(path, _)| !seen.contains(**path)) {
                problem.get_or_insert_with(|| {
                    file_evidence(
                        &cache.blob_path(&file.sha256),
                        file,
                        "missing_install_member",
                        None,
                    )
                });
            }
        }

        let mut to_hash = Vec::new();
        for (path, file) in files {
            match check_file_size(root, &path, file) {
                Ok(()) if mode == Mode::Full => to_hash.push((path, file)),
                Ok(()) => {}
                Err(evidence) => {
                    problem.get_or_insert(evidence);
                }
            }
        }
        // Prefer the same finding and evidence as the quick check if both a
        // missing file and a digest mismatch would trigger one repair command.
        for (path, file) in to_hash {
            let matches = hashes
                .entry(path.clone())
                .or_insert_with(|| digest_matches(root, &path, file));
            if !*matches {
                problem.get_or_insert_with(|| file_evidence(&path, file, "digest_mismatch", None));
            }
        }
        if let Some(evidence) = problem {
            findings.push(finding(
                &format!("models.files_missing.{}", model.id),
                Severity::Error,
                format!(
                    "The model {} has missing or damaged files. Run `ck synapse models download {}` to download them again.",
                    model.id, model.id
                ),
                evidence,
            ));
        }
    }
    findings
}

fn check_file_size(root: &Path, path: &Path, file: &CatalogFile) -> Result<(), Vec<Evidence>> {
    let size = confined_file(root, path).map(|(_, meta)| meta.len());
    if size == Some(file.size_bytes) {
        return Ok(());
    }
    let reason = if size.is_some() {
        "size_mismatch"
    } else {
        "file_missing"
    };
    Err(file_evidence(path, file, reason, size))
}

fn confined_file(root: &Path, path: &Path) -> Option<(PathBuf, fs::Metadata)> {
    let resolved = path.canonicalize().ok()?;
    if !resolved.starts_with(root) {
        return None;
    }
    let meta = resolved.metadata().ok()?;
    meta.is_file().then_some((resolved, meta))
}

fn digest_matches(root: &Path, path: &Path, file: &CatalogFile) -> bool {
    let Some((resolved, _)) = confined_file(root, path) else {
        return false;
    };
    File::open(resolved)
        .and_then(|reader| sha256_reader(reader.take(file.size_bytes.saturating_add(1))))
        .is_ok_and(|digest| digest == file.sha256)
}

fn file_evidence(
    path: &Path,
    file: &CatalogFile,
    reason: &str,
    observed: Option<u64>,
) -> Vec<Evidence> {
    let bytes = |name, value| Evidence::new(name, EvidenceValue::Bytes(value)).ok();
    [
        Some(code("reason", reason)),
        data_path("file_path", path),
        bytes("expected_bytes", file.size_bytes),
        observed.and_then(|size| bytes("observed_bytes", size)),
    ]
    .into_iter()
    .flatten()
    .collect()
}
