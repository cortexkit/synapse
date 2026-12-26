use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{self, Read},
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

/// The reason given for a file about whose content nothing is known.
const UNREADABLE: &str = "file_unreadable";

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
    check_with(installs, root, catalog, mode, open_file)
}

fn open_file(path: &Path) -> io::Result<File> {
    File::open(path)
}

pub(super) fn check_with<R: Read>(
    installs: &[Install],
    root: &Path,
    catalog: &Catalog,
    mode: Mode,
    open: impl Fn(&Path) -> io::Result<R>,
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

        let mut unreadable = None;
        let mut report =
            |reason: &'static str, path: &Path, file: &CatalogFile, size: Option<u64>| {
                let found = if reason == UNREADABLE {
                    &mut unreadable
                } else {
                    &mut problem
                };
                found.get_or_insert_with(|| file_evidence(path, file, reason, size));
            };
        let mut to_hash = Vec::new();
        for (path, file) in files {
            match check_file_size(root, &path, file) {
                Ok(()) if mode == Mode::Full => to_hash.push((path, file)),
                Ok(()) => {}
                Err((reason, size)) => report(reason, &path, file, size),
            }
        }
        // Prefer the same finding and evidence as the quick check if both a
        // missing file and a digest mismatch would trigger one repair command.
        for (path, file) in to_hash {
            let fault = *hashes
                .entry(path.clone())
                .or_insert_with(|| content_fault(root, &path, file, &open));
            if let Some(reason) = fault {
                report(reason, &path, file, None);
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
        if let Some(evidence) = unreadable {
            findings.push(finding(
                &format!("models.files_unreadable.{}", model.id),
                Severity::Error,
                format!(
                    "Some files of the model {} can't be read. They may be intact. Check that your user account may read them and that the disk works, then check again.",
                    model.id
                ),
                evidence,
            ));
        }
    }
    findings
}

/// The reason why the file can't be the pinned one, with its size if known.
fn check_file_size(
    root: &Path,
    path: &Path,
    file: &CatalogFile,
) -> Result<(), (&'static str, Option<u64>)> {
    match confined_file(root, path) {
        Ok(Some((_, meta))) if meta.len() == file.size_bytes => Ok(()),
        Ok(Some((_, meta))) => Err(("size_mismatch", Some(meta.len()))),
        Ok(None) => Err(("file_missing", None)),
        Err(_) => Err((UNREADABLE, None)),
    }
}

/// `None` if there is no such file inside the models folder. An error means that
/// the system didn't let this check look.
fn confined_file(root: &Path, path: &Path) -> io::Result<Option<(PathBuf, fs::Metadata)>> {
    let resolved = match path.canonicalize() {
        Ok(resolved) => resolved,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    if !resolved.starts_with(root) {
        return Ok(None);
    }
    let meta = resolved.metadata()?;
    Ok(meta.is_file().then_some((resolved, meta)))
}

/// Compares the content with its checksum. Only a file that was read to its end
/// has a wrong one.
fn content_fault<R: Read>(
    root: &Path,
    path: &Path,
    file: &CatalogFile,
    open: impl Fn(&Path) -> io::Result<R>,
) -> Option<&'static str> {
    let resolved = match confined_file(root, path) {
        Ok(Some((resolved, _))) => resolved,
        Ok(None) => return Some("file_missing"),
        Err(_) => return Some(UNREADABLE),
    };
    let digest = open(&resolved)
        .and_then(|reader| sha256_reader(reader.take(file.size_bytes.saturating_add(1))));
    match digest {
        Ok(digest) if digest == file.sha256 => None,
        Ok(_) => Some("digest_mismatch"),
        Err(_) => Some(UNREADABLE),
    }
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
