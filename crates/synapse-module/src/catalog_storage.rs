//! Refusals for a full disk and for model files that can't be read, and the
//! last step of a conversion, which writes a file of the size of a model.

use super::*;
use synapse_core::{is_storage_full, OwnedCacheFile, CONVERSION_TEMP_PREFIX};

/// The disk is full. The refusal has the same name wherever a model file is
/// written, whether for a download or for the conversion at first use, because
/// the cure is the same and none of the files is at fault.
pub(crate) fn storage_full_error(
    file: Option<&str>,
    message: impl Into<String>,
) -> WireOperationError {
    catalog_wire_error(
        "download_failed",
        json!({"file":file.unwrap_or(""),"reason":"storage_full","http_status":null}),
        message,
    )
}

/// Refuses a download that can't fit. `needed` is what is still missing. A
/// drive that doesn't tell its free space is no reason to refuse.
pub(crate) fn ensure_space(
    folder: &Path,
    needed: u64,
    model: causes::Model,
) -> Result<(), WireOperationError> {
    if needed == 0 || fs::create_dir_all(folder).is_err() {
        return Ok(());
    }
    match synapse_core::available_space(folder) {
        Ok(free) if free < needed => {
            let mut error = storage_full_error(
                None,
                format!(
                    "the download needs {} more, but the disk with the models folder {} has only \
                     {} free; free some space and download the model again",
                    readable_bytes(needed),
                    folder.display(),
                    readable_bytes(free)
                ),
            );
            if let Some(details) = &mut error.details {
                details["needed_bytes"] = json!(needed);
                details["free_bytes"] = json!(free);
            }
            Err(error.because(causes::not_started(causes::no_room_for_model(
                model,
                Some(free),
                Some(needed),
            ))))
        }
        _ => Ok(()),
    }
}

/// Free space for new models. The folder itself appears with the first download.
pub(crate) fn free_space(folder: &Path) -> Option<u64> {
    let existing = folder.ancestors().find(|folder| folder.is_dir())?;
    synapse_core::available_space(existing).ok()
}

/// Decimal units, as `ck synapse models list` shows them.
fn readable_bytes(bytes: u64) -> String {
    match bytes {
        0..1_000_000 => format!("{} KB", bytes.div_ceil(1000)),
        1_000_000..1_000_000_000 => format!("{:.1} MB", bytes as f64 / 1e6),
        _ => format!("{:.1} GB", bytes as f64 / 1e9),
    }
}

/// Hashes a whole model file. `None` means there is no file. An error means
/// that nothing is known about the file: it could not be read, or it changed
/// while it was read. Only a returned hash may ever condemn a file.
pub(crate) fn settled_file_digest<E: std::fmt::Display>(
    path: &Path,
    hash: impl FnOnce(&Path) -> Result<String, E>,
) -> Result<Option<String>, WireOperationError> {
    let state = || {
        let metadata = fs::metadata(path)?;
        Ok::<_, std::io::Error>((
            catalog_file_stamp(path),
            metadata.len(),
            metadata.modified().ok(),
        ))
    };
    let unreadable = |cause: String| {
        transient_model_load_error(format!(
            "the model file {} could not be read completely ({cause}); try again, and if it \
             happens again, check the disk",
            path.display()
        ))
    };
    let before = match state() {
        Ok(before) => before,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(unreadable(error.to_string())),
    };
    let digest = hash(path).map_err(|error| unreadable(error.to_string()))?;
    match state() {
        Ok(after) if after == before => Ok(Some(digest)),
        Ok(_) => Err(unreadable("it changed meanwhile".into())),
        Err(error) => Err(unreadable(error.to_string())),
    }
}

pub(crate) fn hash_model_file(path: &Path) -> std::io::Result<String> {
    fs::File::open(path).and_then(sha256_reader)
}

/// Puts a package that is converted on this computer into the model cache.
/// `write` puts the package into the file it is given and returns the SHA-256
/// of what it wrote. The file is then moved into the cache, so the conversion
/// needs the package's size only once, and it is deleted if anything fails.
pub(crate) fn publish_converted_package(
    cache: &ModelCache,
    digest: &str,
    source: &Path,
    write: impl FnOnce(&Path) -> Result<String, WireOperationError>,
) -> Result<(), WireOperationError> {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let temporary = cache.root().join(format!(
        "{CONVERSION_TEMP_PREFIX}{}-{}.safetensors",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let published = write(&temporary).and_then(|actual| {
        if actual != digest.trim_start_matches("sha256:") {
            return Err(artifact_invalid_error(format!(
                "the converted model has SHA-256 {actual}, but {digest} is expected"
            )));
        }
        // The bytes must be on the disk before the file gets its final name.
        // Windows can only sync a file that is open for writing.
        fs::OpenOptions::new()
            .write(true)
            .open(&temporary)
            .and_then(|file| file.sync_all())
            .map_err(|error| conversion_write_error(&error))?;
        cache
            .ingest_owned(OwnedCacheFile {
                path: &temporary,
                digest,
                source_url: local_file_url(source),
                format: "safetensors".into(),
            })
            .map(|_| ())
            .map_err(model_cache_load_error)
    });
    if published.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    published
}

/// The refusal for a converted package whose files could not be written or read.
pub(crate) fn conversion_write_error(error: &std::io::Error) -> WireOperationError {
    if is_storage_full(error) {
        return storage_full_error(
            None,
            "the disk is full, so the model could not be prepared for this computer; free some \
             space and try again",
        );
    }
    transient_model_load_error(format!(
        "the model could not be prepared for this computer because writing or reading its files \
         failed ({error}); try again"
    ))
}

pub(crate) fn conversion_write_error_for_model(
    error: &std::io::Error,
    model: causes::Model,
) -> WireOperationError {
    let wire = conversion_write_error(error);
    if is_storage_full(error) {
        wire.because(causes::no_room_for_model(model, None, None))
    } else {
        wire
    }
}

#[cfg(test)]
#[path = "catalog_storage_tests.rs"]
mod tests;
