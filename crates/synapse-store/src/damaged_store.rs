//! Detects damage before migrations and keeps the original files for a week.

use std::{
    ffi::OsString,
    fs, io,
    path::{Path, PathBuf},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use cortexkit_store::{
    acquire_store_lease, sqlite_error_is_damaged, SqliteOpenOptions, StoreError,
};
use cortexkit_store_types::{StorageBackend, StorageDescriptor};
use rusqlite::{config::DbConfig, Connection, OpenFlags};

use crate::{newest_schema_version, sqlite_integer::sql_i64, SynapseStore, SynapseStoreError};

const RETENTION: Duration = Duration::from_secs(7 * 24 * 60 * 60);

pub(crate) struct KeptStore {
    directory: PathBuf,
    filename: OsString,
}

impl KeptStore {
    fn marker(&self) -> PathBuf {
        self.directory.join("find-models")
    }

    fn database(&self) -> PathBuf {
        self.directory.join(&self.filename)
    }

    pub(crate) fn needs_seed(&self) -> bool {
        fs::symlink_metadata(&self.directory).is_ok_and(|m| m.is_dir())
            && fs::symlink_metadata(self.marker()).is_ok_and(|m| m.is_file())
            && fs::symlink_metadata(self.database()).is_ok_and(|m| m.is_file())
    }

    fn time(&self) -> io::Result<Option<SystemTime>> {
        match fs::symlink_metadata(&self.directory) {
            Ok(metadata) if metadata.is_dir() => metadata.modified().map(Some),
            Ok(_) => Err(io::Error::other("damaged-store is not a directory")),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error),
        }
    }
}

/// Returns SQLite's first integrity problem, or `None` when the check is clean.
pub fn quick_check(conn: &Connection) -> rusqlite::Result<Option<String>> {
    let answer: String = conn.query_row("PRAGMA quick_check(1)", [], |row| row.get(0))?;
    Ok((answer != "ok").then_some(answer))
}

pub(crate) fn preflight(
    descriptor: &StorageDescriptor,
) -> Result<Option<KeptStore>, SynapseStoreError> {
    let StorageBackend::Sqlite { path } = &descriptor.backend else {
        return Ok(None);
    };
    // SQLite resolves memory databases and URIs itself. Only ordinary paths
    // name the database and its journal and log files directly.
    if path.is_empty() || path == ":memory:" || path.starts_with("file:") {
        return Ok(None);
    }
    let path = Path::new(path);
    let Some(filename) = path.file_name() else {
        return Ok(None);
    };
    let kept = KeptStore {
        directory: path.with_file_name("damaged-store"),
        filename: filename.to_owned(),
    };
    let _lease = acquire_store_lease(descriptor)?;
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_file() => {
            if let Some(reason) = inspect(path, descriptor)? {
                replace_files(path, &kept).map_err(replacement_error)?;
                tracing::warn!(target: "maintenance", path = %kept.database().display(),
                    error = %reason, "kept the damaged database and will start with a fresh one");
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound && kept.needs_seed() => {
            // The previous start moved the main file but may not have moved its
            // log yet. Finish moving the old log before SQLite creates a new file.
            move_sidecars(path, &kept).map_err(replacement_error)?;
        }
        _ => {} // Let the normal open handle other file types and read failures.
    }
    Ok(Some(kept))
}

fn inspect(
    path: &Path,
    descriptor: &StorageDescriptor,
) -> Result<Option<String>, SynapseStoreError> {
    fn read(path: &Path) -> rusqlite::Result<Connection> {
        let conn = Connection::open_with_flags(path, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true)?;
        conn.busy_timeout(SqliteOpenOptions::default().busy_timeout)?;
        Ok(conn)
    }
    let conn = match read(path) {
        Ok(conn) => conn,
        Err(error) if sqlite_error_is_damaged(&error) => return Ok(Some(error.to_string())),
        Err(_) => return Ok(None),
    };
    let reason = match quick_check(&conn) {
        Ok(None) => return Ok(None),
        Ok(Some(reason)) => reason,
        Err(error) if sqlite_error_is_damaged(&error) => error.to_string(),
        Err(_) => return Ok(None),
    };
    // Damage elsewhere should not override a readable owner or schema refusal.
    if let Ok((module, namespace)) = conn.query_row(
        "SELECT module_id, storage_namespace FROM cortexkit_owner WHERE id = 1",
        [],
        |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)),
    ) {
        if module != descriptor.module_id || namespace != descriptor.storage_namespace {
            return Err(StoreError::OwnershipMismatch {
                recorded_module_id: module,
                recorded_storage_namespace: namespace,
                requested_module_id: descriptor.module_id.clone(),
                requested_storage_namespace: descriptor.storage_namespace.clone(),
            }
            .into());
        }
    }
    if let Ok(recorded) = conn.query_row(
        "SELECT MAX(version) FROM cortexkit_schema_version WHERE namespace = 'synapse_module'",
        [],
        |r| r.get::<_, u32>(0),
    ) {
        let chain_max = newest_schema_version();
        if recorded > chain_max {
            return Err(SynapseStoreError::SchemaAheadOfBinary {
                recorded,
                chain_max,
            });
        }
    }
    Ok(Some(reason))
}

fn replacement_error(error: io::Error) -> SynapseStoreError {
    SynapseStoreError::ReplaceDamaged(error.to_string())
}

fn replace_files(path: &Path, kept: &KeptStore) -> io::Result<()> {
    remove_directory_if_present(&kept.directory)?;
    cortexkit_lease::create_private_dir(&kept.directory)?;
    fs::File::create(kept.marker())?;
    fs::rename(path, kept.database())?;
    move_sidecars(path, kept)
}

fn sidecar(path: &Path, suffix: &str) -> PathBuf {
    let mut name = path.as_os_str().to_owned();
    name.push(suffix);
    name.into()
}

fn move_sidecars(path: &Path, kept: &KeptStore) -> io::Result<()> {
    let wal = sidecar(path, "-wal");
    let kept_wal = sidecar(&kept.database(), "-wal");
    if kept_wal.try_exists()? {
        remove_if_present(&wal)?;
    } else {
        match fs::rename(&wal, kept_wal) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(error) => return Err(error),
        }
    }
    remove_if_present(&sidecar(path, "-shm"))?;
    remove_if_present(&sidecar(path, "-journal"))
}

fn remove_directory_if_present(path: &Path) -> io::Result<()> {
    match fs::symlink_metadata(path) {
        Ok(metadata) if metadata.is_dir() => fs::remove_dir_all(path),
        Ok(_) => Err(io::Error::other("damaged-store is not a directory")),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error),
    }
}

fn remove_if_present(path: &Path) -> io::Result<()> {
    match fs::remove_file(path) {
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(()),
        result => result,
    }
}

impl SynapseStore {
    pub(crate) fn seed_replacement_generations(&self) -> Result<(), StoreError> {
        if self.needs_model_rediscovery() {
            let seconds = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs();
            self.store.with_conn_fenced(|tx| {
                let seconds = sql_i64(seconds)?;
                // A failed start can leave the marker beside an already new
                // database. In that case don't rewind counters it has used.
                tx.execute("UPDATE module_meta SET module_generation = MAX(module_generation, ?1) WHERE id = 0", [seconds])?;
                tx.execute("UPDATE models_changed_state SET generation = MAX(generation, ?1) WHERE id = 0", [seconds])?;
                tx.execute("UPDATE findings_state SET findings_generation = MAX(findings_generation, ?1) WHERE id = 0", [seconds])?;
                Ok(())
            })?;
        }
        Ok(())
    }

    /// Runs on the read pool; an integrity answer other than `ok` is damage too.
    pub fn check_integrity(&self) -> Result<(), StoreError> {
        match self.store.with_read(quick_check)? {
            None => Ok(()),
            Some(problem) => Err(StoreError::Damaged(problem)),
        }
    }

    /// Whether a replacement still needs to rediscover complete cached models.
    pub fn needs_model_rediscovery(&self) -> bool {
        self.kept_store.as_ref().is_some_and(KeptStore::needs_seed)
    }

    /// Call after starting the regular download jobs for the complete models.
    pub fn finish_model_rediscovery(&self) -> io::Result<()> {
        if let Some(kept) = &self.kept_store {
            remove_if_present(&kept.marker())?;
        }
        Ok(())
    }

    /// Time of the retained damaged store, for diagnostics findings.
    pub fn replacement_time(&self) -> io::Result<Option<SystemTime>> {
        self.kept_store
            .as_ref()
            .map(KeptStore::time)
            .transpose()
            .map(Option::flatten)
    }

    /// Removes the retained store when its seven days are up.
    pub fn prune_replaced_store(&self, now: SystemTime) -> io::Result<bool> {
        let Some(kept) = &self.kept_store else {
            return Ok(false);
        };
        let expired = kept
            .time()?
            .is_some_and(|time| now.duration_since(time).is_ok_and(|age| age >= RETENTION));
        if expired {
            remove_directory_if_present(&kept.directory)?;
        }
        Ok(expired)
    }
}

#[cfg(test)]
mod tests;
