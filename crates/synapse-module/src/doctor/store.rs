use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
    time::Duration,
};

use cortexkit_doctor::{module::CheckError, Evidence, EvidenceValue, Finding, Mode, Severity};
use rusqlite::{config::DbConfig, Connection, OpenFlags};

use super::{
    data_path,
    engine::{EngineFolders, LockState},
    finding,
    models::{self, Install},
};
use crate::{catalog, DEFAULT_MODULE_ID};

pub(super) fn check(
    home: &Path,
    engine: &EngineFolders,
    mode: Mode,
) -> Result<Vec<Finding>, CheckError> {
    let path = PathBuf::from(cortexkit_store_types::sqlite_store_path(
        &home.to_string_lossy(),
        DEFAULT_MODULE_ID,
    ));
    // The Windows runner supplies XDG_DATA_HOME, not LOCALAPPDATA. Use the same
    // suffix as startup but never fall back to a normal or legacy platform home.
    let parent = match path.parent().ok_or(CheckError)?.canonicalize() {
        Ok(parent) => parent,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err(CheckError),
    };
    let resolved_home = home.canonicalize().map_err(|_| CheckError)?;
    if !parent.starts_with(&resolved_home) {
        return Err(CheckError);
    }
    let in_use = || {
        Ok(vec![finding(
            "store.in_use",
            Severity::Info,
            "The Local AI Engine's store is in use, so this check skipped it.",
            data_path("store_path", &path).into_iter().collect(),
        )])
    };
    if engine.lock_state() == LockState::Held {
        return in_use();
    }
    let entry = parent.join(path.file_name().ok_or(CheckError)?);
    let resolved = match entry.canonicalize() {
        Ok(resolved) => resolved,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err(CheckError),
    };
    if !resolved.starts_with(&resolved_home) || !resolved.is_file() {
        return Err(CheckError);
    }
    // On a network file system the engine of another computer could be running
    // on this store without anything to see here.
    if synapse_native_probe::file_lock::is_on_network(&resolved).unwrap_or(true) {
        return in_use();
    }
    // The engine leaves both files behind whenever it stops, because its process
    // ends without closing the store. They hold the newest rows.
    //
    // Asking for the lock and reading the log stand in for the sentence of the
    // doctor contract that a -wal or -shm file means "in use", until
    // cortexkit-doctor has this check itself.
    let log = has_content(&resolved, "-wal")?;
    if log && (engine.lock_state() == LockState::Missing || !has_content(&resolved, "-shm")?)
        || entry != resolved && has_content(&entry, "-wal")?
    {
        // Either an engine with another lock folder wrote this log, or SQLite
        // would have to create a file to read it.
        return in_use();
    }
    let findings = read_store(&resolved, log)
        .and_then(|contents| report(contents, &engine.models, &path, mode));
    // An engine that started meanwhile may have changed rows and files under
    // this check, so neither its findings nor its errors mean anything.
    if engine.lock_state() == LockState::Held {
        return in_use();
    }
    findings
}

fn has_content(store: &Path, suffix: &str) -> Result<bool, CheckError> {
    let mut sidecar = store.as_os_str().to_os_string();
    sidecar.push(suffix);
    match fs::metadata(sidecar) {
        Ok(meta) => Ok(meta.len() > 0),
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(false),
        Err(_) => Err(CheckError),
    }
}

fn header_user_version(path: &Path) -> io::Result<u32> {
    let mut header = [0_u8; 64];
    File::open(path)?.read_exact(&mut header)?;
    if !header.starts_with(b"SQLite format 3\0") {
        return Err(io::Error::from(io::ErrorKind::InvalidData));
    }
    Ok(u32::from_be_bytes(header[60..64].try_into().unwrap()))
}

/// Opens the store without changing a byte on disk. Without a write-ahead log the
/// main file is complete and `immutable` keeps SQLite from creating its helper
/// files. With one, `readonly_shm` makes SQLite read the log and keep the index
/// of it in memory.
fn open_read_only(path: &Path, log: bool) -> Result<Connection, CheckError> {
    // Windows canonical paths carry the `\\?\` verbatim prefix, which no file
    // URL can express; dunce gives the plain drive-letter form when one exists.
    let mut url = url::Url::from_file_path(dunce::simplified(path)).map_err(|_| CheckError)?;
    url.set_query(Some(if log {
        "mode=ro&readonly_shm=1"
    } else {
        "mode=ro&immutable=1"
    }));
    // SQLite rejects file URI authorities by default. A Windows UNC name is
    // instead a path beginning with two slashes, e.g. file:////host/share/db.
    let uri = if url.host_str().is_some() {
        format!("file:////{}", url.as_str().trim_start_matches("file://"))
    } else {
        url.into()
    };
    let conn = Connection::open_with_flags(
        uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
    )
    .map_err(|_| CheckError)?;
    // Never wait for a lock, and never take the exclusive one that SQLite tries
    // when the last connection closes: an engine may be starting.
    conn.busy_timeout(Duration::ZERO).map_err(|_| CheckError)?;
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true)
        .map_err(|_| CheckError)?;
    // Any temporary SQLite tables or sort runs must also stay off disk.
    conn.execute_batch("PRAGMA temp_store=MEMORY; PRAGMA trusted_schema=OFF;")
        .map_err(|_| CheckError)?;
    Ok(conn)
}

struct Contents {
    schema_version: u32,
    header_version: u32,
    installs: Vec<Install>,
}

/// Reads everything the check needs and closes the store before any model file
/// is looked at, which can take minutes.
fn read_store(path: &Path, log: bool) -> Result<Contents, CheckError> {
    let header_version = header_user_version(path).map_err(|_| CheckError)?;
    let conn = open_read_only(path, log)?;
    // SynapseStore::open checks the CortexKit migration ledger for its
    // `synapse_module` namespace; it does not use SQLite's user_version.
    let schema_version = if table_exists(&conn, "cortexkit_schema_version")? {
        conn.query_row(
            "SELECT COALESCE(MAX(version), 0) FROM cortexkit_schema_version WHERE namespace = 'synapse_module'",
            [],
            |row| row.get::<_, u32>(0),
        )
        .map_err(|_| CheckError)?
    } else {
        0
    };
    let installs = if schema_version <= synapse_store::newest_schema_version()
        && table_exists(&conn, "catalog_installs")?
    {
        models::read_installs(&conn).map_err(|_| CheckError)?
    } else {
        Vec::new()
    };
    Ok(Contents {
        schema_version,
        header_version,
        installs,
    })
}

fn report(
    contents: Contents,
    models: &Path,
    path: &Path,
    mode: Mode,
) -> Result<Vec<Finding>, CheckError> {
    let max = synapse_store::newest_schema_version();
    if contents.schema_version > max {
        return Ok(vec![finding(
            "store.newer_than_program",
            Severity::Error,
            "The Local AI Engine's store was upgraded by a newer version, so this version won't start on it. Run `ck upgrade` to install the newest release.",
            data_path("store_path", path)
                .into_iter()
                .chain([
                    version("store_version", contents.schema_version),
                    version("supported_version", max),
                    version("sqlite_user_version", contents.header_version),
                ])
                .collect(),
        )]);
    }
    let catalog = catalog::compiled_catalog().map_err(|_| CheckError)?;
    Ok(models::check(&contents.installs, models, catalog, mode))
}

fn table_exists(conn: &Connection, table: &str) -> Result<bool, CheckError> {
    conn.query_row(
        "SELECT EXISTS(SELECT 1 FROM sqlite_schema WHERE type = 'table' AND name = ?1)",
        [table],
        |row| row.get(0),
    )
    .map_err(|_| CheckError)
}

fn version(name: &str, version: u32) -> Evidence {
    Evidence::new(name, EvidenceValue::Version(version.to_string())).expect("valid numeric version")
}
