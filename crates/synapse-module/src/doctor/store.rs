use std::{
    fs::File,
    io::{self, Read},
    path::{Path, PathBuf},
};

use cortexkit_doctor::{
    module::CheckError,
    store::{Store, READ_PRAGMAS},
    Evidence, EvidenceValue, Finding, Mode, Severity,
};
use rusqlite::{config::DbConfig, Connection, OpenFlags};

use super::{
    data_path, finding,
    models::{self, Install},
};
use crate::{catalog, DEFAULT_MODULE_ID};

pub(super) fn check(home: &Path, models: &Path, mode: Mode) -> Result<Vec<Finding>, CheckError> {
    // The Windows runner supplies XDG_DATA_HOME, not LOCALAPPDATA. Use the same
    // suffix as startup but never fall back to a normal or legacy platform home.
    let path = PathBuf::from(cortexkit_store_types::sqlite_store_path(
        &home.to_string_lossy(),
        DEFAULT_MODULE_ID,
    ));
    // A linked folder must not redirect this check outside the runner's home.
    let parent = match path.parent().ok_or(CheckError)?.canonicalize() {
        Ok(parent) => parent,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err(CheckError),
    };
    let resolved_home = home.canonicalize().map_err(|_| CheckError)?;
    if !parent.starts_with(&resolved_home) {
        return Err(CheckError);
    }
    let entry = parent.join(path.file_name().ok_or(CheckError)?);
    match Store::new(&entry).read(|uri| read_store(&entry, uri)) {
        Ok(None) => Ok(Vec::new()),
        Ok(Some(contents)) => report(contents?, models, &path, mode),
        Err(not_read) => Ok(vec![not_read.finding()]),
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

struct Contents {
    schema_version: u32,
    header_version: u32,
    installs: Vec<Install>,
}

/// Reads everything the check needs and closes the store before any model file
/// is looked at, which can take minutes.
fn read_store(path: &Path, uri: &str) -> Result<Contents, CheckError> {
    let header_version = header_user_version(path).map_err(|_| CheckError)?;
    let conn = Connection::open_with_flags(
        uri,
        OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI,
    )
    .map_err(|_| CheckError)?;
    conn.set_db_config(DbConfig::SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, true)
        .map_err(|_| CheckError)?;
    conn.execute_batch(READ_PRAGMAS).map_err(|_| CheckError)?;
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
