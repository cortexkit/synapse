use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
};

use cortexkit_doctor::{module::CheckError, Evidence, EvidenceValue, Finding, Mode, Severity};
use rusqlite::{Connection, OpenFlags};

use super::{data_path, finding, models};
use crate::{catalog, DEFAULT_MODULE_ID};

pub(super) fn check(home: &Path, mode: Mode) -> Result<Vec<Finding>, CheckError> {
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
    if has_wal_files(&path)? {
        return in_use();
    }
    let resolved = match path.canonicalize() {
        Ok(resolved) => resolved,
        Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(_) => return Err(CheckError),
    };
    if !resolved.starts_with(&resolved_home) || !resolved.is_file() {
        return Err(CheckError);
    }
    let has_sidecar = || -> Result<bool, CheckError> {
        Ok(has_wal_files(&path)? || (path != resolved && has_wal_files(&resolved)?))
    };
    if has_sidecar()? {
        return in_use();
    }
    let header_version = header_user_version(&resolved).map_err(|_| CheckError)?;
    if has_sidecar()? {
        return in_use();
    }
    let conn = open_immutable(&resolved)?;
    let findings = check_contents(&conn, &resolved_home, &path, header_version, mode);
    // Discard the immutable snapshot if the module started writing while we
    // checked it. Immutable SQLite never joins the live WAL or creates sidecars.
    if has_sidecar()? {
        return in_use();
    }
    findings
}

fn has_wal_files(path: &Path) -> Result<bool, CheckError> {
    for suffix in ["-wal", "-shm"] {
        let mut sidecar = path.as_os_str().to_os_string();
        sidecar.push(suffix);
        match fs::symlink_metadata(sidecar) {
            Ok(_) => return Ok(true),
            Err(error) if error.kind() == io::ErrorKind::NotFound => {}
            Err(_) => return Err(CheckError),
        }
    }
    Ok(false)
}

fn header_user_version(path: &Path) -> io::Result<u32> {
    let mut header = [0_u8; 64];
    File::open(path)?.read_exact(&mut header)?;
    if !header.starts_with(b"SQLite format 3\0") {
        return Err(io::Error::from(io::ErrorKind::InvalidData));
    }
    Ok(u32::from_be_bytes(header[60..64].try_into().unwrap()))
}

fn open_immutable(path: &Path) -> Result<Connection, CheckError> {
    // Windows canonical paths carry the `\\?\` verbatim prefix, which no file
    // URL can express; dunce gives the plain drive-letter form when one exists.
    let mut url = url::Url::from_file_path(dunce::simplified(path)).map_err(|_| CheckError)?;
    url.set_query(Some("mode=ro&immutable=1"));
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
    // Any temporary SQLite tables or sort runs must also stay off disk.
    conn.execute_batch("PRAGMA temp_store=MEMORY; PRAGMA trusted_schema=OFF;")
        .map_err(|_| CheckError)?;
    Ok(conn)
}

fn check_contents(
    conn: &Connection,
    home: &Path,
    path: &Path,
    header_version: u32,
    mode: Mode,
) -> Result<Vec<Finding>, CheckError> {
    let max = synapse_store::newest_schema_version();
    // SynapseStore::open checks the CortexKit migration ledger for its
    // `synapse_module` namespace; it does not use SQLite's user_version.
    let recorded = if table_exists(conn, "cortexkit_schema_version")? {
        conn.query_row(
            "SELECT COALESCE(MAX(version), 0) FROM cortexkit_schema_version WHERE namespace = 'synapse_module'",
            [],
            |row| row.get::<_, u32>(0),
        )
        .map_err(|_| CheckError)?
    } else {
        0
    };
    if recorded > max {
        return Ok(vec![finding(
            "store.newer_than_program",
            Severity::Error,
            "The Local AI Engine's store was upgraded by a newer version, so this version won't start on it. Run `ck upgrade` to install the newest release.",
            data_path("store_path", path)
                .into_iter()
                .chain([
                    version("store_version", recorded),
                    version("supported_version", max),
                    version("sqlite_user_version", header_version),
                ])
                .collect(),
        )]);
    }
    if table_exists(conn, "catalog_installs")? {
        let catalog = catalog::compiled_catalog().map_err(|_| CheckError)?;
        models::check(conn, home, catalog, mode)
    } else {
        Ok(Vec::new())
    }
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
