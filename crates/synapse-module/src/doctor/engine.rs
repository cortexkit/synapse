//! Where the engine keeps its lock and models, and whether it is running.

use std::{
    ffi::OsString,
    io,
    path::{Path, PathBuf},
};

use synapse_core::{DataRoot, Platform};

use crate::{startup::SYNAPSE_SINGLETON_LEASE_SCOPE, DEFAULT_MODULE_ID};

/// The engine's folders outside its store.
pub(super) struct EngineFolders {
    pub(super) leases: PathBuf,
    pub(super) models: PathBuf,
}

impl EngineFolders {
    /// Resolves the folders by the engine's own rule.
    pub(super) fn resolve(
        platform: Platform,
        mut variable: impl FnMut(&str) -> Option<OsString>,
    ) -> Option<Self> {
        let mut root = |root| synapse_core::resolve_data_root(root, platform, &mut variable).ok();
        Some(Self {
            leases: root(DataRoot::Lease)?,
            models: root(DataRoot::ModelCache)?,
        })
    }

    pub(super) fn from_process(data_home: &Path) -> Option<Self> {
        // Without HOME this asks the operating system for the account's folder.
        let person_home = std::env::home_dir();
        Self::resolve(Platform::current(), |name| {
            std::env::var_os(name).or_else(|| stand_in(name, data_home, person_home.as_deref()))
        })
    }

    /// What is known about the lock that a running engine holds for its lifetime.
    pub(super) fn lock_state(&self) -> LockState {
        let lock = self.leases.join(singleton_lease_file());
        match synapse_native_probe::file_lock::is_locked_exclusively(&lock) {
            Ok(false) => LockState::Free,
            Err(error) if error.kind() == io::ErrorKind::NotFound => LockState::Missing,
            // An unanswered question counts as a running engine: a skipped check
            // does no harm, a false report of damage does.
            Ok(true) | Err(_) => LockState::Held,
        }
    }
}

/// The value a variable has for the engine, when this process doesn't have it:
/// `ck doctor` starts a check with nothing but the XDG homes.
pub(super) fn stand_in(
    name: &str,
    data_home: &Path,
    person_home: Option<&Path>,
) -> Option<OsString> {
    match name {
        "XDG_DATA_HOME" => Some(data_home.into()),
        "HOME" => person_home.map(Into::into),
        // The engine ignores XDG_DATA_HOME on Windows. If it never stored
        // anything in the usual place, the person moved the folder, and then
        // `ck` passed on the real one as the data home.
        "LOCALAPPDATA" => Some(
            person_home
                .map(|home| home.join("AppData").join("Local"))
                .filter(|local| local.join("cortexkit").is_dir())
                .unwrap_or_else(|| data_home.to_path_buf())
                .into(),
        ),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum LockState {
    Free,
    Held,
    /// No engine has created the lock file in this folder.
    Missing,
}

/// The file name that `FileLeaseStore` derives from the engine's lease key. Its
/// own functions only take the lock, and taking it for a moment could make an
/// engine that starts right then give up.
pub(super) fn singleton_lease_file() -> String {
    let identity = format!("{DEFAULT_MODULE_ID}\u{1f}file\u{1f}{SYNAPSE_SINGLETON_LEASE_SCOPE}");
    let hash = identity
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
            (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
        });
    format!("{hash:016x}.lease")
}
