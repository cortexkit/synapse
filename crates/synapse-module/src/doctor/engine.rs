//! Where the engine keeps its models.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use synapse_core::{DataRoot, Platform};

pub(super) fn models_from_process(data_home: &Path) -> Option<PathBuf> {
    // Without HOME this asks the operating system for the account's folder.
    let person_home = std::env::home_dir();
    synapse_core::resolve_data_root(DataRoot::ModelCache, Platform::current(), |name| {
        std::env::var_os(name).or_else(|| stand_in(name, data_home, person_home.as_deref()))
    })
    .ok()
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
