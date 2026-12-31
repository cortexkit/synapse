//! Reference hardware coverage for display only. Serving still uses the on-device self-check.

use std::{
    collections::{HashMap, HashSet},
    env::consts::{ARCH, OS},
    sync::OnceLock,
};

use serde_json::Value;
use synapse_parity::inventory::MachineRegistry;

const MACHINES_JSON: &str = include_str!("../../../bench/parity/machines.json");

pub(super) fn current_os_arch() -> &'static str {
    match (OS, ARCH) {
        ("linux", "x86_64") => "linux-x64",
        ("linux", "aarch64") => "linux-arm64",
        ("windows", "x86_64") => "windows-x64",
        ("windows", "aarch64") => "windows-arm64",
        ("macos", "aarch64") => "darwin-arm64",
        _ => "unsupported",
    }
}

type RegistryIndex = HashMap<String, HashSet<String>>;

pub(super) struct CertifiedLanes(Option<&'static HashSet<String>>);

impl CertifiedLanes {
    pub(super) fn for_os_arch(os_arch: &str) -> Self {
        static REGISTRY: OnceLock<RegistryIndex> = OnceLock::new();
        let registry = REGISTRY.get_or_init(|| {
            let machines: MachineRegistry =
                serde_json::from_str(MACHINES_JSON).expect("embedded machines.json is valid");
            let mut index = RegistryIndex::new();
            for row in machines.rows.into_values() {
                index.entry(row.os_arch).or_default().insert(row.lane);
            }
            index
        });
        Self(registry.get(os_arch))
    }

    fn contains(&self, engine: &str) -> bool {
        self.0.is_some_and(|lanes| lanes.contains(engine))
    }

    pub(super) fn project(&self, engine: &str, row: &mut Value) {
        // The processor engine is verified by the portable release build,
        // not an entry in the graphics hardware registry.
        if engine != crate::cpu_host::ENGINE && !self.contains(engine) {
            row["experimental"] = Value::Bool(true);
        }
    }
}

pub(super) fn is_certified(engine: &str, os_arch: &str) -> bool {
    CertifiedLanes::for_os_arch(os_arch).contains(engine)
}

#[cfg(all(test, not(target_os = "macos")))]
mod samples;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_certification_matches_embedded_reference_rows() {
        for (engine, os_arch, certified) in [
            ("owned-vulkan", "windows-arm64", false),
            ("owned-vulkan", "windows-x64", true),
            ("owned-vulkan", "linux-x64", true),
            ("owned-vulkan", "linux-arm64", false),
            ("owned-cuda", "linux-arm64", false),
            ("owned-cuda", "linux-x64", true),
            ("owned-metal", "darwin-arm64", true),
            ("ane-direct-worker", "darwin-arm64", true),
            ("owned-metal", "linux-x64", false),
            ("unknown-engine", "linux-x64", false),
        ] {
            assert_eq!(
                is_certified(engine, os_arch),
                certified,
                "{engine} on {os_arch}"
            );
        }
    }
}
