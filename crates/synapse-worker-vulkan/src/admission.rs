use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use synapse_parity::manifest::{Lane, Manifest, Operation, Profile};
use synapse_parity::vulkan::{vulkan_floors, FLOOR_SEQUENCES};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Required {
    pub min_storage_buffer_range: u64,
    pub min_device_local_bytes: u64,
}

/// What a GPU needs to serve the model named by `slug`.
pub fn requirements(manifest: &Manifest, slug: &str) -> Result<Required, String> {
    floors(manifest, |profile| profile.model == slug)?
        .into_iter()
        .reduce(|a, b| Required {
            min_storage_buffer_range: a.min_storage_buffer_range.max(b.min_storage_buffer_range),
            min_device_local_bytes: a.min_device_local_bytes.max(b.min_device_local_bytes),
        })
        .ok_or_else(|| "model_unsupported".into())
}

/// What the search models of the catalog need.
#[derive(Clone, Copy, Debug)]
pub struct SearchRequirements {
    /// The model that needs the least memory. A GPU with this much makes the
    /// backend usable.
    pub smallest: Required,
    /// Enough for every search model.
    pub all: Required,
}

/// Speech models are left out: their needs are several times larger, and each
/// speech lane is checked against its own.
pub fn search_requirements(manifest: &Manifest) -> Result<SearchRequirements, String> {
    let floors = floors(manifest, |profile| {
        manifest.models[&profile.model].operation != Operation::Transcribe
    })?;
    let smallest = floors
        .iter()
        .copied()
        .min_by_key(|floor| floor.min_device_local_bytes)
        .ok_or("model_unsupported")?;
    let largest = |need: fn(&Required) -> u64| floors.iter().map(need).max().unwrap_or(0);
    Ok(SearchRequirements {
        smallest,
        all: Required {
            min_storage_buffer_range: largest(|floor| floor.min_storage_buffer_range),
            min_device_local_bytes: largest(|floor| floor.min_device_local_bytes),
        },
    })
}

/// What each model needs that this worker can load, by the model's name.
pub fn model_requirements(manifest: &Manifest) -> Result<BTreeMap<String, Required>, String> {
    let models = manifest
        .profiles
        .values()
        .filter(|profile| profile.lane == Lane::OwnedVulkan)
        .map(|profile| {
            requirements(manifest, &profile.model).map(|required| (profile.model.clone(), required))
        })
        .collect::<Result<BTreeMap<_, _>, String>>()?;
    // The manifest has no floor for Qwen3-ASR. Its LOAD asks for the longest
    // recording that it accepts, so that's what the GPU must have room for.
    #[cfg(feature = "vulkan")]
    let models = {
        let mut models = models;
        models.insert(
            "qwen3-asr-1.7b".into(),
            crate::runtime::asr::requirements(crate::asr::request::MAX_DURATION_MS),
        );
        models
    };
    Ok(models)
}

fn floors(manifest: &Manifest, wanted: impl Fn(&Profile) -> bool) -> Result<Vec<Required>, String> {
    let mut found = Vec::new();
    for profile in manifest
        .profiles
        .values()
        .filter(|p| p.lane == Lane::OwnedVulkan && wanted(p))
    {
        let model = &manifest.models[&profile.model];
        let floors = if model.operation == Operation::Transcribe {
            crate::transcribe::floors(
                model,
                crate::transcribe::maximum(profile).map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?
        } else {
            let floors = vulkan_floors(
                model,
                profile.storage_dtype,
                &profile.fp32_tensors,
                u64::from(manifest.admission.max_context_tokens),
                FLOOR_SEQUENCES,
                u64::from(
                    profile
                        .vulkan_sub_batch_max_tokens
                        .ok_or("model_unsupported")?,
                ),
            )
            .map_err(|e| e.to_string())?;
            Required {
                min_storage_buffer_range: floors.min_storage_buffer_range,
                min_device_local_bytes: floors.min_device_local_bytes,
            }
        };
        if Some(floors.min_storage_buffer_range) != profile.vulkan_min_storage_buffer_range
            || Some(floors.min_device_local_bytes) != profile.vulkan_min_device_local_bytes
        {
            return Err("manifest_mismatch".into());
        }
        found.push(floors);
    }
    Ok(found)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Adapter {
    pub index: usize,
    pub discrete: bool,
    pub cpu: bool,
    pub vendor: u32,
    pub api_major: u32,
    pub api_minor: u32,
    pub shader_float16: bool,
    pub storage_buffer16_bit_access: bool,
    /// The smallest subgroup that a compute shader may run with, 0 if unknown.
    pub min_subgroup_size: u32,
    pub subgroup_arithmetic: bool,
    pub subgroup_compute_stage: bool,
    pub max_storage_buffer_range: u64,
    pub device_local_heaps: Vec<u64>,
    pub cooperative_matrix: bool,
    pub device_name: String,
    /// The driver release. The module repeats self-checks when it changes.
    pub driver_version: String,
}

impl Adapter {
    pub fn check(&self, required: Required) -> Result<(), String> {
        if self.cpu {
            return Err("vulkan_software_device".into());
        }
        if ![0x1002, 0x10de].contains(&self.vendor) {
            return Err("vulkan_unsupported_vendor".into());
        }
        if (self.api_major, self.api_minor) < (1, 2) {
            return Err("vulkan_api_too_old".into());
        }
        for (name, present) in [
            ("shaderFloat16", self.shader_float16),
            ("storageBuffer16BitAccess", self.storage_buffer16_bit_access),
            ("subgroupArithmetic", self.subgroup_arithmetic),
            ("subgroupComputeStage", self.subgroup_compute_stage),
        ] {
            if !present {
                return Err(format!("vulkan_missing_feature:{name}"));
            }
        }
        if self.max_storage_buffer_range < required.min_storage_buffer_range
            || self.device_local_heaps.iter().copied().max().unwrap_or(0)
                < required.min_device_local_bytes
        {
            return Err("vulkan_insufficient_memory".into());
        }
        Ok(())
    }

    pub fn use_cooperative(&self) -> bool {
        (self.api_major, self.api_minor) >= (1, 3) && self.cooperative_matrix
    }
}

pub fn select(mut devices: Vec<Adapter>, required: Required) -> Result<Adapter, String> {
    devices.sort_by_key(|d| (!d.discrete, d.index));
    let mut first = None;
    for device in devices {
        match device.check(required) {
            Ok(()) => return Ok(device),
            Err(code) => {
                first.get_or_insert(code);
            }
        }
    }
    Err(first.unwrap_or_else(|| "vulkan_no_device".into()))
}

#[derive(Debug, Serialize)]
pub struct Probe {
    pub status: &'static str,
    pub code: Option<String>,
    pub required: Required,
    pub observed: Option<Adapter>,
    /// The same question for each model by itself; empty if only one was asked about.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub models: BTreeMap<String, ModelProbe>,
}

/// The GPU that LOAD would choose for one model. If none fits, `code` is the
/// reason and `observed` the GPU that LOAD looks at first.
#[derive(Debug, Serialize)]
pub struct ModelProbe {
    pub code: Option<String>,
    pub required: Required,
    pub observed: Option<ModelAdapter>,
}

/// The fields of [`Adapter`] that the module reads for a single model.
#[derive(Debug, Serialize)]
pub struct ModelAdapter {
    pub device_name: String,
    pub driver_version: String,
    /// Only the largest heap: a model lies in one.
    pub device_local_heaps: Vec<u64>,
    pub max_storage_buffer_range: u64,
}

impl From<Adapter> for ModelAdapter {
    fn from(adapter: Adapter) -> Self {
        Self {
            device_name: adapter.device_name,
            driver_version: adapter.driver_version,
            device_local_heaps: adapter
                .device_local_heaps
                .into_iter()
                .max()
                .into_iter()
                .collect(),
            max_storage_buffer_range: adapter.max_storage_buffer_range,
        }
    }
}

impl Probe {
    pub fn exit_code(&self) -> i32 {
        if self.status == "ok" {
            0
        } else {
            2
        }
    }
}

pub fn probe(required: Required, lookup: impl FnOnce() -> Result<Vec<Adapter>, String>) -> Probe {
    match lookup() {
        Ok(mut devices) => {
            devices.sort_by_key(|d| (!d.discrete, d.index));
            let first = devices.first().cloned();
            match select(devices, required) {
                Ok(device) => Probe {
                    status: "ok",
                    code: None,
                    required,
                    observed: Some(device),
                    models: BTreeMap::new(),
                },
                Err(code) => Probe {
                    status: "refused",
                    code: Some(code),
                    required,
                    observed: first,
                    models: BTreeMap::new(),
                },
            }
        }
        Err(code) => Probe {
            status: "refused",
            code: Some(code),
            required,
            observed: None,
            models: BTreeMap::new(),
        },
    }
}

/// The check without a model: can this computer serve any search model through
/// Vulkan? With several GPUs it reports the one that serves the most, so that a
/// small discrete GPU doesn't hide a larger integrated one. LOAD chooses a GPU
/// for its model alone, so the answer also names that one for each of `models`.
pub fn probe_backend(
    required: SearchRequirements,
    models: BTreeMap<String, Required>,
    lookup: impl FnOnce() -> Result<Vec<Adapter>, String>,
) -> Probe {
    let devices = lookup();
    let models = models
        .into_iter()
        .map(|(model, required)| {
            let found = probe(required, || devices.clone());
            let found = ModelProbe {
                code: found.code,
                required,
                observed: found.observed.map(ModelAdapter::from),
            };
            (model, found)
        })
        .collect();
    let serves_all = devices
        .clone()
        .and_then(|devices| select(devices, required.all));
    match serves_all {
        Ok(device) => Probe {
            status: "ok",
            code: None,
            required: required.smallest,
            observed: Some(device),
            models,
        },
        Err(_) => Probe {
            models,
            ..probe(required.smallest, || devices)
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn device() -> Adapter {
        Adapter {
            index: 0,
            discrete: true,
            cpu: false,
            vendor: 0x1002,
            api_major: 1,
            api_minor: 2,
            shader_float16: true,
            storage_buffer16_bit_access: true,
            min_subgroup_size: 32,
            subgroup_arithmetic: true,
            subgroup_compute_stage: true,
            max_storage_buffer_range: u64::MAX,
            device_local_heaps: vec![1, u64::MAX],
            cooperative_matrix: true,
            device_name: "Test GPU".into(),
            driver_version: "1".into(),
        }
    }
    #[test]
    fn ordered_vendor_refusal_and_selection() {
        let required = search_requirements(crate::manifest()).unwrap().smallest;
        let mut intel = device();
        intel.vendor = 0x8086;
        let mut cpu = device();
        cpu.cpu = true;
        cpu.discrete = false;
        cpu.index = 1;
        let envelope = probe(required, || Ok(vec![intel.clone()]));
        assert_eq!(envelope.code.as_deref(), Some("vulkan_unsupported_vendor"));
        assert_eq!(envelope.exit_code(), 2);
        assert_eq!(
            select(vec![intel.clone()], required).unwrap_err(),
            "vulkan_unsupported_vendor"
        );
        let mixed = probe(required, || Ok(vec![cpu, intel]));
        assert_eq!(mixed.code.as_deref(), Some("vulkan_unsupported_vendor"));
        assert_eq!(mixed.exit_code(), 2);
        let empty = probe(required, || Ok(Vec::new()));
        assert_eq!(empty.code.as_deref(), Some("vulkan_no_device"));
        assert_eq!(empty.exit_code(), 2);
        let mut a = device();
        a.index = 4;
        assert_eq!(select(vec![a, device()], required).unwrap().index, 0);
    }
    #[test]
    fn each_missing_requirement_has_exact_code() {
        let required = search_requirements(crate::manifest()).unwrap().smallest;
        type RefusalCase = (&'static str, Box<dyn Fn(&mut Adapter)>);
        let cases: Vec<RefusalCase> = vec![
            (
                "vulkan_software_device",
                Box::new(|a| {
                    a.cpu = true;
                    a.vendor = 0x8086;
                }),
            ),
            ("vulkan_unsupported_vendor", Box::new(|a| a.vendor = 0x8086)),
            ("vulkan_api_too_old", Box::new(|a| a.api_minor = 1)),
            (
                "vulkan_missing_feature:shaderFloat16",
                Box::new(|a| a.shader_float16 = false),
            ),
            (
                "vulkan_missing_feature:storageBuffer16BitAccess",
                Box::new(|a| a.storage_buffer16_bit_access = false),
            ),
            (
                "vulkan_missing_feature:subgroupArithmetic",
                Box::new(|a| a.subgroup_arithmetic = false),
            ),
            (
                "vulkan_missing_feature:subgroupComputeStage",
                Box::new(|a| a.subgroup_compute_stage = false),
            ),
        ];
        for (code, mutate) in cases {
            let mut a = device();
            mutate(&mut a);
            assert_eq!(a.check(required).unwrap_err(), code);
        }
    }
    #[test]
    fn pinned_byte_floors_use_largest_heap_not_sum() {
        for slug in synapse_parity::manifest::MODEL_SLUGS {
            let required = requirements(crate::manifest(), slug).unwrap();
            let mut a = device();
            a.max_storage_buffer_range = required.min_storage_buffer_range;
            a.device_local_heaps = vec![
                required.min_device_local_bytes / 2,
                required.min_device_local_bytes,
            ];
            assert!(a.check(required).is_ok());
            a.max_storage_buffer_range -= 1;
            assert_eq!(a.check(required).unwrap_err(), "vulkan_insufficient_memory");
            a.max_storage_buffer_range += 1;
            a.device_local_heaps[1] -= 1;
            assert_eq!(a.check(required).unwrap_err(), "vulkan_insufficient_memory");
        }
    }
    #[test]
    fn a_small_gpu_keeps_the_smallest_model_and_a_larger_one_is_preferred() {
        let manifest = crate::manifest();
        let required = search_requirements(manifest).unwrap();
        assert_eq!(
            required.smallest,
            requirements(manifest, "bekko-embedding-a25m").unwrap()
        );
        assert!(required.smallest.min_device_local_bytes < required.all.min_device_local_bytes);
        let mut small = device();
        small.device_local_heaps = vec![1 << 30];
        let found = probe_backend(required, BTreeMap::new(), || Ok(vec![small.clone()]));
        assert_eq!((found.status, found.exit_code()), ("ok", 0));
        // It is still too small for the largest search model.
        assert_eq!(
            small.check(required.all).unwrap_err(),
            "vulkan_insufficient_memory"
        );
        let mut integrated = device();
        integrated.index = 1;
        integrated.discrete = false;
        let found = probe_backend(required, BTreeMap::new(), || {
            Ok(vec![small.clone(), integrated])
        });
        assert_eq!(found.observed.unwrap().index, 1);
        // A software renderer with any amount of memory stays refused.
        small.cpu = true;
        small.device_local_heaps = vec![u64::MAX];
        let found = probe_backend(required, BTreeMap::new(), || Ok(vec![small]));
        assert_eq!(found.code.as_deref(), Some("vulkan_software_device"));
    }
    #[test]
    fn each_model_names_the_gpu_that_would_load_it() {
        let manifest = crate::manifest();
        let mut discrete = device();
        discrete.device_name = "Discrete".into();
        discrete.device_local_heaps = vec![1 << 30];
        let mut integrated = device();
        integrated.index = 1;
        integrated.discrete = false;
        integrated.device_name = "Integrated".into();
        integrated.device_local_heaps = vec![1 << 28, 4 << 30];
        let found = probe_backend(
            search_requirements(manifest).unwrap(),
            model_requirements(manifest).unwrap(),
            || Ok(vec![integrated, discrete]),
        );
        for (model, gpu, heap) in [
            ("gte-modernbert-base", "Discrete", 1u64 << 30),
            ("qwen3-embedding-0.6b", "Integrated", 4 << 30),
            ("parakeet-tdt-0.6b-v3", "Integrated", 4 << 30),
        ] {
            let found = &found.models[model];
            let observed = found.observed.as_ref().unwrap();
            assert_eq!(found.code, None, "{model}");
            assert_eq!(observed.device_name, gpu, "{model}");
            assert_eq!(observed.device_local_heaps, [heap], "{model}");
        }
        let asr = found.models.get("qwen3-asr-1.7b");
        assert_eq!(
            asr.map(|found| found.code.as_deref()),
            cfg!(feature = "vulkan").then_some(Some("vulkan_insufficient_memory"))
        );
    }
    #[test]
    fn cooperative_requires_both_api_and_extension() {
        let mut a = device();
        assert!(!a.use_cooperative());
        a.api_minor = 3;
        assert!(a.use_cooperative());
        a.cooperative_matrix = false;
        assert!(!a.use_cooperative());
    }
}
