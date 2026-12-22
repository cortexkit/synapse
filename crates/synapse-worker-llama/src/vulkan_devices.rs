use llama_cpp_2::{list_llama_ggml_backend_devices, LlamaBackendDeviceType};
use synapse_native_probe::{vulkan_devices::physical_devices, vulkan_loader};

use super::LoadRefusal;

pub(super) fn gpu_selection() -> Result<Option<Vec<usize>>, LoadRefusal> {
    // The pinned ggml Vulkan backend assumes the loader can be called. Keep a
    // loader failure distinct from an installed loader with no usable driver.
    vulkan_loader::ensure_available().map_err(|detail| LoadRefusal {
        code: format!("vulkan_runtime_missing:{}", vulkan_loader::FILE),
        detail,
    })?;
    let physical = physical_devices().map_err(|detail| refusal("vulkan_no_device", detail))?;
    if physical.is_empty() {
        return Err(refusal(
            "vulkan_no_device",
            "Vulkan reported no physical devices",
        ));
    }
    if physical.iter().all(|d| d.cpu) {
        return Err(software_refusal());
    }

    // ggml can omit hardware (including via GGML_VK_VISIBLE_DEVICES) or
    // register an explicitly selected CPU adapter as a GPU. Its descriptions
    // are VkPhysicalDeviceProperties::deviceName, so check the Vulkan types
    // of every match and refuse ambiguous names rather than trusting ggml's type.
    let registered = list_llama_ggml_backend_devices();
    let mut hardware = Vec::new();
    let mut software = false;
    let mut filtered = false;
    for device in registered.iter().filter(|d| d.backend == "Vulkan") {
        let mut matches = physical
            .iter()
            .filter(|p| p.name == device.description)
            .peekable();
        let present = matches.peek().is_some();
        let cpu = matches.any(|p| p.cpu);
        if present && !cpu {
            hardware.push(device);
        } else {
            software |= cpu;
            filtered = true;
        }
    }
    if hardware.is_empty() {
        return Err(if software {
            software_refusal()
        } else {
            refusal("vulkan_no_device", "llama.cpp has no usable Vulkan GPU")
        });
    }
    if !filtered {
        return Ok(None);
    }

    // Keep llama.cpp's preference for discrete GPUs. Pass the filtered set
    // explicitly so a software adapter cannot take precedence over an integrated GPU.
    if hardware
        .iter()
        .any(|d| d.device_type == LlamaBackendDeviceType::Gpu)
    {
        hardware.retain(|d| d.device_type == LlamaBackendDeviceType::Gpu);
    } else {
        hardware.truncate(1);
    }
    // llama-cpp-2 0.1.151's 16-entry device array needs a null terminator.
    Ok(Some(
        hardware.into_iter().take(15).map(|d| d.index).collect(),
    ))
}

fn software_refusal() -> LoadRefusal {
    refusal(
        "vulkan_software_device",
        "no usable Vulkan GPU; software adapters cannot run this worker",
    )
}

fn refusal(code: &str, detail: impl Into<String>) -> LoadRefusal {
    LoadRefusal {
        code: code.into(),
        detail: detail.into(),
    }
}
