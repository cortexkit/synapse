//! Read-only physical-device facts from the system Vulkan loader.

use std::ffi::CStr;

use ash::{vk, Entry};

use crate::vulkan_loader;

pub struct PhysicalDevice {
    pub name: String,
    pub cpu: bool,
}

/// Enumerate device names and identify adapters whose Vulkan device type is CPU.
pub fn physical_devices() -> Result<Vec<PhysicalDevice>, String> {
    // SAFETY: the loader and instance outlive all device queries, which use
    // only physical-device handles returned by that instance.
    unsafe {
        let entry = Entry::load_from(vulkan_loader::FILE)
            .map_err(|error| format!("open Vulkan loader: {error}"))?;
        let version = entry
            .try_enumerate_instance_version()
            .map_err(|error| format!("query Vulkan instance version: {error}"))?
            .unwrap_or(vk::API_VERSION_1_0);
        let app = vk::ApplicationInfo::default().api_version(version);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        let instance = entry
            .create_instance(&info, None)
            .map_err(|error| format!("create Vulkan instance: {error}"))?;
        let devices = instance.enumerate_physical_devices().map(|devices| {
            devices
                .into_iter()
                .map(|device| {
                    let props = instance.get_physical_device_properties(device);
                    // Vulkan writes device_name as a NUL-terminated string.
                    PhysicalDevice {
                        name: CStr::from_ptr(props.device_name.as_ptr())
                            .to_string_lossy()
                            .into_owned(),
                        cpu: props.device_type == vk::PhysicalDeviceType::CPU,
                    }
                })
                .collect()
        });
        instance.destroy_instance(None);
        devices.map_err(|error| format!("enumerate Vulkan physical devices: {error}"))
    }
}
