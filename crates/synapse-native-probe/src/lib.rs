#![deny(unsafe_op_in_unsafe_fn)]

//! Read-only native sources whose bindings require unsafe calls.
//! Formatting, architecture policy and injectable source seams live in synapse-core.

#[cfg(target_os = "macos")]
pub mod apple;
pub mod file_lock;
#[cfg(all(feature = "vulkan-devices", any(target_os = "linux", windows)))]
pub mod vulkan_devices;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod vulkan_loader;
#[cfg(target_os = "windows")]
pub mod windows;
