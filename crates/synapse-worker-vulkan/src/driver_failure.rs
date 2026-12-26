use ash::vk;
use std::{error::Error, fmt};

#[derive(Debug)]
pub(crate) struct QueueWaitFailed(pub(crate) vk::Result);

impl fmt::Display for QueueWaitFailed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Vulkan queue wait failed: {}", self.0)
    }
}

impl Error for QueueWaitFailed {}

#[derive(Debug)]
pub(crate) struct DeviceAllocationExhausted;

impl fmt::Display for DeviceAllocationExhausted {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Vulkan device memory allocation failed: out of device memory")
    }
}

impl Error for DeviceAllocationExhausted {}

pub(crate) fn allocation_failure(error: vk::Result) -> anyhow::Error {
    if error == vk::Result::ERROR_OUT_OF_DEVICE_MEMORY {
        DeviceAllocationExhausted.into()
    } else {
        error.into()
    }
}

/// Allocate from the first of `candidates` that has room, best choice first.
///
/// A driver can refuse card memory that the host can map while the same heap
/// still has gigabytes free, and the heap budget doesn't show that. On one
/// 12 GB NVIDIA card it stopped between 4 and 6 GB, where memory that only the
/// card can reach still had room.
pub(crate) fn first_with_room<C: Copy, M>(
    candidates: &[C],
    mut allocate: impl FnMut(&C) -> Result<M, vk::Result>,
) -> anyhow::Result<(C, M)> {
    let mut failure = anyhow::anyhow!("vulkan_insufficient_memory");
    for candidate in candidates {
        match allocate(candidate) {
            Ok(memory) => return Ok((*candidate, memory)),
            Err(error) => failure = allocation_failure(error),
        }
        if !failure.is::<DeviceAllocationExhausted>() {
            break;
        }
    }
    Err(failure)
}

/// The hardware-check code for a failure to list the GPUs. Without the loader,
/// a driver or a GPU there is no device; the loader reports the last two as an
/// incompatible driver or a failed initialization. Any other error comes from a
/// driver that is there but doesn't work.
pub(crate) fn enumeration_code(error: &anyhow::Error) -> String {
    match error.downcast_ref::<vk::Result>() {
        None
        | Some(&vk::Result::ERROR_INCOMPATIBLE_DRIVER | &vk::Result::ERROR_INITIALIZATION_FAILED) => {
            "vulkan_no_device".into()
        }
        Some(error) => format!("vulkan_probe_failed:{error:?}"),
    }
}

pub(crate) fn is_fatal(error: &anyhow::Error) -> bool {
    error.is::<QueueWaitFailed>()
        || error.downcast_ref::<vk::Result>() == Some(&vk::Result::ERROR_DEVICE_LOST)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_missing_driver_or_device_is_reported_as_missing() {
        use anyhow::Context;
        let code = |error: vk::Result| {
            let error = Err::<(), _>(error).context("vulkan_no_device").unwrap_err();
            enumeration_code(&error)
        };
        assert_eq!(
            code(vk::Result::ERROR_INCOMPATIBLE_DRIVER),
            "vulkan_no_device"
        );
        assert_eq!(
            code(vk::Result::ERROR_DEVICE_LOST),
            "vulkan_probe_failed:ERROR_DEVICE_LOST"
        );
    }

    const FULL: vk::Result = vk::Result::ERROR_OUT_OF_DEVICE_MEMORY;

    #[test]
    fn a_full_memory_type_leaves_the_next_one_to_serve() {
        let room = |results: [Result<&'static str, vk::Result>; 2]| {
            first_with_room(&[0, 1], |&index: &usize| results[index])
        };
        assert_eq!(room([Ok("mapped"), Ok("plain")]).unwrap(), (0, "mapped"));
        assert_eq!(room([Err(FULL), Ok("plain")]).unwrap(), (1, "plain"));
        assert!(room([Err(FULL), Err(FULL)])
            .unwrap_err()
            .is::<DeviceAllocationExhausted>());
        // Another failure says nothing about room, so nothing else is tried.
        let lost = room([Err(vk::Result::ERROR_DEVICE_LOST), Ok("plain")]).unwrap_err();
        assert!(is_fatal(&lost));
        // A failed wait is fatal whatever its cause: the queue may still use the memory.
        assert!(is_fatal(&QueueWaitFailed(FULL).into()));
    }
}
