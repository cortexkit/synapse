use std::sync::Once;

use super::{vk, Device, Result};
use synapse_core::SpeechMemoryRefusal;

impl Device {
    pub(super) fn speech_heap_budget(&self) -> Option<(u64, u64)> {
        if !self.memory_budget_available {
            return None;
        }
        let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
        let mut properties = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
        unsafe {
            self.instance
                .raw
                .get_physical_device_memory_properties2(self.physical, &mut properties)
        };
        let heap = self.heap_index as usize;
        Some((budget.heap_budget[heap], budget.heap_usage[heap]))
    }

    pub(super) fn with_speech_budget<T>(
        &self,
        needed: u64,
        allocate: impl FnOnce() -> Result<T>,
    ) -> Result<T> {
        before_allocation(
            needed,
            || {
                self.speech_heap_budget().or_else(|| {
                static WARN: Once = Once::new();
                WARN.call_once(|| eprintln!("Vulkan speech: VK_EXT_memory_budget unavailable; using the static device heap limit"));
                None
            })
            },
            allocate,
        )
    }
}

fn before_allocation<T>(
    needed: u64,
    budget: impl FnOnce() -> Option<(u64, u64)>,
    allocate: impl FnOnce() -> Result<T>,
) -> Result<T> {
    if let Some((budget, usage)) = budget() {
        SpeechMemoryRefusal::check(needed, budget.saturating_sub(usage))?;
    }
    allocate()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_memory_refuses_vulkan_load_and_request_before_allocating() {
        for needed in [3_600_000_000, 98_476_032] {
            let failure = before_allocation(
                needed,
                || Some((needed, 1)),
                || -> Result<()> {
                    panic!("the allocation must not start when the selected heap is short")
                },
            )
            .unwrap_err();
            assert_eq!(
                failure.downcast_ref::<SpeechMemoryRefusal>(),
                Some(&SpeechMemoryRefusal {
                    needed_bytes: needed,
                    free_bytes: needed - 1,
                })
            );
            assert_eq!(
                before_allocation(needed, || Some((needed + 1, 1)), || Ok("served")).unwrap(),
                "served"
            );
        }
    }

    #[test]
    fn speech_memory_vulkan_keeps_static_admission_without_budget_extension() {
        assert_eq!(
            before_allocation(8, || None, || Ok("served")).unwrap(),
            "served"
        );
    }
}
