use anyhow::Result;
use synapse_core::SpeechMemoryRefusal;

/// Refuse with the numbers if the heap hasn't room for `needed`, before the
/// driver is asked for it. `budget` is the heap's budget and use, or `None` if
/// the driver doesn't report them; then only the allocation itself can fail.
pub(super) fn before_allocation<T>(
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
