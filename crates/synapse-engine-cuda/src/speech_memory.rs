use anyhow::Result;
use synapse_core::SpeechMemoryRefusal;

unsafe extern "C" {
    fn cudaMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
}

pub(crate) fn load_free_bytes() -> Result<u64> {
    let (mut free, mut total) = (0, 0);
    let status = unsafe { cudaMemGetInfo(&mut free, &mut total) };
    if status != 0 {
        return Err(crate::CudaFailure::from_status(
            status,
            format!("cudaMemGetInfo failed with status {status}"),
        )
        .into());
    }
    Ok(free as u64)
}

pub(crate) fn before_allocation<T>(
    needed: u64,
    free: impl FnOnce() -> Result<u64>,
    allocate: impl FnOnce() -> Result<T>,
) -> Result<T> {
    SpeechMemoryRefusal::check(needed, free()?)?;
    allocate()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_memory_refuses_cuda_load_and_request_before_allocating() {
        for needed in [3_600_000_000, 98_476_032] {
            let failure = before_allocation(
                needed,
                || Ok(needed - 1),
                || -> Result<()> {
                    panic!("the allocation must not start when free device memory is short")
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
                before_allocation(needed, || Ok(needed), || Ok("served")).unwrap(),
                "served"
            );
        }
    }
}
