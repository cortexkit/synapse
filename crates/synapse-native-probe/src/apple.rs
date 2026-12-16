use std::{io, mem::MaybeUninit};

const UNIFIED_MEMORY_RESERVE_BYTES: u64 = 1 << 30;

unsafe extern "C" {
    fn host_page_size(host: libc::host_t, bytes: *mut libc::vm_size_t) -> libc::kern_return_t;
    fn mach_port_deallocate(
        task: libc::mach_port_t,
        name: libc::mach_port_t,
    ) -> libc::kern_return_t;
}

/// Bytes available to the system and GPU without swapping, leaving a 1 GiB reserve.
#[allow(deprecated)] // libc's Mach bindings match the system ABI used here.
pub fn available_unified_memory_bytes() -> io::Result<u64> {
    let mut info = MaybeUninit::<libc::vm_statistics64_data_t>::zeroed();
    let mut count = libc::HOST_VM_INFO64_COUNT;
    let mut page_size = 0;
    // SAFETY: the initialized output storage has the size and alignment of
    // HOST_VM_INFO64_COUNT Mach integers. The call does not retain the pointer.
    let (status, page_status) = unsafe {
        let host = libc::mach_host_self();
        let status = libc::host_statistics64(
            host,
            libc::HOST_VM_INFO64,
            info.as_mut_ptr().cast(),
            &mut count,
        );
        // The VM counters use the host's page size, which can differ from
        // the calling process's page size (for example under Rosetta).
        let page_status = host_page_size(host, &mut page_size);
        // mach_host_self gives this task a send right on each call.
        mach_port_deallocate(libc::mach_task_self(), host);
        (status, page_status)
    };
    if status != libc::KERN_SUCCESS || count != libc::HOST_VM_INFO64_COUNT {
        return Err(io::Error::other(format!(
            "host_statistics64(HOST_VM_INFO64) returned {status} with count {count}"
        )));
    }
    // SAFETY: host_statistics64 succeeded and returned the requested structure.
    let info = unsafe { info.assume_init() };
    if page_status != libc::KERN_SUCCESS || page_size == 0 {
        return Err(io::Error::other(format!(
            "host_page_size returned {page_status} with size {page_size}"
        )));
    }
    Ok(bytes_after_reserve(
        u64::from(info.free_count)
            + u64::from(info.inactive_count)
            + u64::from(info.purgeable_count),
        page_size as u64,
    ))
}

fn bytes_after_reserve(pages: u64, page_size: u64) -> u64 {
    pages
        .saturating_mul(page_size)
        .saturating_sub(UNIFIED_MEMORY_RESERVE_BYTES)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unified_memory_probe_reads_kernel_and_clamps_reserve() {
        available_unified_memory_bytes().expect("read host VM counters");
        assert_eq!(bytes_after_reserve(1, 16_384), 0);
        assert_eq!(bytes_after_reserve(65_537, 16_384), 16_384);
    }
}
