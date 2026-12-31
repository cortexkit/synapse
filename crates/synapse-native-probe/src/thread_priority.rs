//! Lower the priority of background inference without changing other threads.

#[cfg(target_os = "linux")]
pub fn lower_current_thread() -> std::io::Result<()> {
    // On Linux PRIO_PROCESS with id zero selects the calling kernel thread,
    // not every thread in the process. Preserve an inherited lower priority.
    // SAFETY: Both calls use the kernel's special id for the current thread.
    let result = unsafe {
        let current = libc::getpriority(libc::PRIO_PROCESS, 0);
        libc::setpriority(libc::PRIO_PROCESS, 0, (current + 10).min(19))
    };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(target_os = "macos")]
pub fn lower_current_thread() -> std::io::Result<()> {
    // The class below this one, QOS_CLASS_BACKGROUND, is slowed down so much that
    // indexing would take many times as long.
    // SAFETY: The QoS class applies to this thread and takes no pointers.
    let result =
        unsafe { libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_UTILITY, 0) };
    if result == 0 {
        Ok(())
    } else {
        Err(std::io::Error::from_raw_os_error(result))
    }
}

#[cfg(windows)]
pub fn lower_current_thread() -> std::io::Result<()> {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, SetThreadPriority, THREAD_PRIORITY_BELOW_NORMAL,
    };
    // SAFETY: The pseudo-handle is valid for this thread and need not be closed.
    if unsafe { SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL) } != 0 {
        Ok(())
    } else {
        Err(std::io::Error::last_os_error())
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
pub fn lower_current_thread() -> std::io::Result<()> {
    Err(std::io::ErrorKind::Unsupported.into())
}
