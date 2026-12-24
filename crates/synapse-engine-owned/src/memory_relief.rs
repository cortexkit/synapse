/// Give the memory blocks that were freed back to the system.
///
/// macOS's allocator keeps large freed blocks for its next allocation, and they
/// go on counting as this process's memory. Loading a model, unloading one and
/// dropping its compiled graphs free hundreds of megabytes that are not needed
/// again soon, so ask for them right after. Other systems need no such call.
pub fn release_freed_memory() {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: a null zone means every zone, and a goal of 0 means as much as
        // possible. The call only touches blocks that are already free.
        unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
    }
}
