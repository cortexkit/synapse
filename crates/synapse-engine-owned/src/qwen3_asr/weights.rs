//! Copies weights from their files into GPU memory on several threads. Read by
//! one thread, the 3 GB took most of the time that a person waits for the first
//! words after a pause.

use std::{
    ffi::c_void,
    fs::File,
    io,
    os::fd::AsRawFd,
    sync::atomic::{AtomicUsize, Ordering},
    thread,
};

use anyhow::{bail, Result};

use super::metal::Handle;

/// How much one thread reads before it hands it to the GPU. Every thread keeps
/// one such window in memory while it copies.
const WINDOW_BYTES: usize = 8 * 1024 * 1024;
/// More threads than this gain nothing measurable.
const THREADS: usize = 6;

/// One weight in its file, and the private GPU buffer it fills.
pub(super) struct WeightCopy<'a> {
    pub file: &'a File,
    pub start: u64,
    pub size: u64,
    /// An `MTLBuffer` of at least `size` bytes, kept alive by the engine that
    /// is being loaded.
    pub target: *mut c_void,
}

// Metal buffers may be used from any thread, and no two windows overlap.
unsafe impl Sync for WeightCopy<'_> {}

/// Keeps a model's buffers ready for the GPU as long as it lives.
pub(super) struct WeightHold {
    _native: Handle,
}

pub(super) fn copy_weights(copies: &[WeightCopy<'_>]) -> Result<WeightHold> {
    let windows: Vec<(&WeightCopy<'_>, u64)> = copies
        .iter()
        .flat_map(|copy| {
            (0..copy.size)
                .step_by(WINDOW_BYTES)
                .map(move |offset| (copy, offset))
        })
        .collect();
    let next = AtomicUsize::new(0);
    let work = || -> Result<()> {
        let Ok(loader) = Handle::new(unsafe { synapse_asr_loader_new(WINDOW_BYTES) }) else {
            bail!("no Metal memory to load Qwen3-ASR weights");
        };
        while let Some((copy, offset)) = windows.get(next.fetch_add(1, Ordering::Relaxed)) {
            let size = (copy.size - offset).min(WINDOW_BYTES as u64);
            let status = unsafe {
                synapse_asr_loader_copy(
                    loader.ptr(),
                    copy.file.as_raw_fd(),
                    i64::try_from(copy.start + offset)?,
                    size as usize,
                    copy.target,
                    usize::try_from(*offset)?,
                )
            };
            match status {
                0 => {}
                -1 => bail!("Metal could not copy Qwen3-ASR weights"),
                // Typed as a file's error: it says nothing about the model.
                error => return Err(io::Error::from_raw_os_error(error).into()),
            }
        }
        Ok(())
    };
    thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS.min(windows.len()))
            .map(|_| scope.spawn(work))
            .collect();
        threads
            .into_iter()
            .try_for_each(|thread| thread.join().expect("a weight reader panicked"))
    })?;
    let buffers: Vec<*mut c_void> = copies.iter().map(|copy| copy.target).collect();
    let native = Handle::new(unsafe { synapse_asr_hold_new(buffers.as_ptr(), buffers.len()) })?;
    Ok(WeightHold { _native: native })
}

unsafe extern "C" {
    fn synapse_asr_loader_new(window: usize) -> *mut c_void;
    fn synapse_asr_hold_new(buffers: *const *mut c_void, count: usize) -> *mut c_void;
    fn synapse_asr_loader_copy(
        raw: *mut c_void,
        file: i32,
        start: i64,
        size: usize,
        target: *mut c_void,
        offset: usize,
    ) -> i32;
}
