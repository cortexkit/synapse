use std::ffi::c_void;
use std::sync::{mpsc, Arc, Mutex, TryLockError};
use std::time::Duration;

use crate::OwnedLoadedModel;

const PLAN_IDLE_LIMIT: Duration = Duration::from_secs(10 * 60);
const SWEEP_INTERVAL: Duration = Duration::from_secs(60);

pub(crate) fn idle_ms(advance: Duration) -> f64 {
    PLAN_IDLE_LIMIT.saturating_sub(advance).as_secs_f64() * 1_000.0
}

pub(crate) fn start_idle_sweeper(
    model: &Arc<Mutex<OwnedLoadedModel>>,
) -> std::io::Result<mpsc::Sender<()>> {
    let (stop, receiver) = mpsc::channel();
    let model = Arc::downgrade(model);
    std::thread::Builder::new()
        .name("synapse-metal-idle-plans".into())
        .spawn(move || {
            // Dropping the loaded model disconnects the channel and wakes the thread.
            while receiver.recv_timeout(SWEEP_INTERVAL) == Err(mpsc::RecvTimeoutError::Timeout) {
                let Some(model) = model.upgrade() else { break };
                let freed_plans = match model.try_lock() {
                    Ok(mut loaded) => loaded.provider.sweep_idle_plans(idle_ms(Duration::ZERO)),
                    // Inference already owns the context, possibly compiling a graph.
                    Err(TryLockError::WouldBlock) => continue,
                    Err(TryLockError::Poisoned(_)) => break,
                };
                if freed_plans > 0 {
                    crate::release_freed_memory();
                }
            }
        })?;
    Ok(stop)
}

type UploadWeight = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> *const c_void;

pub(crate) fn upload<T>(
    context: *mut c_void,
    upload_weight: UploadWeight,
    values: &[T],
) -> anyhow::Result<*const c_void> {
    let handle = unsafe {
        upload_weight(
            context,
            values.as_ptr().cast(),
            std::mem::size_of_val(values),
        )
    };
    anyhow::ensure!(
        !handle.is_null(),
        "failed to upload a resident Metal weight"
    );
    Ok(handle)
}
