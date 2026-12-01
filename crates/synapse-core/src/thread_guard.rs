//! Protection for the threads Synapse starts itself.
//!
//! On Windows, by default any other program running as the same user can open
//! one of our threads to suspend it, read or rewrite its register context, or
//! replace its access control list. `subc_os::protect_current_thread` gives the
//! calling thread a protected access control list that denies those rights; on
//! macOS and Linux it does nothing. It covers only the thread it runs on, so
//! every thread Synapse starts calls it first: the main thread of each binary,
//! Tokio runtime workers and blocking-pool threads (through
//! [`protected_multi_thread_runtime`] or `on_thread_start`), and every
//! `std::thread` spawn. Threads that libraries or Windows start on their own
//! never call it and stay open; that gap is accepted.
//!
//! A thread that cannot be protected must not run unprotected, so failure
//! aborts the process instead of returning an error the caller could ignore.
//! Tokio's `on_thread_start` hook cannot return an error either, which is the
//! other reason the policy is an abort.
//!
//! `ck-synapse-opctl` does not link synapse-core, so it compiles this file
//! directly; keep it free of other synapse-core imports.

/// Protects the calling thread, or aborts the process if that fails.
///
/// Call it as the first statement of `main` and of every closure passed to
/// `std::thread::spawn` or `std::thread::Builder::spawn`, and register it as
/// Tokio's `on_thread_start` hook.
pub fn protect_current_thread_or_abort() {
    if let Err(error) = subc_os::protect_current_thread() {
        let thread = std::thread::current();
        eprintln!(
            "synapse: cannot protect thread {} from other same-user programs: {error}",
            thread.name().unwrap_or("<unnamed>")
        );
        std::process::abort();
    }
}

/// Builds a multi-thread Tokio runtime whose worker and blocking-pool threads
/// all protect themselves before running anything.
///
/// The thread that calls this, and later blocks on the runtime, must already
/// have called [`protect_current_thread_or_abort`] itself.
pub fn protected_multi_thread_runtime() -> std::io::Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .on_thread_start(protect_current_thread_or_abort)
        .build()
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    // The helper aborts on failure, so the spawned thread returning at all,
    // and the join succeeding, means the protection call succeeded.
    #[test]
    fn helper_protects_a_freshly_spawned_thread() {
        std::thread::spawn(|| {
            protect_current_thread_or_abort();
        })
        .join()
        .expect("protected thread completes");
    }

    #[test]
    fn protected_runtime_starts_its_worker_threads() {
        let runtime = protected_multi_thread_runtime().expect("build protected runtime");
        let answer = runtime
            .block_on(async { tokio::task::spawn_blocking(|| 7).await })
            .expect("blocking task completes");
        assert_eq!(answer, 7);
    }
}
