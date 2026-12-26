//! Fences around durable `embed.batch` job execution.
//!
//! Result pages and item checkpoints belong to a request digest, not to one
//! job, so every job admitted for the same digest (for example under two
//! request keys) reads and appends one shared page sequence. These helpers
//! keep that sequence single-writer, give the job one execution deadline taken
//! from its admitted record, and bound the memory that waiting jobs take. The
//! digest contains the model's fingerprint, so a sequence never mixes models.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use synapse_core::StableError;
use synapse_store::JobRecord;

use crate::{embed_requests::EmbedBatchItem, RuntimeState, WireOperationError};

/// The tokio deadline matching the record's wall-clock execution TTL. A record
/// without one has ended, so its time is over.
pub(crate) fn execution_deadline(record: &JobRecord) -> tokio::time::Instant {
    let expires_ms = record.execution_expires_ms.unwrap_or(0);
    let remaining = expires_ms.saturating_sub(crate::now_ms());
    tokio::time::Instant::now() + Duration::from_millis(remaining)
}

/// The most text that all queued and running embedding jobs may hold together.
/// The CortexKit service delivers requests of at most a quarter of it.
pub(crate) const JOB_TEXT_BYTES: u64 = 256 * 1024 * 1024;

/// What a job's row holds beside its text and id: its tokens, checksums and
/// bookkeeping.
const JOB_ROW_BYTES: u64 = 256;

/// The share of `JOB_TEXT_BYTES` that a job for `items` takes. A job never counts
/// for more than all of it, so there is room for any job when nothing else waits.
pub(crate) fn held_bytes(items: &[EmbedBatchItem]) -> u64 {
    let rows = items
        .iter()
        .map(|item| (item.text.len() + item.id.len()) as u64 + JOB_ROW_BYTES);
    rows.sum::<u64>().min(JOB_TEXT_BYTES)
}

/// How many bytes of text the jobs hold that have not ended yet. A job keeps its
/// texts or their tokens in memory from its admission to its end, while its
/// caller has long had an answer, so callers don't slow down by themselves.
#[derive(Default)]
pub(crate) struct JobTexts(Arc<AtomicU64>);

/// One job's share, given back when the job's task ends.
pub(crate) struct JobTextReservation {
    held: Arc<AtomicU64>,
    bytes: u64,
}

impl JobTexts {
    pub(crate) fn reserve(&self, bytes: u64) -> Option<JobTextReservation> {
        let mut held = self.0.load(Ordering::Relaxed);
        loop {
            let total = held
                .checked_add(bytes)
                .filter(|total| *total <= JOB_TEXT_BYTES)?;
            match self
                .0
                .compare_exchange_weak(held, total, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(current) => held = current,
            }
        }
        Some(JobTextReservation {
            held: Arc::clone(&self.0),
            bytes,
        })
    }
}

impl Drop for JobTextReservation {
    fn drop(&mut self) {
        self.held.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

/// Names a job as a user of its catalog model, so that a removal of the model
/// waits for the job or reports it.
pub(crate) struct CatalogJob {
    runtime: Arc<RuntimeState>,
    job_id: String,
}

impl CatalogJob {
    pub(crate) fn register(runtime: &Arc<RuntimeState>, job_id: &str, catalog_id: &str) -> Self {
        let mut jobs = runtime.catalog_jobs.lock().expect("catalog jobs");
        jobs.insert(job_id.to_owned(), catalog_id.to_owned());
        drop(jobs);
        Self {
            runtime: Arc::clone(runtime),
            job_id: job_id.to_owned(),
        }
    }
}

impl Drop for CatalogJob {
    fn drop(&mut self) {
        let mut jobs = self.runtime.catalog_jobs.lock().expect("catalog jobs");
        jobs.remove(&self.job_id);
    }
}

/// What a new job holds from its admission until its task ends.
pub(crate) struct JobHold {
    pub(crate) _texts: JobTextReservation,
    /// `None` for a model from the settings, which nobody can remove.
    pub(crate) _model: Option<CatalogJob>,
}

/// Reported when a job's attempt finishes after the job had already ended,
/// normally because its execution TTL passed. The store keeps the recorded
/// outcome; this only closes the attempt's own accounting.
pub(crate) fn ended_error() -> WireOperationError {
    WireOperationError::from_stable(
        StableError::deadline_exceeded(),
        "durable job ended before its attempt finished",
    )
}

/// Failures of embedding jobs that the store refused, by job id, with whether
/// the failure is transient and the error callers will see.
pub(crate) type UnwrittenFailures = Mutex<HashMap<String, (bool, serde_json::Value)>>;

/// Records that a job failed. If the store refuses, for example on a full disk,
/// the failure is kept in memory for `retry_unwritten_failures`: until it is
/// written, the job shows as queued or running and its request key attaches to
/// it instead of starting a new attempt.
pub(crate) fn record_failure(
    state: &crate::ModuleState,
    job_id: &str,
    transient: bool,
    error: serde_json::Value,
) {
    let recorded = state
        .store
        .fail_job(job_id, transient, &error, crate::now_ms());
    if let Err(refused) = recorded {
        tracing::error!(%job_id, error = %refused,
            "embedding job failure could not be stored; the next maintenance pass tries again");
        state
            .runtime
            .unwritten_embed_failures
            .lock()
            .expect("unwritten embedding failures")
            .insert(job_id.to_owned(), (transient, error));
    }
}

pub(crate) fn retry_unwritten_failures(state: &crate::ModuleState) {
    let unwritten = std::mem::take(
        &mut *state
            .runtime
            .unwritten_embed_failures
            .lock()
            .expect("unwritten embedding failures"),
    );
    for (job_id, (transient, error)) in unwritten {
        record_failure(state, &job_id, transient, error);
    }
}

/// One writer at a time per request digest. Entries exist only while a job
/// holds or awaits one, so the map stays as small as the active digests.
#[derive(Default)]
pub(crate) struct DigestWriters(Mutex<HashMap<String, Arc<tokio::sync::Mutex<()>>>>);

/// Exclusive right to append to one digest's page sequence.
pub(crate) struct DigestWriter<'a> {
    writers: &'a DigestWriters,
    digest: String,
    guard: Option<tokio::sync::OwnedMutexGuard<()>>,
}

impl DigestWriters {
    pub(crate) async fn acquire(&self, digest: &str) -> DigestWriter<'_> {
        let lock = Arc::clone(
            self.0
                .lock()
                .expect("digest writer registry")
                .entry(digest.to_owned())
                .or_default(),
        );
        let guard = lock.lock_owned().await;
        DigestWriter {
            writers: self,
            digest: digest.to_owned(),
            guard: Some(guard),
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.0.lock().unwrap().len()
    }
}

impl Drop for DigestWriter<'_> {
    fn drop(&mut self) {
        // Release first, so only the registry's own reference can remain
        // when nobody else holds or awaits this digest.
        drop(self.guard.take());
        let mut writers = self.writers.0.lock().expect("digest writer registry");
        if writers
            .get(&self.digest)
            .is_some_and(|lock| Arc::strong_count(lock) == 1)
        {
            writers.remove(&self.digest);
        }
    }
}

#[cfg(all(test, feature = "test-support"))]
#[path = "embed_result_samples_tests.rs"]
mod embed_result_samples_tests;

#[cfg(all(test, feature = "test-support"))]
#[path = "embed_job_tests.rs"]
mod embed_job_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_second_writer_waits_and_the_registry_empties_after_both() {
        let writers = DigestWriters::default();
        let first = writers.acquire("digest").await;
        let second = writers.acquire("digest");
        tokio::pin!(second);
        assert!(
            poll_once(second.as_mut()).await.is_none(),
            "two writers held one digest"
        );
        drop(first);
        let second = second.await;
        assert_eq!(writers.len(), 1);
        drop(second);
        assert_eq!(writers.len(), 0);
    }

    async fn poll_once<F: std::future::Future + Unpin>(future: F) -> Option<F::Output> {
        let mut future = future;
        std::future::poll_fn(|cx| {
            std::task::Poll::Ready(match std::pin::Pin::new(&mut future).poll(cx) {
                std::task::Poll::Ready(value) => Some(value),
                std::task::Poll::Pending => None,
            })
        })
        .await
    }
}
