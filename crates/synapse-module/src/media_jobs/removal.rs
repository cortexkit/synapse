//! What removing a speech model needs from its lanes.
use super::*;

/// A speech lane that nothing uses and nothing can start using: no submit can
/// pass, no job runs, and no load can begin while this lives.
pub(crate) struct QuietLane {
    lane: String,
    // Dropped in this order: the reverse of taking them.
    _lifecycle: tokio::sync::OwnedMutexGuard<()>,
    owner: tokio::sync::OwnedMutexGuard<Lane>,
    _serving: tokio::sync::OwnedRwLockWriteGuard<()>,
}

impl QuietLane {
    /// Waits for the lane's running work until `deadline`. `None` means that it
    /// is still in use.
    pub(crate) async fn take(
        runtime: &RuntimeState,
        lane: &str,
        deadline: tokio::time::Instant,
    ) -> Option<Self> {
        let serving =
            tokio::time::timeout_at(deadline, lane_serving_gate(runtime, lane).write_owned())
                .await
                .ok()?;
        let owner = tokio::time::timeout_at(deadline, lane_cache(runtime, lane).lock_owned())
            .await
            .ok()?;
        // Never wait here. A Neural Engine pause takes this lock before the
        // serving gate, so waiting with the gate held could block both.
        let lifecycle = catalog_lane_lock(runtime, lane).try_lock_owned().ok()?;
        Some(Self {
            lane: lane.into(),
            _lifecycle: lifecycle,
            owner,
            _serving: serving,
        })
    }

    pub(crate) fn lane(&self) -> &str {
        &self.lane
    }

    /// Stops the lane's engine if it is loaded. Blocks until it has ended.
    pub(crate) fn unload(&mut self) -> Result<(), WireOperationError> {
        self.owner.retire()
    }
}

/// Speech work on a model's lanes: submits between their install check and
/// their job record, and jobs that have not ended.
pub(crate) fn holders(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
) -> Result<Vec<Value>, WireOperationError> {
    let prefix = format!("{}-", entry.id);
    let mut holders = state
        .runtime
        .media
        .admitting
        .lock()
        .expect("media admissions")
        .keys()
        .filter(|id| id.starts_with(&prefix))
        .map(|id| json!({"kind":"request","lease_id":format!("media-submit:{id}")}))
        .collect::<Vec<_>>();
    let pending = state
        .store
        .sqlite()
        .with_conn(|c| {
            let mut q = c.prepare(
                "SELECT id FROM media_jobs WHERE lane LIKE ?1 AND state IN ('queued','running')",
            )?;
            let jobs = q
                .query_map([format!("{prefix}%")], |r| r.get::<_, String>(0))?
                .collect::<rusqlite::Result<Vec<_>>>()?;
            Ok(jobs)
        })
        .map_err(catalog_store_error)?;
    holders.extend(
        pending
            .into_iter()
            .map(|id| json!({"kind":"media_job","job_id":id})),
    );
    Ok(holders)
}
