//! Worker lane health for module health reports, read without waiting.
//!
//! A worker lane's engine mutex is held for the whole of a request, which can
//! last minutes (a slow embedding, a cold reload, or reaping a stalled
//! worker). Health must still answer promptly and report every lane, so it
//! never waits for that mutex: when the engine is busy it reports the last
//! snapshot it managed to read.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};

use synapse_worker_host::worker_host::{WorkerEngine, WorkerHostHealth};

use super::{
    worker_host, EmbedBackend, EmbeddingModel, Fingerprint, ModuleState, StorageHealthInputs,
};
use serde::Serialize;

type SharedEngine = Arc<Mutex<WorkerEngine>>;
type Snapshots = HashMap<usize, (Weak<Mutex<WorkerEngine>>, WorkerHostHealth)>;

/// Last snapshot read from each engine, keyed by the engine's allocation. The
/// stored weak reference keeps that allocation reserved, so the key cannot be
/// reused by a different engine while its entry exists; entries of dropped
/// engines are pruned on every successful read.
static LAST_SNAPSHOT: LazyLock<Mutex<Snapshots>> = LazyLock::new(Default::default);

/// The engine's current health, or the last one read while it is busy.
/// `None` when no snapshot was ever read or its mutex is poisoned.
pub(crate) fn worker_health(engine: &SharedEngine) -> Option<WorkerHostHealth> {
    let key = Arc::as_ptr(engine) as usize;
    let fresh = match engine.try_lock() {
        Ok(engine) => engine.try_health_snapshot(),
        Err(std::sync::TryLockError::WouldBlock) => None,
        Err(std::sync::TryLockError::Poisoned(_)) => return None,
    };
    let mut cache = LAST_SNAPSHOT
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    match fresh {
        Some(health) => {
            cache.retain(|_, (weak, _)| weak.strong_count() > 0);
            cache.insert(key, (Arc::downgrade(engine), health.clone()));
            Some(health)
        }
        None => cache.get(&key).map(|(_, health)| health.clone()),
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct ModuleHealth {
    status: String,
    module_generation: u64,
    loaded_models: usize,
    machine_profile_hash: String,
    lanes: Vec<LaneHealth>,
    previous_revisioned_machine_profile_hash: Option<String>,
    current_revisioned_machine_profile_hash: String,
    profile_activation_epoch: u64,
    last_rotation_at_ms: Option<u64>,
    last_rotation_reason: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
struct LaneHealth {
    model_id: String,
    fingerprint: Fingerprint,
    #[serde(skip_serializing_if = "Option::is_none")]
    worker: Option<worker_host::WorkerHostHealth>,
}

fn worker_health_for_model(model: &EmbeddingModel) -> Option<worker_host::WorkerHostHealth> {
    match &model.backend {
        EmbedBackend::Worker(engine) => worker_health(engine),
        #[cfg(unix)]
        EmbedBackend::DirectAne(_) => None,
        #[cfg(feature = "test-support")]
        EmbedBackend::TestDeterministic(_) => None,
        EmbedBackend::Owned(_) | EmbedBackend::Cpu(_) => None,
    }
}

pub(crate) fn module_health(state: &ModuleState) -> ModuleHealth {
    let lanes = state
        .runtime
        .loaded_models()
        .into_iter()
        .map(|model| LaneHealth {
            model_id: model.model_id.clone(),
            fingerprint: model.fingerprint.clone(),
            worker: worker_health_for_model(&model),
        })
        .collect::<Vec<_>>();
    let storage = state.store.storage_health_inputs().unwrap_or_else(|error| {
        tracing::warn!(target: "cert", error = %error, "failed to read profile health state");
        StorageHealthInputs {
            previous_revisioned_machine_profile_hash: None,
            current_revisioned_machine_profile_hash: Some(
                state.revisioned_machine_profile_hash.clone(),
            ),
            profile_activation_epoch: Some(state.profile_activation_epoch),
            last_rotation_at_ms: None,
            last_rotation_reason: Some("unknown_previous_snapshot".to_string()),
            rotation_event_count: 0,
        }
    });
    ModuleHealth {
        status: "ok".to_string(),
        module_generation: state.module_generation,
        loaded_models: state.runtime.loaded_model_count(),
        machine_profile_hash: state.machine_profile_hash.clone(),
        lanes,
        previous_revisioned_machine_profile_hash: storage.previous_revisioned_machine_profile_hash,
        current_revisioned_machine_profile_hash: storage
            .current_revisioned_machine_profile_hash
            .unwrap_or_else(|| state.revisioned_machine_profile_hash.clone()),
        profile_activation_epoch: storage
            .profile_activation_epoch
            .unwrap_or(state.profile_activation_epoch),
        last_rotation_at_ms: storage.last_rotation_at_ms,
        last_rotation_reason: storage.last_rotation_reason,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use synapse_worker_host::worker_host::WorkerHostConfig;

    #[test]
    fn busy_engine_reports_its_last_snapshot_without_waiting() {
        let engine: SharedEngine = Arc::new(Mutex::new(
            WorkerEngine::new(WorkerHostConfig::new("unused-worker", std::env::temp_dir()))
                .unwrap(),
        ));
        let first = worker_health(&engine).expect("an idle engine reports its health");

        let held = engine.lock().unwrap();
        let (sent, received) = std::sync::mpsc::channel();
        let reader = engine.clone();
        std::thread::spawn(move || {
            let _ = sent.send(worker_health(&reader));
        });
        let busy = received
            .recv_timeout(Duration::from_secs(10))
            .expect("health must not wait for a busy engine");
        drop(held);
        assert_eq!(busy, Some(first));
    }
}
