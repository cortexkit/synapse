//! A loaded processor model has one thread for queries and one for bulk work.

use super::*;
use std::{sync::mpsc, thread};
use synapse_engine_cpu::Encoder;
use tokio::sync::{oneshot, Mutex as AsyncMutex};

#[cfg(test)]
#[path = "cpu_host_tests.rs"]
mod tests;

pub(crate) const ENGINE: &str = "owned-cpu";
pub(crate) const MIN_COSINE: f64 = 0.99999;
const REFERENCES: &[u8] = include_bytes!("../../synapse-engine-cpu/fixtures/bekko-q8.bin");
const IDLE_LIMIT: Duration = Duration::from_secs(10 * 60);

pub(crate) fn fixture_revision() -> String {
    sha256_hex(REFERENCES)
}

pub(crate) fn identity() -> EngineIdentity {
    EngineIdentity {
        engine: ENGINE.into(),
        version: synapse_engine_cpu::ENGINE_VERSION.into(),
        // Instruction selection changes speed, not the numerical contract.
        build_flags: BTreeMap::new(),
    }
}

pub(crate) fn lane_spec(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    sanitized_digest: String,
) -> Result<StoredModelConfig, WireOperationError> {
    let files = entry.backend_files("cpu");
    let model = files["model"];
    let tokenizer = files["tokenizer"];
    let locator = |file: &catalog::CatalogFile| ModelAssetLocator::CacheDigest {
        digest: format!("sha256:{}", file.sha256),
    };
    let mut spec = build_stored_model_config(
        backend.lane_id(&entry.id),
        ENGINE,
        ModelTask::Embed,
        format!("sha256:{}", model.sha256),
        "gguf".into(),
        // The source tokenizer digest binds the rules that add boundary tokens
        // without coupling the fingerprint to how the tokenizer is serialized in memory.
        format!("sha256:{}", tokenizer.sha256),
        locator(model),
        locator(tokenizer),
        local_file_url(&state.model_cache.blob_path(&model.sha256)),
        local_file_url(&state.model_cache.blob_path(&tokenizer.sha256)),
        WorkerPooling::Mean,
        true,
        backend.max_tokens.expect("validated processor context") as usize,
        "q8_0".into(),
        false,
        None,
        None,
        Vec::new(),
        None,
        &InlineConfig::default(),
        &JobConfig::default(),
    )
    .map_err(|error| artifact_invalid_error(error.to_string()))?;
    spec.tokenizer_sanitized_digest = sanitized_digest;
    Ok(spec)
}

type Work = Box<dyn FnOnce() + Send>;
type Calculate =
    dyn Fn(&[u32], &mut dyn FnMut() -> bool) -> anyhow::Result<Option<Vec<f32>>> + Send + Sync;

struct DedicatedThread {
    inner: Option<(mpsc::Sender<Work>, thread::JoinHandle<()>)>,
    turn: Arc<AsyncMutex<()>>,
}

impl DedicatedThread {
    fn start(name: &str, background: bool) -> std::io::Result<Self> {
        let (send, receive) = mpsc::channel::<Work>();
        let (ready, started) = mpsc::sync_channel(0);
        let thread = thread::Builder::new().name(name.into()).spawn(move || {
            let priority = if background {
                synapse_native_probe::thread_priority::lower_current_thread()
            } else {
                Ok(())
            };
            let ready_to_work = priority.is_ok();
            if ready.send(priority).is_ok() && ready_to_work {
                for work in receive {
                    work();
                }
            }
        })?;
        let worker = Self {
            inner: Some((send, thread)),
            turn: Arc::new(AsyncMutex::new(())),
        };
        started.recv().map_err(std::io::Error::other)??;
        Ok(worker)
    }

    fn submit(&self, work: Work) -> Result<(), WireOperationError> {
        self.inner
            .as_ref()
            .expect("thread is still owned")
            .0
            .send(work)
            .map_err(|_| stopped())
    }
}

impl Drop for DedicatedThread {
    fn drop(&mut self) {
        if let Some((send, thread)) = self.inner.take() {
            drop(send);
            let _ = thread.join();
        }
    }
}

pub(crate) struct CpuHost {
    query: DedicatedThread,
    bulk: DedicatedThread,
    calculate: Arc<Calculate>,
    dims: usize,
    last_used: Arc<Mutex<Instant>>,
}

impl CpuHost {
    pub(crate) fn load(path: &Path) -> Result<Self, WireOperationError> {
        let encoder = Encoder::load(path).map_err(|e| artifact_invalid_error(e.to_string()))?;
        Self::start(encoder.dimensions(), move |ids, go_on| {
            encoder.embed(ids, go_on)
        })
    }

    fn start(
        dims: usize,
        calculate: impl Fn(&[u32], &mut dyn FnMut() -> bool) -> anyhow::Result<Option<Vec<f32>>>
            + Send
            + Sync
            + 'static,
    ) -> Result<Self, WireOperationError> {
        let launch = |name, background| {
            DedicatedThread::start(name, background).map_err(|error| {
                transient_model_load_error(format!("start processor inference thread: {error}"))
            })
        };
        Ok(Self {
            query: launch("synapse-cpu-query", false)?,
            bulk: launch("synapse-cpu-bulk", true)?,
            calculate: Arc::new(calculate),
            dims,
            last_used: Arc::new(Mutex::new(Instant::now())),
        })
    }

    pub(crate) fn dimensions(&self) -> usize {
        self.dims
    }

    pub(crate) async fn embed(
        &self,
        batch: TokenBatch,
        class: QueueClass,
        deadline: Option<tokio::time::Instant>,
        held: impl Send + 'static,
    ) -> Result<Vectors, WireOperationError> {
        let thread = match class {
            QueueClass::Interactive => &self.query,
            QueueClass::Bulk => &self.bulk,
        };
        // A waiting request stays here, in the async admission path. It must not
        // queue irrevocable work for the thread after its caller has gone away.
        let turn = until(deadline, thread.turn.clone().lock_owned()).await?;
        let (send, receive) = oneshot::channel();
        let calculate = self.calculate.clone();
        let last_used = self.last_used.clone();
        thread.submit(Box::new(move || {
            let _held = (held, turn);
            let go_on = || !send.is_closed() && !expired(deadline);
            let result = calculate_batch(&*calculate, batch, go_on);
            *last_used.lock().expect("processor idle clock") = Instant::now();
            let _ = send.send(result);
        }))?;
        until(deadline, receive).await?.map_err(|_| stopped())?
    }

    pub(crate) fn self_check(
        &self,
        tokenizer: &SanitizedTokenizer,
    ) -> Result<(bool, f64, f64), WireOperationError> {
        let (words, remainder) = REFERENCES.as_chunks::<4>();
        assert!(remainder.is_empty(), "reference contains whole words");
        let mut words = words.iter().copied().map(u32::from_le_bytes);
        let count = words.next().expect("reference case count");
        let mut batch = TokenBatch { items: Vec::new() };
        let mut expected = Vec::new();
        for _ in 0..count {
            let length = words.next().expect("reference length") as usize;
            batch.items.push(words.by_ref().take(length).collect());
            expected.push(
                words
                    .by_ref()
                    .take(384)
                    .map(f32::from_bits)
                    .collect::<Vec<_>>(),
            );
        }
        let questions = [
            "how do I reset my password",
            "Sözleşme ne zaman bitiyor?",
            "Πότε λήγει το συμβόλαιο;",
            "x",
        ];
        let tokenized = tokenizer
            .tokenize_batch(questions)
            .map_err(|error| artifact_invalid_error(error.to_string()))?;
        // Check the whole route for short texts, including the tokenizer's
        // boundary tokens, before testing the encoder on the longer passages.
        if !batch.items.starts_with(&tokenized.batch.items) {
            return Ok((false, -1.0, MIN_COSINE));
        }
        let calculate = self.calculate.clone();
        let (send, receive) = mpsc::sync_channel(0);
        self.bulk.submit(Box::new(move || {
            let _ = send.send(calculate_batch(&*calculate, batch, || true));
        }))?;
        let found = receive.recv().map_err(|_| stopped())??;
        *self.last_used.lock().expect("processor idle clock") = Instant::now();
        let min = found
            .iter()
            .zip(&expected)
            .map(|(found, expected)| {
                if found.len() == expected.len() && found.iter().all(|v| v.is_finite()) {
                    crate::catalog_readiness::cosine(found, expected)
                } else {
                    -1.0
                }
            })
            .fold(1.0, f64::min);
        Ok((min >= MIN_COSINE, min, MIN_COSINE))
    }
}

/// Try the same lane and serving locks as a manual unload, without waiting
/// for a request or a self-check. Check residency again under those locks.
pub(super) fn retire_idle(runtime: &RuntimeState, now: Instant) {
    let is_idle = |model: &Arc<EmbeddingModel>| {
        let EmbedBackend::Cpu(engine) = &model.backend else {
            return false;
        };
        now.saturating_duration_since(*engine.last_used.lock().expect("processor idle clock"))
            >= IDLE_LIMIT
    };
    let catalog = || runtime.catalog.lock().expect("runtime catalog");
    let idle = catalog()
        .iter()
        .filter(|(_, slot)| slot.loaded.as_ref().is_some_and(is_idle))
        .map(|(id, _)| id.clone())
        .collect::<Vec<_>>();
    for id in idle {
        let Ok(_lifecycle) = catalog_lane_lock(runtime, &id).try_lock_owned() else {
            continue;
        };
        let Ok(_serving) = lane_serving_gate(runtime, &id).try_write_owned() else {
            continue;
        };
        if !catalog()
            .get(&id)
            .and_then(|slot| slot.loaded.as_ref())
            .is_some_and(is_idle)
        {
            continue;
        }
        let Ok(Some(model)) = begin_unload(runtime, &id) else {
            continue;
        };
        if let Err(error) = unload_embedding_model_blocking(model) {
            tracing::warn!(target: "lifecycle", lane_id = %id, error = %error.message, "idle processor model unload failed");
        }
    }
}

fn calculate_batch(
    calculate: &Calculate,
    batch: TokenBatch,
    mut go_on: impl FnMut() -> bool,
) -> Result<Vectors, WireOperationError> {
    batch
        .items
        .iter()
        .map(|ids| {
            if !go_on() {
                return Err(deadline_error());
            }
            calculate(ids, &mut go_on)
                .map_err(|e| {
                    WireOperationError::from_stable(
                        StableError::engine_crashed(None),
                        e.to_string(),
                    )
                })?
                .ok_or_else(deadline_error)
        })
        .collect()
}

fn expired(deadline: Option<tokio::time::Instant>) -> bool {
    deadline.is_some_and(|deadline| tokio::time::Instant::now() >= deadline)
}

async fn until<T>(
    deadline: Option<tokio::time::Instant>,
    operation: impl std::future::Future<Output = T>,
) -> Result<T, WireOperationError> {
    match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline, operation)
            .await
            .map_err(|_| deadline_error())
            .and_then(|output| {
                if expired(Some(deadline)) {
                    Err(deadline_error())
                } else {
                    Ok(output)
                }
            }),
        None => Ok(operation.await),
    }
}

fn stopped() -> WireOperationError {
    WireOperationError::from_stable(
        StableError::engine_crashed(None),
        "processor inference thread stopped",
    )
}

fn deadline_error() -> WireOperationError {
    WireOperationError::from_stable(
        StableError::deadline_exceeded(),
        "processor inference deadline expired",
    )
    .because(causes::took_too_long())
}
