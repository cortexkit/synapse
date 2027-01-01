use synapse_core::{PageBlockKind, PAGE_LAYOUT_FORMAT};
use worker_host::{LayoutOutput, WorkerEngine, WorkerHostError};

use super::*;

pub(super) const FIXTURE: &[u8] = include_bytes!("layout-check.png");
const REVISION: &str = "page-layout-v1";
const WIDTH: u32 = 1101;
const HEIGHT: u32 = 1557;
const EXPECTED: &[(PageBlockKind, [u32; 4])] = &[
    (PageBlockKind::Title, [96, 98, 260, 141]),
    (PageBlockKind::Text, [94, 156, 469, 225]),
    (PageBlockKind::Table, [98, 229, 644, 395]),
    (PageBlockKind::Table, [98, 401, 1002, 839]),
    (PageBlockKind::Text, [94, 847, 1004, 946]),
    (PageBlockKind::Text, [95, 952, 719, 989]),
];

#[derive(Deserialize)]
struct Params {
    image: Picture,
    model: Option<String>,
    deadline_ms: Option<u64>,
    max_queue_ms: Option<u64>,
}

pub(crate) async fn handle(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let started = Deadline::now();
    let params = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid page.layout params: {error}"),
            )
        }
    };
    match layout(&state, params, started).await {
        Ok(payload) => result_outcome(payload),
        Err(error) => result_outcome(error_payload(&state, error)),
    }
}

async fn layout(
    state: &Arc<ModuleState>,
    params: Params,
    started: Deadline,
) -> Result<Value, WireOperationError> {
    let raw = params.image.decode()?;
    let deadline = started + Duration::from_millis(params.deadline_ms.unwrap_or(30_000));
    let (entry, backend) = select_lane(state, params.model.as_deref())?;
    let layout_file = asset(state, entry, backend)?;
    let fingerprint = fingerprint(layout_file);
    let lane = backend.lane_id(&entry.id);
    check_loading(state, &media_jobs::layout_lane(&lane), &lane)?;
    let job = state
        .runtime
        .activity_telemetry
        .next_inline_job_id(state.module_generation);
    let admission = state.runtime.admit_inline_until(
        &lane,
        Some(&job),
        QueueClass::Bulk,
        raw.len() as u64,
        deadline,
        params.max_queue_ms,
    )?;
    let deadline = admission.deadline();
    // Both operations keep their catalog files alive. Layout uses the CPU and
    // must not take the graphics execution permit or wait on the reader's host.
    let serving = acquire_lane_serving(&state.runtime, &lane, Some(deadline)).await?;
    let execution = acquire_lane_execution(
        &state.runtime,
        "page.layout",
        QueueClass::Bulk,
        Some(deadline),
    )
    .await?;
    let activity = state.runtime.activity_telemetry.begin(&lane);
    let (call_state, entry, backend) = (state.clone(), entry.clone(), backend.clone());
    let handle = tokio::task::spawn_blocking(move || {
        let _guards = (admission, serving, execution, activity);
        let output = media_jobs::layout_page(&call_state, &entry, &backend, raw, &job, deadline)?;
        Ok(page_envelope(
            &call_state,
            &backend,
            fingerprint,
            json!({
                "blocks": output.blocks, "image": {"width": output.width, "height": output.height},
            }),
        ))
    });
    wait_for_page(deadline, handle).await
}

fn asset<'a>(
    state: &ModuleState,
    entry: &'a catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> Result<&'a catalog::CatalogFile, WireOperationError> {
    entry
        .backend_files(&backend.backend)
        .get("layout")
        .copied()
        .ok_or_else(|| catalog_backend_unavailable(state, entry, Some(backend)))
}

fn fingerprint(file: &catalog::CatalogFile) -> Fingerprint {
    let key =
        catalog::jcs(&json!([REVISION, file.sha256])).expect("layout fingerprint key serializes");
    Fingerprint(sha256_hex(key.as_bytes()))
}

pub(crate) struct LayoutHost {
    worker: WorkerEngine,
    model: LoadedModel,
}

impl LayoutHost {
    pub(crate) fn load(
        state: &ModuleState,
        entry: &catalog::CatalogEntry,
        backend: &catalog::CatalogBackend,
    ) -> Result<Self, WireOperationError> {
        let (_install, _load) = catalog_disk::begin_catalog_load(state, entry, backend)?;
        let file = asset(state, entry, backend)?;
        let lane = backend.lane_id(&entry.id);
        let (worker, model) = Self::load_worker(state, entry, backend, file, &lane)?;
        let host = Self { worker, model };
        let check = host
            .worker
            .layout_page_with_job(&host.model, FIXTURE.to_vec(), None, None);
        let reason = match check {
            Ok(output) if matches_fixture(&output) => return Ok(host),
            Ok(_) => "numerical_mismatch",
            Err(WorkerHostError::WorkerErr { .. }) => "fixture_inference_failed",
            Err(error) => return Err(worker_error(error, &lane)),
        };
        Err(catalog_self_check_failed(
            entry,
            backend,
            &fingerprint(file).0,
            &json!(reason),
        ))
    }

    fn load_worker(
        state: &ModuleState,
        entry: &catalog::CatalogEntry,
        backend: &catalog::CatalogBackend,
        file: &catalog::CatalogFile,
        lane: &str,
    ) -> Result<(WorkerEngine, LoadedModel), WireOperationError> {
        #[cfg(all(test, unix))]
        if let Some(loader) = state.runtime.media.layout_loader.lock().unwrap().clone() {
            return Ok(loader(state, lane));
        }
        let path = host::locate(state, entry, backend, file)?;
        let worker = host::new_worker(state, entry, backend, &media_jobs::layout_lane(lane))?;
        let artifact = ValidatedArtifact {
            digest: file.sha256.clone(),
            format: PAGE_LAYOUT_FORMAT.into(),
        };
        let mut config = RuntimeConfig {
            values: BTreeMap::from([("artifact_path".into(), path.to_string_lossy().into_owned())]),
        };
        tell_checked_files(state, entry, backend, &mut config);
        let model = worker
            .load_page_model(&artifact, &config)
            .map_err(|error| worker_error(error, lane))?;
        Ok((worker, model))
    }

    pub(crate) fn run(
        &self,
        lane: &str,
        raw: Vec<u8>,
        job: &str,
        deadline: Deadline,
    ) -> Result<LayoutOutput, WireOperationError> {
        self.worker
            .layout_page_with_job(&self.model, raw, Some(job), Some(deadline))
            .map_err(|error| worker_error(error, lane))
    }

    pub(crate) fn unload(self) -> Result<(), WireOperationError> {
        // The files can only be removed once the worker has exited.
        self.worker
            .shutdown_for_pause()
            .map_err(|error| transient_model_load_error(error.to_string()))
    }
}

fn matches_fixture(output: &LayoutOutput) -> bool {
    output.width == WIDTH
        && output.height == HEIGHT
        && output.blocks.len() == EXPECTED.len()
        && output
            .blocks
            .iter()
            .zip(EXPECTED)
            .all(|(block, (kind, bounds))| {
                block.kind == *kind
                    && block
                        .bounds
                        .iter()
                        .zip(bounds)
                        .zip([WIDTH, HEIGHT, WIDTH, HEIGHT])
                        .all(|((&got, &want), dimension)| got.abs_diff(want) * 100 <= dimension)
            })
}
