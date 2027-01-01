use super::*;
use base64::{engine::general_purpose::STANDARD, Engine as _};
use synapse_core::{
    ERR_DEADLINE_EXCEEDED, ERR_PAGE_IMAGE_PIXELS, ERR_PAGE_IMAGE_UNREADABLE, PAGE_MAX_IMAGE_BYTES,
    PAGE_MAX_IMAGE_PIXELS,
};
use tokio::time::Instant as Deadline;

mod dialect;
mod host;
mod layout;
mod speed;
#[cfg(test)]
mod tests;
pub(super) use host::{program, self_check_key, Host};
pub(super) use layout::{handle as handle_layout, LayoutHost};
pub(crate) use speed::{measure_if_missing, seconds_per_table};

#[derive(Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Task {
    #[default]
    Text,
    Table,
    Formula,
}

impl Task {
    pub(super) fn prompt(self, page: &catalog::PageReading) -> &str {
        match self {
            Self::Text => &page.text_prompt,
            Self::Table => &page.table_prompt,
            Self::Formula => &page.formula_prompt,
        }
    }
}

#[derive(Deserialize)]
struct Params {
    image: Picture,
    #[serde(default)]
    task: Task,
    model: Option<String>,
    deadline_ms: Option<u64>,
    max_queue_ms: Option<u64>,
}

#[derive(Deserialize)]
struct Picture {
    mime: String,
    data: String,
}

fn image_error(reason: &str) -> WireOperationError {
    catalog_wire_error(
        "invalid_request",
        json!({"reason":reason}),
        "invalid page image",
    )
}

fn size_error(unit: &str, max: u64, size: u64) -> WireOperationError {
    catalog_wire_error(
        "request_too_large",
        json!({(format!("max_{unit}")):max, (unit):size}),
        "page image exceeds the size limit",
    )
}

impl Picture {
    fn decode(self) -> Result<Vec<u8>, WireOperationError> {
        if !matches!(
            self.mime.as_str(),
            "image/png" | "image/jpeg" | "image/webp"
        ) {
            return Err(image_error("image_type"));
        }
        // Check the decoded length before allocating a buffer. STANDARD
        // separately validates the alphabet and padding on accepted sizes.
        let unpadded = self.data.trim_end_matches('=').len() as u64;
        if self.data.len() as u64 - unpadded > 2 {
            return Err(image_error("image_unreadable"));
        }
        let size = unpadded.saturating_mul(6) / 8;
        if size > PAGE_MAX_IMAGE_BYTES as u64 {
            return Err(size_error("bytes", PAGE_MAX_IMAGE_BYTES as u64, size));
        }
        let bytes = STANDARD
            .decode(self.data)
            .map_err(|_| image_error("image_unreadable"))?;
        let signature = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            Some("image/png")
        } else if bytes.starts_with(b"\xff\xd8\xff") {
            Some("image/jpeg")
        } else if bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP") {
            Some("image/webp")
        } else {
            None
        };
        match signature {
            Some(mime) if mime == self.mime => Ok(bytes),
            Some(_) => Err(image_error("image_type")),
            None => Err(image_error("image_unreadable")),
        }
    }
}

pub(super) async fn handle(state: Arc<ModuleState>, params: Value) -> HandlerOutcome {
    let started = Deadline::now();
    let params = match serde_json::from_value(params) {
        Ok(params) => params,
        Err(error) => {
            return channel_error(
                "invalid_request",
                format!("invalid page.read params: {error}"),
            )
        }
    };
    match read(&state, params, started).await {
        Ok(payload) => result_outcome(payload),
        Err(error) => result_outcome(error_payload(&state, error)),
    }
}

async fn read(
    state: &Arc<ModuleState>,
    params: Params,
    started: Deadline,
) -> Result<Value, WireOperationError> {
    let raw = params.image.decode()?;
    let deadline = started + Duration::from_millis(params.deadline_ms.unwrap_or(60_000));
    let (entry, backend) = select_lane(state, params.model.as_deref())?;
    let lane = backend.lane_id(&entry.id);
    check_loading(state, &lane, &lane)?;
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
    let serving = acquire_lane_serving(&state.runtime, &lane, Some(deadline)).await?;
    // Both page-reading models share the graphics card. Only one may run, even
    // when the next request selects a different model.
    let execution = acquire_lane_execution(
        &state.runtime,
        media_jobs::PAGE_EXECUTION_LANE,
        QueueClass::Bulk,
        Some(deadline),
    )
    .await?;
    let permit = acquire_execution_permit(&state.runtime, QueueClass::Bulk, Some(deadline)).await?;
    let activity = state.runtime.activity_telemetry.begin(&lane);
    let (call_state, entry, backend) = (state.clone(), entry.clone(), backend.clone());
    let task = params.task;
    let handle = tokio::task::spawn_blocking(move || {
        let _guards = (admission, serving, execution, permit, activity);
        if Deadline::now() >= deadline {
            return Err(expired());
        }
        let output = media_jobs::read_page(
            &call_state,
            &entry,
            &backend,
            media_jobs::PageJob {
                task,
                raw,
                job: &job,
                deadline,
            },
        )?;
        let (text, empty) = dialect::project(task, &output.text);
        call_state
            .runtime
            .activity_telemetry
            .record_completed_tokens(output.n_gen.into());
        Ok(page_envelope(
            &call_state,
            &backend,
            Fingerprint(backend.fingerprint.clone()),
            json!({
                "text":text, "finish":output.finish, "empty":empty,
                "image":{"width":output.width, "height":output.height}, "n_gen":output.n_gen,
            }),
        ))
    });
    wait_for_page(deadline, handle).await
}

fn select_lane<'a>(
    state: &'a Arc<ModuleState>,
    model: Option<&str>,
) -> Result<(&'a catalog::CatalogEntry, &'a catalog::CatalogBackend), WireOperationError> {
    backend_availability::look_again(state);
    let (entry, backend) =
        match catalog_default::select_requested(state, model, ModelTask::ReadPage, None, None) {
            Ok(lane) => lane,
            Err(error) if error.code == "unknown_model" => {
                return Err(catalog_wire_error(
                    "model_not_installed",
                    json!({"model_id":model}),
                    "page model is not installed",
                )
                .because(model.map(causes::model_unknown)));
            }
            Err(error) => return Err(error),
        };
    if !catalog_installed(state, entry, &backend.backend)? {
        return Err(catalog_default::missing_install(
            state,
            entry,
            Some(backend),
        ));
    }
    Ok((entry, backend))
}

fn check_loading(
    state: &ModuleState,
    cache_lane: &str,
    lane: &str,
) -> Result<(), WireOperationError> {
    if matches!(
        media_jobs::lane_state(&state.runtime, cache_lane),
        ModelRuntimeState::Loading
    ) {
        let mut error = WireOperationError::from_stable(
            StableError::model_loading(Some(250)),
            "page model is loading",
        );
        error.details = Some(json!({"lane_id":lane}));
        return Err(error);
    }
    Ok(())
}

fn page_envelope(
    state: &ModuleState,
    backend: &catalog::CatalogBackend,
    fingerprint: Fingerprint,
    payload: Value,
) -> Value {
    let envelope = ResponseEnvelope {
        fingerprint,
        table_epoch: FROZEN_TABLE_EPOCH,
        dims: 0,
        provenance: ResponseProvenance {
            engine: page_engine_identity(&backend.backend),
            owned_decode: Default::default(),
        },
        module_generation: state.module_generation,
        equivalent_to: Vec::new(),
        payload,
    };
    serde_json::to_value(envelope).expect("page envelope serializes")
}

async fn wait_for_page(
    deadline: Deadline,
    handle: tokio::task::JoinHandle<Result<Value, WireOperationError>>,
) -> Result<Value, WireOperationError> {
    let result = tokio::time::timeout_at(deadline, handle)
        .await
        .map_err(|_| expired())?;
    if Deadline::now() >= deadline {
        return Err(expired());
    }
    result.map_err(|error| {
        WireOperationError::from_stable(
            StableError::engine_crashed(Some(100)),
            format!("page owner join failed: {error}"),
        )
    })?
}

pub(super) fn expired() -> WireOperationError {
    WireOperationError::from_stable(
        StableError::deadline_exceeded(),
        "page reading deadline expired",
    )
    .because(causes::took_too_long())
}

fn worker_error(error: worker_host::WorkerHostError, lane: &str) -> WireOperationError {
    if let worker_host::WorkerHostError::WorkerErr { code, msg } = &error {
        if code == ERR_DEADLINE_EXCEEDED {
            return expired();
        }
        if code == ERR_PAGE_IMAGE_UNREADABLE {
            return image_error(code);
        }
        if code == ERR_PAGE_IMAGE_PIXELS {
            if let Ok(pixels) = msg.parse::<u64>() {
                return size_error("pixels", PAGE_MAX_IMAGE_PIXELS, pixels);
            }
        }
    }
    worker_error::worker_error_to_wire(
        error.to_engine_error(EngineErrorStage::Inference),
        Some(lane),
    )
}

pub(super) fn model_row(lane: &MediaLane<'_>) -> Value {
    json!({"model_id":lane.backend.lane_id(&lane.entry.id),"task":"read_page", "engine":lane.backend.engine,
        "state":model_runtime_state_name(&lane.state),"device_class":lane.backend.backend,
        "max_tokens":lane.backend.max_tokens})
}
