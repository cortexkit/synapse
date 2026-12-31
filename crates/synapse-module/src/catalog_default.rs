use super::*;
use catalog::DefaultSelection;

#[cfg(test)]
#[path = "catalog_default_tests.rs"]
mod tests;

type Lane<'a> = (&'a catalog::CatalogEntry, &'a catalog::CatalogBackend);

fn task_entries(
    state: &ModuleState,
    task: ModelTask,
) -> impl Iterator<Item = &catalog::CatalogEntry> + Clone {
    state
        .runtime
        .release_catalog
        .models
        .iter()
        .filter(move |entry| entry.task == task.as_str())
}

fn default_lanes(state: &ModuleState, task: ModelTask) -> impl Iterator<Item = Lane<'_>> {
    let entries = task_entries(state, task);
    let lanes = entries
        .clone()
        .filter(|entry| entry.default_for_task)
        .chain(entries.filter(|entry| !entry.default_for_task))
        .flat_map(|entry| {
            entry
                .backends_in_preference_order()
                .map(move |row| (entry, row))
        });
    let fallback = task_entries(state, task)
        .flat_map(|entry| {
            entry
                .backends_in_preference_order()
                .map(move |row| (entry, row))
        })
        .filter(|(_, row)| row.default_selection == DefaultSelection::Fallback);
    lanes
        .filter(|(_, row)| row.default_selection == DefaultSelection::Normal)
        .chain(fallback)
}

pub(super) fn catalog_default_mark(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    platform: synapse_core::Platform,
) -> bool {
    if entry.default_for_task {
        return true;
    }
    if !entry
        .backends
        .iter()
        .any(|b| b.default_selection == DefaultSelection::Fallback)
    {
        return false;
    }
    default_lanes(state, ModelTask::Embed)
        .find(|(e, b)| {
            b.visible(e, false)
                && catalog_lane_backend_reason(&state.runtime, e, b, platform).is_none()
        })
        .is_some_and(|(first, _)| first.id == entry.id)
}

/// Whether this computer can serve the lane. A usable backend isn't enough: a
/// GPU can have room for one model and not for another.
pub(super) fn runnable(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
) -> bool {
    catalog_lane_backend_reason(
        &state.runtime,
        entry,
        backend,
        synapse_core::Platform::current(),
    )
    .is_none()
}

/// Choose the catalog lane that serves a request. `None` means that the request
/// names a model from the settings. A lane has one fingerprint, so its id is all
/// that later steps need.
///
/// A request handler asks this once, before it does anything with a model, and
/// every later step names the chosen lane. A download that finishes in between
/// changes which lane is the default; a second choice could then answer the
/// tokens of one model with another.
pub(super) fn chosen_lane(
    state: &ModuleState,
    model: Option<&str>,
    task: ModelTask,
    required: Option<&str>,
    target: Option<&str>,
) -> Result<Option<String>, WireOperationError> {
    if model.is_some_and(|id| !state.runtime.release_catalog.is_reserved_id(id)) {
        return Ok(None);
    }
    let (entry, backend) = select_requested(state, model, task, required, target)?;
    Ok(Some(backend.lane_id(&entry.id)))
}

/// Write the chosen lane into the request itself, so that no later step can
/// choose again, and hold off a Neural Engine pause while the request runs.
pub(super) fn pin_request(
    state: &ModuleState,
    task: ModelTask,
    model: &mut Option<String>,
    required: Option<&str>,
    target: Option<&str>,
) -> Result<Option<tokio::sync::OwnedRwLockReadGuard<()>>, WireOperationError> {
    if let Some(lane) = chosen_lane(state, model.as_deref(), task, required, target)? {
        *model = Some(lane);
    }
    match model.as_deref() {
        Some(lane) => lane_pause::admit(&state.runtime, lane),
        None => Ok(None),
    }
}

/// The lane for a request that names a catalog model, a lane, or no model.
pub(super) fn select_requested<'a>(
    state: &'a ModuleState,
    requested: Option<&str>,
    task: ModelTask,
    required: Option<&str>,
    target: Option<&str>,
) -> Result<Lane<'a>, WireOperationError> {
    match requested {
        Some(id) => select_named(state, id, task, required, target),
        None => select(state, task, required, target, |entry, backend| {
            catalog_installed(state, entry, &backend.backend)
        })?
        .ok_or_else(|| missing_default(state, task)),
    }
}

/// Select the lane for an omitted model without loading it or running a self-check.
fn select<'a>(
    state: &'a ModuleState,
    task: ModelTask,
    required: Option<&str>,
    target: Option<&str>,
    installed: impl Fn(
        &catalog::CatalogEntry,
        &catalog::CatalogBackend,
    ) -> Result<bool, WireOperationError>,
) -> Result<Option<Lane<'a>>, WireOperationError> {
    if task == ModelTask::Generate {
        return Ok(None);
    }
    let fingerprint = required.or(target);
    if !required.zip(target).is_some_and(|(r, t)| r != t) {
        for (entry, backend) in default_lanes(state, task) {
            if fingerprint.is_none_or(|f| f == backend.fingerprint)
                && runnable(state, entry, backend)
                && installed(entry, backend)?
            {
                return Ok(Some((entry, backend)));
            }
        }
    }
    if let Some(fingerprint) = fingerprint {
        return Err(catalog_wire_error(
            "substitution_rejected",
            json!({"lane_id":null,"required_fingerprint":fingerprint}),
            "catalog fingerprints cannot be substituted",
        ));
    }
    Ok(None)
}

/// Name the model to download for a task with nothing installed. Only a model
/// that this machine can run is worth downloading, since `models.download`
/// refuses the others; the catalog default comes first.
fn missing_default(state: &ModuleState, task: ModelTask) -> WireOperationError {
    let entries = task_entries(state, task);
    let Some(default) = entries.clone().find(|entry| entry.default_for_task) else {
        return crate::catalog_runtime::catalog_unknown_error(task.as_str())
            .because(causes::no_model_for_task(task));
    };
    if let Some((entry, backend)) =
        default_lanes(state, task).find(|(entry, backend)| runnable(state, entry, backend))
    {
        return missing_install_for_request(state, entry, Some(backend), Some(task));
    }
    catalog_backend_unavailable(state, default, None)
}

fn select_named<'a>(
    state: &'a ModuleState,
    requested: &str,
    task: ModelTask,
    required: Option<&str>,
    target: Option<&str>,
) -> Result<Lane<'a>, WireOperationError> {
    let (entry, pinned) = state
        .runtime
        .release_catalog
        .resolve_reserved(requested)
        .ok_or_else(|| catalog_unknown(requested))?;
    let pinned_backend = pinned
        .map(|selector| {
            entry
                .backend(selector)
                .ok_or_else(|| catalog_unknown(requested))
        })
        .transpose()?;
    if entry.task != task.as_str() {
        return Err(catalog_wire_error(
            "invalid_request",
            json!({"catalog_id":entry.id,"requested_task":task.as_str(),"catalog_task":entry.task}),
            "catalog task does not match request",
        ));
    }
    let fingerprint = required.or(target);
    let matched = fingerprint.map(|f| entry.backends.iter().find(|b| b.fingerprint == f));
    if matched.is_some_and(|b| b.is_none())
        || pinned_backend.is_some_and(|b| fingerprint.is_some_and(|f| f != b.fingerprint))
        || required.zip(target).is_some_and(|(r, t)| r != t)
    {
        return Err(catalog_wire_error(
            "substitution_rejected",
            json!({"lane_id":pinned_backend.map(|b| b.lane_id(&entry.id)),"required_fingerprint":fingerprint}),
            "catalog fingerprints cannot be substituted",
        ));
    }
    let mut selected = pinned_backend.or(matched.flatten());
    if selected.is_none() {
        // An installed lane comes first. A new driver can make a better one
        // runnable whose install only the next download adds.
        for backend in entry.backends_in_preference_order() {
            if runnable(state, entry, backend) {
                let installed = catalog_installed(state, entry, &backend.backend)?;
                if installed || selected.is_none() {
                    selected = Some(backend);
                }
                if installed {
                    break;
                }
            }
        }
    }
    let backend = selected.ok_or_else(|| catalog_backend_unavailable(state, entry, None))?;
    if !runnable(state, entry, backend) {
        return Err(catalog_backend_unavailable(state, entry, Some(backend)));
    }
    Ok((entry, backend))
}

pub(super) fn missing_install(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: Option<&catalog::CatalogBackend>,
) -> WireOperationError {
    missing_install_for_request(state, entry, backend, None)
}

fn missing_install_for_request(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: Option<&catalog::CatalogBackend>,
    default_task: Option<ModelTask>,
) -> WireOperationError {
    let job = match catalog_downloads::active_entry_download(
        state,
        entry,
        backend.map(|b| b.backend.as_str()),
    ) {
        Ok(job) => job,
        Err(error) => return error,
    };
    let cause = match default_task {
        _ if job.is_some() => Some(causes::model_downloading(entry.into())),
        Some(task) => causes::no_model_for_task(task),
        None => Some(causes::model_not_downloaded(entry.into())),
    };
    catalog_wire_error(
        "model_not_installed",
        json!({"catalog_id":entry.id,"lane_id":backend.map(|b| b.lane_id(&entry.id)),"download_op":"models.download","download_job_id":job.map(|j| j.job_id)}),
        "install this model with models.download",
    )
    .because(cause)
}

pub(super) fn mark_list_defaults(
    state: &ModuleState,
    installed: &Installed,
    rows: &mut [Value],
    include_preview: bool,
) -> Result<(), WireOperationError> {
    for task in [ModelTask::Embed, ModelTask::Rerank, ModelTask::ReadPage] {
        let lane = select(state, task, None, None, |entry, backend| {
            Ok(backend.visible(entry, include_preview)
                && installed.current(entry, &backend.backend))
        })?;
        if let Some((entry, backend)) = lane {
            let lane = backend.lane_id(&entry.id);
            if let Some(row) = rows.iter_mut().find(|row| row["model_id"] == lane) {
                row["default_for_task"] = json!(task.as_str());
            }
        }
    }
    Ok(())
}
