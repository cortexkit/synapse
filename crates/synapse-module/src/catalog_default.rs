use super::*;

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

/// Whether this computer can serve the lane. A usable backend isn't enough: a
/// GPU can have room for one model and not for another.
fn runnable(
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

/// Select the lane for an omitted model without loading it or running a self-check.
pub(super) fn select<'a>(
    state: &'a ModuleState,
    task: ModelTask,
    required: Option<&str>,
    target: Option<&str>,
) -> Result<Option<Lane<'a>>, WireOperationError> {
    if task == ModelTask::Generate {
        return Ok(None);
    }
    let fingerprint = required.or(target);
    if !required.zip(target).is_some_and(|(r, t)| r != t) {
        let entries = task_entries(state, task);
        let preferred = entries.clone().filter(|entry| entry.default_for_task);
        for entry in preferred.chain(entries.filter(|entry| !entry.default_for_task)) {
            for backend in entry.backends_in_preference_order() {
                if fingerprint.is_none_or(|f| f == backend.fingerprint)
                    && runnable(state, entry, backend)
                    && current_catalog_install(state, entry, &backend.backend)?.is_some()
                {
                    return Ok(Some((entry, backend)));
                }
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
pub(super) fn missing_default(state: &ModuleState, task: ModelTask) -> WireOperationError {
    let entries = task_entries(state, task);
    let Some(default) = entries.clone().find(|entry| entry.default_for_task) else {
        return catalog_unknown(task.as_str());
    };
    for entry in std::iter::once(default).chain(entries.filter(|e| !e.default_for_task)) {
        if let Some(backend) = entry
            .backends_in_preference_order()
            .find(|b| runnable(state, entry, b))
        {
            return missing_install(state, entry, Some(backend));
        }
    }
    catalog_backend_unavailable(state, default, None)
}

pub(super) fn select_named<'a>(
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
                let installed = current_catalog_install(state, entry, &backend.backend)?.is_some();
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
    let job = match state
        .store
        .active_download_job(&catalog_request_digest(entry))
    {
        Ok(job) => job,
        Err(error) => return catalog_store_error(error),
    };
    catalog_wire_error(
        "model_not_installed",
        json!({"catalog_id":entry.id,"lane_id":backend.map(|b| b.lane_id(&entry.id)),"download_op":"models.download","download_job_id":job.map(|j| j.job_id)}),
        "install this model with models.download",
    )
}

pub(super) fn mark_list_defaults(
    state: &ModuleState,
    rows: &mut [Value],
) -> Result<(), WireOperationError> {
    for task in [ModelTask::Embed, ModelTask::Rerank] {
        if let Some((entry, backend)) = select(state, task, None, None)? {
            let lane = backend.lane_id(&entry.id);
            if let Some(row) = rows.iter_mut().find(|row| row["model_id"] == lane) {
                row["default_for_task"] = json!(task.as_str());
            }
        }
    }
    Ok(())
}
