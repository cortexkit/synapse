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

fn runnable(state: &ModuleState, backend: &catalog::CatalogBackend) -> bool {
    catalog_backend_reason(
        &state.runtime,
        &backend.backend,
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
            for backend in &entry.backends {
                if fingerprint.is_none_or(|f| f == backend.fingerprint)
                    && runnable(state, backend)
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

pub(super) fn missing_default(state: &ModuleState, task: ModelTask) -> WireOperationError {
    let Some(entry) = task_entries(state, task).find(|entry| entry.default_for_task) else {
        return catalog_unknown(task.as_str());
    };
    missing_install(
        state,
        entry,
        entry.backends.iter().find(|b| runnable(state, b)),
    )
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
        json!({"catalog_id":entry.id,"lane_id":backend.map(|b| catalog::lane_id(&entry.id,&b.backend)),"download_op":"models.download","download_job_id":job.map(|j| j.job_id)}),
        "install this model with models.download",
    )
}

pub(super) fn mark_list_defaults(
    state: &ModuleState,
    rows: &mut [Value],
) -> Result<(), WireOperationError> {
    for task in [ModelTask::Embed, ModelTask::Rerank] {
        if let Some((entry, backend)) = select(state, task, None, None)? {
            let lane = catalog::lane_id(&entry.id, &backend.backend);
            if let Some(row) = rows.iter_mut().find(|row| row["model_id"] == lane) {
                row["default_for_task"] = json!(task.as_str());
            }
        }
    }
    Ok(())
}
