use super::*;

pub(crate) const PAGE_EXECUTION_LANE: &str = "page.read";
const LAYOUT_SUFFIX: &str = ".layout";

pub(crate) fn layout_lane(catalog_lane: &str) -> String {
    format!("{catalog_lane}{LAYOUT_SUFFIX}")
}

pub(super) fn catalog_lane(lane: &str) -> Option<&str> {
    lane.strip_suffix(LAYOUT_SUFFIX)
}

/// Layout and reading share the file lease, but cache and retire their workers
/// separately so a layout can finish while the reader is busy or unloaded.
pub(crate) fn layout_page(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    raw: Vec<u8>,
    job: &str,
    deadline: tokio::time::Instant,
) -> Result<worker_host::LayoutOutput, WireOperationError> {
    let lane = backend.lane_id(&entry.id);
    let owner = layout_lane(&lane);
    let cache = lane_cache(&state.runtime, &owner);
    let mut cached = cache.blocking_lock();
    if tokio::time::Instant::now() >= deadline {
        return Err(page_read::expired());
    }
    if cached.layout.is_none() {
        cached.layout = Some(track_load(&state.runtime, &owner, || {
            page_read::LayoutHost::load(state, entry, backend)
        })?);
    }
    let host = cached.layout.as_ref().expect("loaded layout host");
    let result = host.run(&lane, raw, job, deadline);
    if result
        .as_ref()
        .is_err_and(|error| error.code == "engine_crashed")
    {
        cached.release(&state.runtime, &owner);
    } else {
        residency::finished(state, owner);
    }
    result
}

pub(crate) struct PageJob<'a> {
    pub task: page_read::Task,
    pub raw: Vec<u8>,
    pub job: &'a str,
    pub deadline: tokio::time::Instant,
}

/// Called only on the blocking pool, with the serving and execution guards.
pub(crate) fn read_page(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    job: PageJob<'_>,
) -> Result<worker_host::PageOutput, WireOperationError> {
    let lane = backend.lane_id(&entry.id);
    let cache = lane_cache(&state.runtime, &lane);
    let mut cached = cache.blocking_lock();
    retire_outdated(state, entry, backend, &lane, &mut cached)?;
    if !catalog_installed(state, entry, &backend.backend)? {
        return Err(catalog_default::missing_install(
            state,
            entry,
            Some(backend),
        ));
    }
    if tokio::time::Instant::now() >= job.deadline {
        return Err(page_read::expired());
    }
    if cached.page.is_none() {
        cached.page = Some(track_load(&state.runtime, &lane, || {
            page_read::Host::load(state, entry, backend)
        })?);
    }
    let host = cached.page.as_ref().expect("loaded page host");
    let result = if tokio::time::Instant::now() >= job.deadline {
        Err(page_read::expired())
    } else {
        host.read(
            &lane,
            job.task.prompt(entry.page.as_ref().expect("page config")),
            backend.max_tokens.expect("page ceiling") as u32,
            job.raw,
            Some(job.job),
            Some(job.deadline),
        )
    };
    if result
        .as_ref()
        .is_err_and(|error| error.code == "engine_crashed")
    {
        // A new worker must pass the page self-check before it reads user data.
        cached.release(&state.runtime, &lane);
    } else {
        residency::finished(state, lane);
    }
    result
}

fn retire_outdated(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    lane: &str,
    cached: &mut Lane,
) -> Result<(), WireOperationError> {
    let (check, _) = page_read::self_check_key(state, entry, backend)?;
    if cached
        .page
        .as_ref()
        .is_some_and(|host| host.check_id != check)
    {
        cached.release(&state.runtime, lane);
    }
    Ok(())
}

pub(crate) async fn revalidate_page(
    state: Arc<ModuleState>,
    entry: catalog::CatalogEntry,
    backend: catalog::CatalogBackend,
) -> Result<(), WireOperationError> {
    if state.runtime.certify_observation
        || page_read::seconds_per_table(&state, &entry, &backend)?.is_some()
    {
        return Ok(());
    }
    let lane = backend.lane_id(&entry.id);
    let gate = lane_serving_gate(&state.runtime, &lane);
    let serving = gate.clone().read_owned().await;
    let execution =
        acquire_lane_execution(&state.runtime, PAGE_EXECUTION_LANE, QueueClass::Bulk, None).await?;
    let permit = acquire_execution_permit(&state.runtime, QueueClass::Bulk, None).await?;
    tokio::task::spawn_blocking(move || {
        let _guards = (execution, permit);
        let cache = lane_cache(&state.runtime, &lane);
        let mut cached = cache.blocking_lock();
        if !catalog_installed(&state, &entry, &backend.backend)?
            || page_read::seconds_per_table(&state, &entry, &backend)?.is_some()
        {
            return Ok(());
        }
        retire_outdated(&state, &entry, &backend, &lane, &mut cached)?;
        if cached.page.is_none() {
            // Foreground cold loads report Loading. A background probe instead
            // lets pages queue behind its execution guard, even during self-check.
            cached.page = Some(page_read::Host::load(&state, &entry, &backend)?);
            set_lane_state(&state.runtime, &lane, ModelRuntimeState::Ready);
        }
        let host = cached.page.as_ref().expect("loaded page host");
        let mut crashed = false;
        if let Err(error) = page_read::measure_if_missing(&state, &entry, &backend, host) {
            crashed = error.code == "engine_crashed";
            tracing::warn!(target: "catalog", lane_id = %lane, code = %error.code,
                error = %error.message, "could not measure page reading speed");
        }
        drop(serving);
        // Pages hold a shared guard while queued as well as running. Keep the
        // host if one is waiting, and let the usual idle sweep handle it later.
        let idle = gate.try_write_owned();
        if crashed || idle.is_ok() {
            cached.release(&state.runtime, &lane);
        } else {
            residency::finished(&state, lane);
        }
        Ok(())
    })
    .await
    .map_err(|error| transient_model_load_error(format!("page load: {error}")))?
}
