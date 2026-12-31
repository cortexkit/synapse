use super::*;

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
    let (check, _) = page_read::self_check_key(state, entry, backend)?;
    if cached
        .page
        .as_ref()
        .is_some_and(|host| host.check_id != check)
    {
        cached.release(&state.runtime, &lane);
    }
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
