use super::*;
use std::time::{Instant, SystemTime};

/// Called once at the end of startup, before requests can remove cached files.
pub(super) fn rediscover_models(state: &Arc<ModuleState>) {
    if !state.store.needs_model_rediscovery() {
        return;
    }
    let mut retry = false;
    for entry in &state.runtime.release_catalog.models {
        let result = (|| {
            if !catalog_download_job::download_files_are_cached(state, entry)
                .map_err(|error| error.to_string())?
            {
                return Ok(());
            }
            let admission =
                admit_catalog_download(state, &entry.id, None).map_err(|error| error.message)?;
            start_admitted_catalog_download(state.clone(), admission);
            Ok::<_, String>(())
        })();
        if let Err(error) = result {
            retry = true;
            tracing::warn!(target: "maintenance", catalog_id = %entry.id, %error,
                "could not start checking the cached model after replacing the database");
        }
    }
    if !retry {
        if let Err(error) = state.store.finish_model_rediscovery() {
            tracing::warn!(target: "maintenance", %error, "could not remove the marker to find cached models");
        }
    }
}

pub(super) fn hourly_check_due(last_check: &mut Instant, now: Instant) -> bool {
    if now.duration_since(*last_check) < Duration::from_secs(60 * 60) {
        return false;
    }
    *last_check = now;
    true
}

/// Runs on the maintenance thread, never replacing a store that is in use.
pub(super) fn maintain(state: &ModuleState, check_due: bool) {
    if check_due {
        if let Err(error) = state.store.check_integrity() {
            if should_exit(&error) {
                tracing::error!(target: "maintenance", %error,
                    "the database is damaged; exiting so the engine can start again");
                std::process::exit(1);
            }
            tracing::warn!(target: "maintenance", %error, "could not check the database for damage");
        }
    }
    prune(state, SystemTime::now());
}

fn should_exit(error: &cortexkit_store::StoreError) -> bool {
    error.is_damaged()
}

pub(super) fn prune(state: &ModuleState, now: SystemTime) {
    match state.store.prune_replaced_store(now) {
        Ok(true) => state.runtime.findings_changed.notify_one(),
        Ok(false) => {}
        Err(error) => {
            tracing::warn!(target: "maintenance", %error, "could not delete the old damaged database")
        }
    }
}

#[cfg(test)]
mod tests;
