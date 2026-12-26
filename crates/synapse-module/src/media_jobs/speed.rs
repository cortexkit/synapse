use super::*;

/// A model that was removed after its self-check isn't measured any more.
pub(crate) fn while_installed(
    state: &ModuleState,
    entry: &catalog::CatalogEntry,
    backend: &catalog::CatalogBackend,
    measure: impl FnOnce() -> Option<Duration>,
) -> Option<Duration> {
    if state.runtime.certify_observation
        || !catalog_installed(state, entry, &backend.backend).ok()?
    {
        return None;
    }
    measure()
}
