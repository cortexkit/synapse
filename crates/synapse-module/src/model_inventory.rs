//! Which models the module has: the ones from its settings, and the catalog
//! lanes that are installed and can run on this computer. Everything that lists
//! or counts models answers from here.

use super::*;
use catalog_default::runnable;

/// The installed catalog backends, read once for an answer about many lanes.
pub(crate) struct Installed(BTreeSet<store::CatalogInstallKey>);

impl Installed {
    pub(crate) fn read(state: &ModuleState) -> Result<Self, WireOperationError> {
        state
            .store
            .catalog_install_keys()
            .map(Self)
            .map_err(catalog_store_error)
    }

    /// Whether the backend is installed from the entry's current files.
    pub(crate) fn current(&self, entry: &catalog::CatalogEntry, backend: &str) -> bool {
        self.0.contains(&store::CatalogInstallKey {
            catalog_id: entry.id.clone(),
            manifest_digest: entry.manifest_digest(),
            backend: backend.into(),
        })
    }

    /// Whether an install from other files than the entry's current ones exists.
    pub(crate) fn stale(&self, entry: &catalog::CatalogEntry) -> bool {
        let manifest = entry.manifest_digest();
        self.0
            .iter()
            .any(|key| key.catalog_id == entry.id && key.manifest_digest != manifest)
    }
}

pub(crate) enum InventoryModel<'a> {
    /// A model from the settings, or an embedding or reranking lane.
    Text(Box<ModelSlotSnapshot>),
    Speech(MediaLane<'a>),
    Page(MediaLane<'a>),
}

/// A speech or page lane has no text-model slot; it owns a worker host.
pub(crate) struct MediaLane<'a> {
    pub(crate) entry: &'a catalog::CatalogEntry,
    pub(crate) backend: &'a catalog::CatalogBackend,
    pub(crate) state: ModelRuntimeState,
}

impl<'a> MediaLane<'a> {
    fn new(
        state: &ModuleState,
        entry: &'a catalog::CatalogEntry,
        backend: &'a catalog::CatalogBackend,
    ) -> Self {
        Self {
            entry,
            backend,
            state: media_jobs::lane_state(&state.runtime, &backend.lane_id(&entry.id)),
        }
    }

    pub(super) fn model(self) -> InventoryModel<'a> {
        if self.entry.task == "read_page" {
            InventoryModel::Page(self)
        } else {
            InventoryModel::Speech(self)
        }
    }
}

impl InventoryModel<'_> {
    pub(crate) fn model_id(&self) -> String {
        match self {
            Self::Text(slot) => slot.spec.model_id.clone(),
            Self::Speech(lane) | Self::Page(lane) => lane.backend.lane_id(&lane.entry.id),
        }
    }
}

/// Every model the module has now, in no particular order. Never waits for an
/// engine that is busy.
pub(crate) fn inventory<'a>(
    state: &'a ModuleState,
    installed: &Installed,
    include_preview: bool,
) -> Result<Vec<InventoryModel<'a>>, WireOperationError> {
    // A download can be committed before its own task registers the new lanes.
    register_installed_lanes(state, installed)?;
    let available = |entry: &catalog::CatalogEntry, backend: &catalog::CatalogBackend| {
        backend.visible(entry, include_preview)
            && installed.current(entry, &backend.backend)
            && runnable(state, entry, backend)
    };
    let slots = state
        .runtime
        .catalog
        .lock()
        .expect("runtime catalog")
        .values()
        .map(ModelSlot::snapshot)
        .collect::<Vec<_>>();
    let mut models = slots
        .into_iter()
        .filter(|slot| {
            resolved_catalog_lane(&state.runtime, &slot.spec.model_id)
                .is_none_or(|(entry, backend)| available(entry, backend))
        })
        .map(|slot| InventoryModel::Text(Box::new(slot)))
        .collect::<Vec<_>>();
    for entry in &state.runtime.release_catalog.models {
        if !matches!(entry.task.as_str(), "transcribe" | "read_page") {
            continue;
        }
        for backend in &entry.backends {
            if available(entry, backend) {
                models.push(MediaLane::new(state, entry, backend).model());
            }
        }
    }
    Ok(models)
}

/// The one model with this id, or `None` if the module doesn't have it.
pub(crate) fn inventory_model<'a>(
    state: &'a ModuleState,
    model_id: &str,
) -> Result<Option<InventoryModel<'a>>, WireOperationError> {
    let media = resolved_catalog_lane(&state.runtime, model_id)
        .filter(|(entry, _)| matches!(entry.task.as_str(), "transcribe" | "read_page"));
    if let Some((entry, backend)) = media {
        let available =
            runnable(state, entry, backend) && catalog_installed(state, entry, &backend.backend)?;
        return Ok(available.then(|| MediaLane::new(state, entry, backend).model()));
    }
    Ok(model_slot_snapshot(&state.runtime, model_id)
        .map(|slot| InventoryModel::Text(Box::new(slot))))
}

pub(crate) fn sync_installed_catalog_slots(state: &ModuleState) -> Result<(), WireOperationError> {
    register_installed_lanes(state, &Installed::read(state)?)
}

/// Gives each installed embedding and reranking lane its model slot.
fn register_installed_lanes(
    state: &ModuleState,
    installed: &Installed,
) -> Result<(), WireOperationError> {
    for entry in &state.runtime.release_catalog.models {
        if matches!(entry.task.as_str(), "transcribe" | "read_page") {
            continue;
        }
        for backend in &entry.backends {
            let id = backend.lane_id(&entry.id);
            if !installed.current(entry, &backend.backend)
                || !runnable(state, entry, backend)
                || model_slot_snapshot(&state.runtime, &id).is_some()
            {
                continue;
            }
            let mut spec = catalog_lane_spec(state, entry, backend, false)?;
            // Unloaded rows expose the fingerprint declared by the catalog backend.
            // Loading recomputes it from verified artifact and tokenizer bytes and
            // rejects a different value before invoking the engine.
            spec.fingerprint = Fingerprint(backend.fingerprint.clone());
            register_runtime_catalog_model(&state.runtime, spec)?;
        }
    }
    Ok(())
}
