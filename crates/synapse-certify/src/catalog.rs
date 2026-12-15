//! Hardware cells derived from catalog declarations, without module dependencies.
use std::collections::BTreeMap;

/// Hardware rows and the catalog backend each certifies. Models are not a row
/// property: adding or removing a catalog backend changes the required cells.
pub const ROW_BACKENDS: [(&str, &str); 8] = [
    ("vulkan-windows-amd", "vulkan"),
    ("vulkan-linux-amd", "vulkan"),
    ("vulkan-linux-nvidia", "vulkan"),
    ("vulkan-windows-nvidia", "vulkan"),
    ("cuda-linux-nvidia", "cuda"),
    ("cuda-windows-nvidia", "cuda"),
    ("metal-m5", "metal"),
    ("ane-m5", "ane"),
];

/// Lane identity supplied by the candidate's compiled catalog, never by a record.
#[derive(Clone, Debug)]
pub struct CatalogLane {
    pub model: String,
    pub backend: String,
    pub engine: String,
    pub fingerprint: String,
    pub variant_lane_id: Option<String>,
    pub profile_id: String,
}

impl From<(String, String, String, String)> for CatalogLane {
    fn from((model, backend, engine, fingerprint): (String, String, String, String)) -> Self {
        Self {
            profile_id: format!("{model}.{engine}"),
            model,
            backend,
            engine,
            fingerprint,
            variant_lane_id: None,
        }
    }
}

/// Plain catalog data at the module-to-validator boundary. Tasks are keyed by
/// catalog id and contain the catalog's `embed`, `rerank` or `transcribe` task.
#[derive(Clone, Debug, Default)]
pub struct Catalog {
    pub lanes: Vec<CatalogLane>,
    pub tasks: BTreeMap<String, String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cell {
    pub row_id: String,
    pub model: String,
    pub engine: String,
    pub fingerprint: String,
    pub variant_lane_id: Option<String>,
    pub profile_id: String,
}

impl Cell {
    /// Old records are keyed by model; only variants use the full lane id.
    pub fn key(&self) -> &str {
        self.variant_lane_id.as_deref().unwrap_or(&self.model)
    }
}

pub fn row_backend(row: &str) -> Option<&'static str> {
    ROW_BACKENDS
        .iter()
        .find(|(id, _)| *id == row)
        .map(|(_, backend)| *backend)
}

/// A pure derivation over lane declarations. An undeclared backend never gets
/// a cell, even if another backend for the same catalog id exists.
pub fn derive_cells(lanes: &[CatalogLane]) -> Vec<Cell> {
    ROW_BACKENDS
        .iter()
        .flat_map(|(row, backend)| {
            lanes
                .iter()
                .filter(move |lane| lane.backend == *backend)
                .map(move |lane| Cell {
                    row_id: (*row).into(),
                    model: lane.model.clone(),
                    engine: lane.engine.clone(),
                    fingerprint: lane.fingerprint.clone(),
                    variant_lane_id: lane.variant_lane_id.clone(),
                    profile_id: lane.profile_id.clone(),
                })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_variants_are_separate_cells_with_legacy_keys_preserved() {
        let model = "gte-reranker-modernbert-base";
        let legacy = CatalogLane::from((
            model.into(),
            "metal".into(),
            "owned-metal".into(),
            "old".into(),
        ));
        let variant = CatalogLane {
            variant_lane_id: Some(format!("{model}-metal-f16")),
            profile_id: format!("{model}.owned-metal-f16"),
            fingerprint: "new".into(),
            ..legacy.clone()
        };
        let cells = derive_cells(&[legacy, variant]);
        assert_eq!(cells.len(), 2);
        assert_eq!(cells[0].key(), model);
        assert_eq!(cells[0].fingerprint, "old");
        assert_eq!(cells[1].key(), format!("{model}-metal-f16"));
        assert_eq!(cells[1].model, model);
        assert_eq!(cells[1].fingerprint, "new");
        assert_eq!(
            crate::cell_model("metal-m5", cells[1].key()).unwrap(),
            (model, Some(cells[1].profile_id.clone()))
        );
        assert!(crate::cell_model("cuda-linux-nvidia", cells[1].key()).is_err());
    }

    #[test]
    fn cells_follow_only_declared_backends_and_their_removal() {
        let mut lanes = vec![
            (
                "first".into(),
                "metal".into(),
                "owned-metal".into(),
                "m".into(),
            )
                .into(),
            (
                "first".into(),
                "cuda".into(),
                "owned-cuda".into(),
                "c".into(),
            )
                .into(),
            (
                "second".into(),
                "vulkan".into(),
                "owned-vulkan".into(),
                "v".into(),
            )
                .into(),
        ];
        let cells = derive_cells(&lanes);
        assert_eq!(cells.len(), 7);
        for (row, backend) in ROW_BACKENDS {
            for model in ["first", "second"] {
                assert_eq!(
                    cells
                        .iter()
                        .any(|cell| cell.row_id == row && cell.model == model),
                    lanes
                        .iter()
                        .any(|lane| lane.model == model && lane.backend == backend),
                    "{row}/{model}"
                );
            }
        }
        assert_eq!(cells[0].fingerprint, "v");
        lanes.retain(|lane| lane.backend != "cuda");
        let after = derive_cells(&lanes);
        assert_eq!(after.len(), 5);
        assert!(after.iter().all(|cell| !cell.row_id.starts_with("cuda-")));
        assert_eq!(
            after,
            cells
                .into_iter()
                .filter(|cell| !cell.row_id.starts_with("cuda-"))
                .collect::<Vec<_>>()
        );
        assert!(derive_cells(&[]).is_empty());
    }
}
