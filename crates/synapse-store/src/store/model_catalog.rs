use super::*;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct RecommendedBatch {
    pub rows: usize,
    pub token_budget: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ModelCatalogEntry {
    pub model_id: String,
    pub state: String,
    pub fingerprints: Vec<Fingerprint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_batch: Option<RecommendedBatch>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens_source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bucket_ladder: Option<Vec<usize>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dims: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device_class: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certified: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warm_load_cost_hint_ms: Option<f64>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum ModelAssetLocator {
    LocalPath { path: PathBuf },
    CacheDigest { digest: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredModelConfig {
    pub model_id: String,
    pub engine: String,
    pub task: String,
    pub artifact_digest: String,
    pub artifact_format: String,
    pub tokenizer_sanitized_digest: String,
    pub model_locator: ModelAssetLocator,
    pub tokenizer_locator: ModelAssetLocator,
    pub model_source_url: String,
    pub tokenizer_source_url: String,
    pub pooling: String,
    pub normalize: bool,
    pub max_tokens: usize,
    pub quant: String,
    pub pin: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_execution: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_attention_units: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config_locator: Option<ModelAssetLocator>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_locators: Vec<ModelAssetLocator>,
    pub engine_identity: EngineIdentity,
    pub numeric_profile_id: NumericProfileId,
    pub fingerprint: Fingerprint,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_bin: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worker_runtime_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct CatalogSnapshot {
    pub models: Vec<ModelCatalogEntry>,
}

impl SynapseStore {
    pub fn catalog_snapshot(&self) -> Result<CatalogSnapshot, SynapseStoreError> {
        let models = self
            .catalog_models()?
            .into_iter()
            .map(|model| {
                let dtype = model
                    .owned_dtype
                    .clone()
                    .or_else(|| match model.engine.as_str() {
                        "owned-cuda" => Some("f16".to_string()),
                        "ort" => Some("f32".to_string()),
                        _ => None,
                    });
                let device_class = match model.engine.as_str() {
                    "owned-metal" => Some("metal".to_string()),
                    "owned-cuda" => Some("cuda".to_string()),
                    "ort" | "llama" => Some("cpu".to_string()),
                    _ => None,
                };
                let certified = if model.engine == "llama" && model.task == "generate" {
                    None
                } else {
                    Some(false)
                };
                ModelCatalogEntry {
                    model_id: model.model_id,
                    state: "unloaded".to_string(),
                    fingerprints: vec![model.fingerprint],
                    recommended_batch: None,
                    max_tokens: Some(model.max_tokens),
                    max_tokens_source: Some("catalog_unloaded".to_string()),
                    bucket_ladder: None,
                    dims: None,
                    dtype,
                    device_class,
                    certified,
                    warm_load_cost_hint_ms: None,
                }
            })
            .collect();
        Ok(CatalogSnapshot { models })
    }

    pub fn catalog_models(&self) -> Result<Vec<StoredModelConfig>, SynapseStoreError> {
        let models = self.store.with_conn(|conn| {
            let mut stmt = conn
                .prepare("SELECT config_json FROM models ORDER BY created_ms ASC, model_id ASC")?;
            let rows = stmt
                .query_map([], |row| decode_model_config(row.get::<_, Vec<u8>>(0)?))?
                .collect::<Result<Vec<_>, _>>()?;
            Ok(rows)
        })?;
        Ok(models)
    }

    pub fn upsert_model(
        &self,
        config: &StoredModelConfig,
        now_ms: u64,
    ) -> Result<(), SynapseStoreError> {
        let config_json = serde_json::to_vec(config)?;
        self.store.with_conn_fenced(|tx| {
            tx.execute(
                "INSERT INTO models (
                     model_id, engine, task, fingerprint, config_json, created_ms, updated_ms
                 ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?6)
                 ON CONFLICT(model_id) DO UPDATE SET
                     engine = excluded.engine,
                     task = excluded.task,
                     fingerprint = excluded.fingerprint,
                     config_json = excluded.config_json,
                     updated_ms = excluded.updated_ms",
                params![
                    &config.model_id,
                    &config.engine,
                    &config.task,
                    &config.fingerprint.0,
                    config_json,
                    sql_i64(now_ms)?,
                ],
            )?;
            Ok(())
        })?;
        Ok(())
    }
}

pub(super) fn decode_model_config(bytes: Vec<u8>) -> rusqlite::Result<StoredModelConfig> {
    serde_json::from_slice(&bytes).map_err(|error| {
        rusqlite::Error::FromSqlConversionFailure(0, rusqlite::types::Type::Blob, Box::new(error))
    })
}
