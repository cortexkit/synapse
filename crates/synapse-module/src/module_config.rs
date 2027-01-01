use super::*;

pub(crate) const DEFAULT_INLINE_MAX_ITEMS: usize = 64;
/// The most sequences that a worker takes in one call. A direct rerank request
/// is one call, so a higher setting would promise what the engine refuses.
pub(crate) const INLINE_MAX_ITEMS_LIMIT: usize = 256;
pub(crate) const DEFAULT_INLINE_MAX_TOKENS: u64 = 8_192;
pub(crate) const DEFAULT_INLINE_BYTE_BUDGET: u64 = 64 * 1024 * 1024;
pub(crate) const DEFAULT_MAX_QUEUE_MS: u64 = 5_000;
pub(crate) const DEFAULT_DEADLINE_MS: u64 = 30_000;
pub(crate) const DEFAULT_ESTIMATED_EXECUTION_MS: u64 = 25;
pub(crate) const DEFAULT_MAX_CONCURRENT_WORKERS: usize = 2;
pub(crate) const DEFAULT_WORKER_FORWARD_LINES_PER_SEC: u32 = 50;

pub(crate) const DEFAULT_JOB_EXECUTION_TTL_MS: u64 = 24 * 60 * 60 * 1_000;
pub(crate) const DEFAULT_JOB_RESULT_RETENTION_TTL_MS: u64 = 24 * 60 * 60 * 1_000;
pub(crate) const DEFAULT_JOB_RESULT_PAGE_BYTES: usize = 512 * 1024;
pub(crate) const DEFAULT_JOB_BULK_QUANTUM_TOKENS: u64 = 3_072;

pub(crate) const DEFAULT_MICROLLM_MAX_TOKENS: u32 = 512;
pub(crate) const DEFAULT_CACHE_MAX_BYTES: u64 = 32 * 1024 * 1024 * 1024;

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct ModuleConfig {
    /// Discloses engine-bound token IDs for candidate certification, not consumer APIs.
    #[serde(default)]
    pub(crate) certify_observation: bool,
    #[serde(default = "default_hf_endpoint")]
    pub(crate) hf_endpoint: String,
    #[serde(default)]
    pub(crate) preload_models: Vec<PreloadModelConfig>,
    #[serde(default)]
    pub(crate) inline: InlineConfig,
    #[serde(default)]
    pub(crate) ane_direct: AneDirectConfig,
    #[serde(default)]
    pub(crate) speech: SpeechConfig,
    #[serde(default = "default_pause_on_battery")]
    pub(crate) pause_on_battery: bool,
    #[serde(default)]
    pub(crate) log: LogConfig,
    #[serde(default)]
    pub(crate) jobs: JobConfig,
    #[serde(default = "default_microllm_max_tokens")]
    pub(crate) microllm_max_tokens: u32,
    #[serde(default = "default_cache_max_bytes")]
    pub(crate) cache_max_bytes: u64,
}

impl Default for ModuleConfig {
    fn default() -> Self {
        Self {
            certify_observation: false,
            hf_endpoint: default_hf_endpoint(),
            preload_models: Vec::new(),
            inline: InlineConfig::default(),
            ane_direct: AneDirectConfig::default(),
            speech: SpeechConfig::default(),
            pause_on_battery: default_pause_on_battery(),
            log: LogConfig::default(),
            jobs: JobConfig::default(),
            microllm_max_tokens: default_microllm_max_tokens(),
            cache_max_bytes: default_cache_max_bytes(),
        }
    }
}

fn default_pause_on_battery() -> bool {
    true
}

fn default_microllm_max_tokens() -> u32 {
    DEFAULT_MICROLLM_MAX_TOKENS
}

fn default_cache_max_bytes() -> u64 {
    DEFAULT_CACHE_MAX_BYTES
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct AneDirectConfig {
    // Packing is a per-device serving optimization, not part of numerical identity.
    #[serde(default)]
    pub(crate) tight_packing: bool,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct SpeechConfig {
    #[serde(default)]
    pub(crate) keep_loaded: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct LogConfig {
    #[serde(default)]
    pub(crate) perf_interval_secs: u64,
    #[serde(default = "default_worker_forward_lines_per_sec")]
    pub(crate) worker_forward_lines_per_sec: u32,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            perf_interval_secs: 0,
            worker_forward_lines_per_sec: default_worker_forward_lines_per_sec(),
        }
    }
}

fn default_worker_forward_lines_per_sec() -> u32 {
    DEFAULT_WORKER_FORWARD_LINES_PER_SEC
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct PreloadModelConfig {
    #[serde(default)]
    pub(crate) model_id: Option<String>,
    pub(crate) engine: String,
    #[serde(default)]
    pub(crate) profile: Option<String>,
    #[serde(default)]
    pub(crate) prompt_template: Option<String>,
    #[serde(default)]
    pub(crate) task: Option<String>,
    pub(crate) model_path: PathBuf,
    pub(crate) tokenizer_path: PathBuf,
    #[serde(default)]
    pub(crate) artifact_digest: Option<String>,
    #[serde(default)]
    pub(crate) format: Option<String>,
    #[serde(default)]
    pub(crate) pooling: Option<String>,
    #[serde(default)]
    pub(crate) normalize: Option<bool>,
    #[serde(default)]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) quant: Option<String>,
    #[serde(default)]
    pub(crate) backend: Option<String>,
    #[serde(default)]
    pub(crate) family: Option<String>,
    #[serde(default)]
    pub(crate) dtype: Option<String>,
    #[serde(default)]
    pub(crate) kernel_revision: Option<String>,
    #[serde(default)]
    pub(crate) ptx_virtual_arch: Option<String>,
    #[serde(default)]
    pub(crate) minimum_device_cc: Option<f32>,
    #[serde(default)]
    pub(crate) minimum_cuda_driver_api: Option<u32>,
    #[serde(default)]
    pub(crate) execution: Option<String>,
    #[serde(default)]
    pub(crate) attention_units: Option<usize>,
    #[serde(default)]
    pub(crate) worker_bin: Option<PathBuf>,
    #[serde(default)]
    pub(crate) worker_runtime_dir: Option<PathBuf>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct InlineConfig {
    #[serde(default = "default_inline_max_items")]
    pub(crate) max_items: usize,
    #[serde(default = "default_inline_max_tokens")]
    pub(crate) max_tokens: u64,
    #[serde(default = "default_inline_byte_budget")]
    pub(crate) byte_budget: u64,
    #[serde(default = "default_max_queue_ms")]
    pub(crate) max_queue_ms: u64,
    #[serde(default = "default_deadline_ms")]
    pub(crate) deadline_ms: u64,
    #[serde(default = "default_estimated_execution_ms")]
    pub(crate) estimated_execution_ms: u64,
    #[serde(default = "default_max_concurrent_workers")]
    pub(crate) max_concurrent_workers: usize,
}

impl Default for InlineConfig {
    fn default() -> Self {
        Self {
            max_items: default_inline_max_items(),
            max_tokens: default_inline_max_tokens(),
            byte_budget: default_inline_byte_budget(),
            max_queue_ms: default_max_queue_ms(),
            deadline_ms: default_deadline_ms(),
            estimated_execution_ms: default_estimated_execution_ms(),
            max_concurrent_workers: default_max_concurrent_workers(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub(crate) struct JobConfig {
    #[serde(default = "default_job_execution_ttl_ms")]
    pub(crate) execution_ttl_ms: u64,
    #[serde(default = "default_job_result_retention_ttl_ms")]
    pub(crate) result_retention_ttl_ms: u64,
    #[serde(default = "default_job_result_page_bytes")]
    pub(crate) result_page_bytes: usize,
    #[serde(default = "default_job_bulk_quantum_tokens")]
    pub(crate) bulk_quantum_tokens: u64,
}

impl Default for JobConfig {
    fn default() -> Self {
        Self {
            execution_ttl_ms: default_job_execution_ttl_ms(),
            result_retention_ttl_ms: default_job_result_retention_ttl_ms(),
            result_page_bytes: default_job_result_page_bytes(),
            bulk_quantum_tokens: default_job_bulk_quantum_tokens(),
        }
    }
}

fn default_inline_max_items() -> usize {
    DEFAULT_INLINE_MAX_ITEMS
}

fn default_inline_max_tokens() -> u64 {
    DEFAULT_INLINE_MAX_TOKENS
}

fn default_inline_byte_budget() -> u64 {
    DEFAULT_INLINE_BYTE_BUDGET
}

fn default_max_queue_ms() -> u64 {
    DEFAULT_MAX_QUEUE_MS
}

fn default_deadline_ms() -> u64 {
    DEFAULT_DEADLINE_MS
}

fn default_estimated_execution_ms() -> u64 {
    DEFAULT_ESTIMATED_EXECUTION_MS
}

fn default_max_concurrent_workers() -> usize {
    DEFAULT_MAX_CONCURRENT_WORKERS
}

fn default_job_execution_ttl_ms() -> u64 {
    DEFAULT_JOB_EXECUTION_TTL_MS
}

fn default_job_result_retention_ttl_ms() -> u64 {
    DEFAULT_JOB_RESULT_RETENTION_TTL_MS
}

fn default_job_result_page_bytes() -> usize {
    DEFAULT_JOB_RESULT_PAGE_BYTES
}

fn default_job_bulk_quantum_tokens() -> u64 {
    DEFAULT_JOB_BULK_QUANTUM_TOKENS
}
