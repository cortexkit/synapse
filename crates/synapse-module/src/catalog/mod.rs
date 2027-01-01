//! The release-versioned model catalog: curated embed, rerank and transcribe models a
//! user can browse, download and serve by catalog id.
//!
//! The catalog is one JSON document, `models.json`, compiled into the module.
//! Each entry pins an upstream Hugging Face repository at a commit, lists the
//! files to fetch with their sha256 and size, and declares the backends that
//! serve it with the exact load parameters and the fingerprint the module
//! mints when it loads those files.
//!
//! Validation has two layers:
//! - [`validate_schema`] holds for any catalog document, including the
//!   alternate catalogs tests use, and checks the structural invariants;
//! - [`validate_release`] holds only for the compiled `models.json` and
//!   additionally pins the frozen ids, revisions, backend sets and load
//!   literals of this release, so a careless edit cannot ship a model or
//!   backend that was never verified.

// The download, serving and release-check code that reads this module is
// built on top of it separately; until all of it is wired in, a non-test
// build sees some of these items unused.
#![cfg_attr(not(test), allow(dead_code))]

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

pub(crate) mod download_client;
pub(crate) mod package;
pub(crate) mod qwen_asr;

#[cfg(test)]
mod package_tests;

/// The compiled catalog document shipped with this release.
pub(crate) const COMPILED_CATALOG_JSON: &str = include_str!("models.json");

/// Every backend value a catalog entry may declare.
pub(crate) const ALLOWED_BACKENDS: [&str; 5] = ["metal", "ane", "cuda", "vulkan", "cpu"];

/// Every engine value a catalog backend may name in this release.
pub(crate) const ALLOWED_ENGINES: [&str; 5] = [
    "owned-metal",
    "ane-direct-worker",
    "owned-cuda",
    "owned-vulkan",
    "owned-cpu",
];

/// Every file role. Qwen3-ASR source packages allow multiple model and config
/// files; other families keep one model, one tokenizer and at most one config.
pub(crate) const ALLOWED_ROLES: [&str; 5] = ["model", "tokenizer", "config", "projector", "layout"];

/// Pooling values the worker protocol parses (`WorkerPooling`).
const ALLOWED_POOLING: [&str; 3] = ["mean", "cls", "last"];

const EMBED_SELF_CHECK_INPUTS: usize = 8;
const RERANK_SELF_CHECK_INPUTS: usize = 4;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Catalog {
    pub catalog_revision: i64,
    pub models: Vec<CatalogEntry>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CatalogEntry {
    pub id: String,
    pub task: String,
    pub name: String,
    pub description: String,
    pub publisher: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub languages: Option<Vec<String>>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        deserialize_with = "deserialize_suited_for"
    )]
    pub suited_for: Option<Vec<SuitedFor>>,
    /// How a caller writes a search text for an embedding model that takes an
    /// instruction. Without it, the search text is sent as it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_template: Option<String>,
    pub default_for_task: bool,
    #[serde(skip)]
    pub preview: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<PageReading>,
    pub upstream: Upstream,
    pub files: Vec<CatalogFile>,
    pub backends: Vec<CatalogBackend>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_check: Option<SelfCheck>,
    #[serde(skip)]
    manifest_digest: ManifestDigest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum SuitedFor {
    Text,
    Code,
}

fn deserialize_suited_for<'de, D>(deserializer: D) -> Result<Option<Vec<SuitedFor>>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Vec::deserialize(deserializer).map(Some)
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct PageReading {
    pub license: String,
    pub text_prompt: String,
    pub table_prompt: String,
    pub formula_prompt: String,
    pub self_check_text: String,
}

/// An entry's manifest digest, computed at its first use: installs and
/// self-checks are looked up by it several times in a request. A loaded entry
/// never changes. A copy of it might, so a copy computes its own.
#[derive(Debug, Default)]
struct ManifestDigest(OnceLock<String>);

impl Clone for ManifestDigest {
    fn clone(&self) -> Self {
        Self::default()
    }
}

impl PartialEq for ManifestDigest {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Upstream {
    pub hf_repo: String,
    pub revision: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CatalogFile {
    pub path: String,
    pub role: String,
    pub sha256: String,
    pub size_bytes: u64,
    pub backends: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upstream: Option<Upstream>,
}

/// One declared backend of an entry. The load-parameter fields are optional
/// in the type so that a document missing one fails schema validation with a
/// named violation instead of an opaque parse error.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CatalogBackend {
    pub backend: String,
    #[serde(default, skip_serializing_if = "DefaultSelection::is_normal")]
    pub default_selection: DefaultSelection,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub preferred: bool,
    pub engine: String,
    /// A profile name selects the weight package and text-to-token rules in
    /// bench/parity/models.json, plus fp32 reference inputs and expected outputs
    /// checked by SHA-256. Metal entries without a profile keep their existing
    /// fingerprint calculation to preserve consumers' model identities.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub profile: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention_units: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_duration_ms: Option<u64>,
    /// Serving admission only: hardware certification may cover less audio than
    /// the numerical profile. This does not describe model or installed bytes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub certified_max_duration_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_physical_memory_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pooling: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub normalize: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dims: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asr: Option<qwen_asr::Declaration>,
    pub fingerprint: String,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum DefaultSelection {
    #[default]
    Normal,
    Never,
    Fallback,
}

impl DefaultSelection {
    fn is_normal(&self) -> bool {
        *self == Self::Normal
    }
}

impl CatalogBackend {
    pub(crate) fn selector(&self) -> std::borrow::Cow<'_, str> {
        match &self.variant {
            Some(variant) => format!("{}-{variant}", self.backend).into(),
            None => self.backend.as_str().into(),
        }
    }

    pub(crate) fn lane_id(&self, catalog_id: &str) -> String {
        lane_id(catalog_id, &self.selector())
    }

    pub(crate) fn profile_id(&self, catalog_id: &str) -> String {
        self.profile
            .clone()
            .unwrap_or_else(|| format!("{catalog_id}.{}", self.engine))
    }

    pub(crate) fn project_variant(&self, row: &mut serde_json::Value) {
        if let Some(variant) = &self.variant {
            row["variant"] = serde_json::json!(variant);
        }
    }

    pub(crate) fn effective_max_duration_ms(&self) -> Option<u64> {
        self.max_duration_ms
            .map(|maximum| maximum.min(self.certified_max_duration_ms.unwrap_or(maximum)))
    }
}

/// The reference data a freshly loaded catalog lane is checked against on
/// the user's machine.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SelfCheck {
    pub fixture_revision: i64,
    pub reference_tool: String,
    pub inputs: Vec<SelfCheckInput>,
    pub reference: SelfCheckReference,
}

/// An embed self-check input is a plain string; a rerank input is a query
/// with its candidates.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum SelfCheckInput {
    Text(String),
    Rerank(RerankSelfCheckInput),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RerankSelfCheckInput {
    pub query: String,
    pub candidates: Vec<String>,
}

/// `vectors` (embed, one per input) or `scores` (rerank, `sigmoid(raw
/// logit)` per candidate), never both.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SelfCheckReference {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vectors: Option<Vec<Vec<f32>>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scores: Option<Vec<Vec<f64>>>,
}

/// One violated catalog invariant. Schema violations name the entry (and
/// backend or file) at fault; release violations name the frozen value the
/// compiled catalog departed from.
#[derive(Clone, Debug, PartialEq, thiserror::Error)]
pub(crate) enum CatalogError {
    #[error("catalog document is not valid catalog JSON: {0}")]
    Malformed(String),
    #[error("catalog_revision must be a positive integer, found {0}")]
    NonPositiveCatalogRevision(i64),
    #[error("catalog entry id '{0}' appears more than once")]
    DuplicateEntryId(String),
    #[error("catalog entry id '{0}' must be non-empty lowercase [a-z0-9._-]")]
    InvalidEntryId(String),
    #[error("catalog entry id '{id}' collides with a lane id derived from entry '{owner}'")]
    ReservedIdCollision { id: String, owner: String },
    #[error("catalog entry '{id}' has task '{task}', expected embed, rerank or transcribe")]
    UnknownTask { id: String, task: String },
    #[error("catalog entry '{id}' has hf_repo '{hf_repo}', expected <owner>/<name>")]
    InvalidRepo { id: String, hf_repo: String },
    #[error("catalog entry '{id}' has revision '{revision}', expected a 40-hex commit")]
    InvalidRevision { id: String, revision: String },
    #[error("task '{task}' has {count} default_for_task entries, expected exactly one")]
    DefaultForTask { task: String, count: usize },
    #[error("embed entry '{id}' mentions rerank in its id, name or description")]
    RerankWordInEmbedEntry { id: String },
    #[error("catalog entry '{id}' declares backend '{backend}' more than once")]
    DuplicateBackend { id: String, backend: String },
    #[error("catalog entry '{id}' declares backend '{backend}', expected one of metal, ane, cuda, vulkan")]
    UnknownBackend { id: String, backend: String },
    #[error(
        "catalog entry '{id}' backend '{backend}' names engine '{engine}', which is not allowed"
    )]
    UnknownEngine {
        id: String,
        backend: String,
        engine: String,
    },
    #[error("catalog entry '{id}' backend '{backend}' is missing {field}")]
    MissingBackendField {
        id: String,
        backend: String,
        field: &'static str,
    },
    #[error("catalog entry '{id}' backend '{backend}' forbids {field} for task '{task}'")]
    ForbiddenBackendField {
        id: String,
        backend: String,
        task: String,
        field: &'static str,
    },
    #[error("catalog entry '{id}' backend '{backend}' has invalid {field}: {value}")]
    InvalidBackendField {
        id: String,
        backend: String,
        field: &'static str,
        value: String,
    },
    #[error("catalog entry '{id}' backend '{backend}' has attention_units {attention_units} below max_tokens² for max_tokens {max_tokens}")]
    AttentionUnitsBelowContext {
        id: String,
        backend: String,
        attention_units: u64,
        max_tokens: u64,
    },
    #[error("rerank entry '{id}' backend '{backend}' declares embed-only field {field}")]
    EmbedFieldOnRerank {
        id: String,
        backend: String,
        field: &'static str,
    },
    #[error("catalog entry '{id}' backend '{backend}' has fingerprint '{fingerprint}', expected 64 lowercase hex")]
    InvalidFingerprint {
        id: String,
        backend: String,
        fingerprint: String,
    },
    #[error("catalog entry '{id}' lists file path '{path}' more than once")]
    DuplicateFilePath { id: String, path: String },
    #[error(
        "catalog entry '{id}' file '{path}' has role '{role}', expected model, tokenizer or config"
    )]
    UnknownRole {
        id: String,
        path: String,
        role: String,
    },
    #[error("catalog entry '{id}' file '{path}' has sha256 '{sha256}', expected 64 lowercase hex")]
    InvalidSha256 {
        id: String,
        path: String,
        sha256: String,
    },
    #[error("catalog entry '{id}' file '{path}' lists no backends")]
    FileBackendsEmpty { id: String, path: String },
    #[error("catalog entry '{id}' file '{path}' names backend '{backend}', which the entry does not declare")]
    FileBackendUndeclared {
        id: String,
        path: String,
        backend: String,
    },
    #[error("catalog entry '{id}' backend '{backend}' has {count} '{role}' files")]
    RoleCardinality {
        id: String,
        backend: String,
        role: &'static str,
        count: usize,
    },
    #[error("catalog entry '{id}' declares backends but no self_check")]
    SelfCheckMissing { id: String },
    #[error("catalog entry '{id}' declares no backends but has a self_check")]
    SelfCheckUnexpected { id: String },
    #[error("catalog entry '{id}' self_check is invalid: {reason}")]
    SelfCheckShape { id: String, reason: String },
    #[error("{id}: languages must list known Qwen3-ASR language codes")]
    InvalidQwenLanguages { id: String },
    #[error("compiled catalog ids are {actual:?}, the frozen set is {expected:?}")]
    FrozenIdSet {
        expected: Vec<String>,
        actual: Vec<String>,
    },
    #[error("compiled catalog entry '{id}' has {field} {actual}, the frozen value is {expected}")]
    FrozenMismatch {
        id: String,
        field: String,
        expected: String,
        actual: String,
    },
}

/// Parses a catalog document without validating it.
pub(crate) fn parse_catalog(json: &str) -> Result<Catalog, CatalogError> {
    serde_json::from_str(json).map_err(|error| CatalogError::Malformed(error.to_string()))
}

/// Parses and schema-validates a catalog document, such as a test fixture
/// catalog. Release validation does not apply.
pub(crate) fn load_schema_valid(json: &str) -> Result<Catalog, CatalogError> {
    let catalog = parse_catalog(json)?;
    validate_schema(&catalog)?;
    Ok(catalog)
}

/// Parses and release-validates a catalog document as the compiled catalog.
pub(crate) fn load_release_valid(json: &str) -> Result<Catalog, CatalogError> {
    let catalog = parse_catalog(json)?;
    validate_release(&catalog)?;
    Ok(catalog)
}

/// The compiled catalog, parsed and release-validated once. A unit test
/// keeps it valid, so an error here means the binary was built from a
/// catalog that never passed `cargo test`.
pub(crate) fn compiled_catalog() -> Result<&'static Catalog, &'static CatalogError> {
    static COMPILED: OnceLock<Result<Catalog, CatalogError>> = OnceLock::new();
    COMPILED
        .get_or_init(|| load_release_valid(COMPILED_CATALOG_JSON))
        .as_ref()
}

pub(crate) fn runtime_catalog() -> Result<Catalog, CatalogError> {
    let mut catalog = compiled_catalog().cloned().map_err(Clone::clone)?;
    let preview = parse_catalog(include_str!("models-preview.json"))?;
    if preview.catalog_revision != catalog.catalog_revision
        || preview
            .models
            .iter()
            .any(|entry| !matches!(entry.task.as_str(), "read_page" | "embed" | "rerank"))
    {
        return Err(CatalogError::Malformed("invalid preview catalog".into()));
    }
    catalog
        .models
        .extend(preview.models.into_iter().map(|mut entry| {
            entry.preview = true;
            entry
        }));
    validate_schema(&catalog)?;
    Ok(catalog)
}

impl Catalog {
    pub(crate) fn profiled_releases(&self) -> impl Iterator<Item = &CatalogEntry> {
        // The page reader uses llama.cpp, so we measured its accuracy once on real
        // pages and each computer checks it with a test picture before first use.
        self.models
            .iter()
            .filter(|entry| !entry.preview && entry.task != "read_page")
    }

    pub(crate) fn entry(&self, id: &str) -> Option<&CatalogEntry> {
        self.models.iter().find(|entry| entry.id == id)
    }

    /// Resolve a catalog id or a lane selector. Legacy backend suffixes stay
    /// reserved even when undeclared; a variant suffix must name an exact row.
    pub(crate) fn resolve_reserved<'id>(
        &self,
        id: &'id str,
    ) -> Option<(&CatalogEntry, Option<&'id str>)> {
        if let Some(entry) = self.entry(id) {
            return Some((entry, None));
        }
        self.models.iter().find_map(|entry| {
            let selector = id.strip_prefix(&entry.id)?.strip_prefix('-')?;
            ((selector != "cpu" && ALLOWED_BACKENDS.contains(&selector))
                || entry.backend(selector).is_some())
            .then_some((entry, Some(selector)))
        })
    }

    /// True for every catalog id and every `<catalog_id>-<backend>` over the
    /// allowed backend values, which free-form registrations may not use.
    pub(crate) fn is_reserved_id(&self, id: &str) -> bool {
        self.resolve_reserved(id).is_some()
    }
}

impl CatalogEntry {
    pub(crate) fn backend(&self, selector: &str) -> Option<&CatalogBackend> {
        self.backends
            .iter()
            .find(|row| match row.variant.as_deref() {
                Some(variant) => {
                    selector
                        .strip_prefix(&row.backend)
                        .and_then(|s| s.strip_prefix('-'))
                        == Some(variant)
                }
                None => row.backend == selector,
            })
    }

    pub(crate) fn backends_in_preference_order(&self) -> impl Iterator<Item = &CatalogBackend> {
        let mut rows: Vec<_> = self.backends.iter().collect();
        // A variant can take priority within its backend without changing the
        // platform order specified by the first occurrence of each backend.
        rows.sort_by_key(|row| {
            (
                self.backends
                    .iter()
                    .position(|other| other.backend == row.backend),
                !row.preferred,
            )
        });
        rows.into_iter()
    }

    /// Adds what a caller has to know to use the model well.
    pub(crate) fn project_use(&self, row: &mut serde_json::Value) {
        if let Some(suited_for) = &self.suited_for {
            row["suited_for"] = serde_json::json!(suited_for);
        }
        if let Some(template) = &self.query_template {
            row["query_template"] = serde_json::json!(template);
        }
        if let Some(languages) = &self.languages {
            row["languages"] = serde_json::json!(languages);
        }
    }

    /// The lowercase hex SHA-256 of the canonical JSON serialization of
    /// `{files: [{path, sha256, size_bytes, upstream?}], upstream}` in manifest file order.
    /// Roles and backend membership describe usage, not the installed bytes.
    pub(crate) fn manifest_digest(&self) -> String {
        self.manifest_digest
            .0
            .get_or_init(|| self.compute_manifest_digest())
            .clone()
    }

    fn compute_manifest_digest(&self) -> String {
        let manifest = serde_json::json!({
            "upstream": &self.upstream,
            "files": self.files.iter().map(|file| {
                let mut member = serde_json::json!({
                    "path": file.path,
                    "sha256": file.sha256,
                    "size_bytes": file.size_bytes,
                });
                if let Some(upstream) = &file.upstream {
                    member["upstream"] = serde_json::json!(upstream);
                }
                member
            }).collect::<Vec<_>>(),
        });
        let canonical = jcs(&manifest)
            .expect("catalog manifests hold only strings, integers, and arrays/objects of them");
        hex::encode(Sha256::digest(canonical.as_bytes()))
    }

    /// For a model that also runs on the processor: the one lane that a download
    /// installs when nobody names a backend, out of the lanes that run here. The
    /// processor's files are only for a computer without a usable graphics card.
    /// `None` for all other models, which are installed for every lane that runs.
    pub(crate) fn card_or_processor(
        &self,
        runnable: impl Fn(&CatalogBackend) -> bool,
    ) -> Option<Option<&CatalogBackend>> {
        self.backends
            .iter()
            .any(|row| row.backend == "cpu")
            .then(|| {
                self.backends_in_preference_order()
                    .filter(|row| runnable(row))
                    .min_by_key(|row| row.backend == "cpu")
            })
    }

    /// The sum of `size_bytes` over this entry's distinct files serving at
    /// least one of `runnable` backends; 0 when none is runnable here.
    pub(crate) fn download_bytes(&self, runnable: &[&str]) -> u64 {
        self.files
            .iter()
            .filter(|file| {
                file.backends
                    .iter()
                    .any(|backend| runnable.contains(&backend.as_str()))
            })
            .map(|file| file.size_bytes)
            .sum()
    }

    /// Legacy single-file role lookup. Multi-file consumers use
    /// `backend_named_files` so repeated roles cannot hide pinned files.
    pub(crate) fn backend_files(&self, backend: &str) -> BTreeMap<&str, &CatalogFile> {
        self.files
            .iter()
            .filter(|file| file.backends.iter().any(|name| name == backend))
            .map(|file| (file.role.as_str(), file))
            .collect()
    }

    /// All files for a backend, with their catalog names, in manifest order.
    pub(crate) fn backend_named_files<'a>(
        &'a self,
        backend: &'a str,
    ) -> impl Iterator<Item = (&'a str, &'a CatalogFile)> + Clone {
        self.files
            .iter()
            .filter(move |file| file.backends.iter().any(|name| name == backend))
            .map(|file| (file.path.as_str(), file))
    }
}

/// The runtime lane id of one declared backend of a catalog entry.
pub(crate) fn lane_id(catalog_id: &str, backend: &str) -> String {
    format!("{catalog_id}-{backend}")
}

/// RFC 8785 (JCS) canonical serialization for the JSON this module hashes.
///
/// Object members are sorted by the UTF-16 code units of their names,
/// there is no insignificant whitespace, and strings use the minimal JSON
/// escaping RFC 8785 prescribes (which is serde_json's). Numbers are limited
/// to integers of magnitude at most 2^53 - 1, which print identically under
/// RFC 8785's ECMAScript number rule; anything else is refused rather than
/// risk a digest that another JCS implementation would not reproduce.
pub(crate) fn jcs(value: &Value) -> Result<String, String> {
    let mut out = String::new();
    write_jcs(value, &mut out)?;
    Ok(out)
}

const MAX_SAFE_INTEGER: u64 = (1 << 53) - 1;

fn write_jcs(value: &Value, out: &mut String) -> Result<(), String> {
    match value {
        Value::Null => out.push_str("null"),
        Value::Bool(flag) => out.push_str(if *flag { "true" } else { "false" }),
        Value::Number(number) => {
            if let Some(unsigned) = number.as_u64().filter(|n| *n <= MAX_SAFE_INTEGER) {
                out.push_str(&unsigned.to_string());
            } else if let Some(signed) = number
                .as_i64()
                .filter(|n| n.unsigned_abs() <= MAX_SAFE_INTEGER)
            {
                out.push_str(&signed.to_string());
            } else {
                return Err(format!(
                    "JCS serialization here supports only integers within ±(2^53 - 1), found {number}"
                ));
            }
        }
        Value::String(text) => {
            out.push_str(&serde_json::to_string(text).map_err(|e| e.to_string())?)
        }
        Value::Array(items) => {
            out.push('[');
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                write_jcs(item, out)?;
            }
            out.push(']');
        }
        Value::Object(members) => {
            let mut sorted: Vec<(&String, &Value)> = members.iter().collect();
            sorted.sort_by(|(left, _), (right, _)| left.encode_utf16().cmp(right.encode_utf16()));
            out.push('{');
            for (index, (name, member)) in sorted.into_iter().enumerate() {
                if index > 0 {
                    out.push(',');
                }
                out.push_str(&serde_json::to_string(name).map_err(|e| e.to_string())?);
                out.push(':');
                write_jcs(member, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

fn is_lower_hex(value: &str, len: usize) -> bool {
    value.len() == len
        && value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

fn is_valid_entry_id(id: &str) -> bool {
    !id.is_empty()
        && id.bytes().all(|b| {
            b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'.' | b'_' | b'-')
        })
}

/// Checks the structural invariants every catalog document must satisfy,
/// returning the first violation found.
pub(crate) fn validate_schema(catalog: &Catalog) -> Result<(), CatalogError> {
    if catalog.catalog_revision <= 0 {
        return Err(CatalogError::NonPositiveCatalogRevision(
            catalog.catalog_revision,
        ));
    }
    let mut ids = BTreeSet::new();
    for entry in &catalog.models {
        if !is_valid_entry_id(&entry.id) {
            return Err(CatalogError::InvalidEntryId(entry.id.clone()));
        }
        if !ids.insert(entry.id.as_str()) {
            return Err(CatalogError::DuplicateEntryId(entry.id.clone()));
        }
    }
    // A catalog id must not double as another entry's derived lane id, or a
    // reserved id would resolve two ways.
    for entry in &catalog.models {
        for owner in &catalog.models {
            if ALLOWED_BACKENDS
                .iter()
                .any(|backend| entry.id == lane_id(&owner.id, backend))
                || owner
                    .backends
                    .iter()
                    .any(|row| entry.id == row.lane_id(&owner.id))
            {
                return Err(CatalogError::ReservedIdCollision {
                    id: entry.id.clone(),
                    owner: owner.id.clone(),
                });
            }
        }
    }
    for entry in &catalog.models {
        validate_entry(entry)?;
    }
    for task in ["embed", "rerank", "transcribe", "read_page"] {
        if task == "read_page" && !catalog.models.iter().any(|entry| entry.task == task) {
            continue;
        }
        let count = catalog
            .models
            .iter()
            .filter(|entry| entry.task == task && entry.default_for_task)
            .count();
        if count != 1 {
            return Err(CatalogError::DefaultForTask {
                task: task.to_string(),
                count,
            });
        }
    }
    for entry in &catalog.models {
        qwen_asr::validate_companions(catalog, entry)?;
    }
    Ok(())
}

fn validate_upstream(id: &str, upstream: &Upstream) -> Result<(), CatalogError> {
    let repo_ok = upstream
        .hf_repo
        .split_once('/')
        .is_some_and(|(owner, name)| !owner.is_empty() && !name.is_empty() && !name.contains('/'));
    if !repo_ok {
        return Err(CatalogError::InvalidRepo {
            id: id.into(),
            hf_repo: upstream.hf_repo.clone(),
        });
    }
    if !is_lower_hex(&upstream.revision, 40) {
        return Err(CatalogError::InvalidRevision {
            id: id.into(),
            revision: upstream.revision.clone(),
        });
    }
    Ok(())
}

fn validate_entry(entry: &CatalogEntry) -> Result<(), CatalogError> {
    if entry.suited_for.as_ref().is_some_and(Vec::is_empty) {
        return Err(CatalogError::Malformed(format!(
            "{}: suited_for must not be empty",
            entry.id
        )));
    }
    if entry.query_template.as_ref().is_some_and(|template| {
        entry.task != "embed"
            || template.matches("{text}").count() != 1
            || template.matches("{task}").count() > 1
    }) {
        return Err(CatalogError::Malformed(format!(
            "{}: query_template needs {{text}} once, and is for embedding models",
            entry.id
        )));
    }
    let id = entry.id.clone();
    let embed = match entry.task.as_str() {
        "embed" => true,
        "rerank" | "transcribe" | "read_page" => false,
        _ => {
            return Err(CatalogError::UnknownTask {
                id,
                task: entry.task.clone(),
            })
        }
    };
    if embed
        && [&entry.id, &entry.name, &entry.description]
            .iter()
            .any(|text| text.to_ascii_lowercase().contains("rerank"))
    {
        return Err(CatalogError::RerankWordInEmbedEntry { id });
    }
    validate_upstream(&id, &entry.upstream)?;

    let mut lanes = BTreeSet::new();
    let mut declared = BTreeMap::<&str, (usize, usize)>::new();
    for backend in &entry.backends {
        if !ALLOWED_BACKENDS.contains(&backend.backend.as_str()) {
            return Err(CatalogError::UnknownBackend {
                id,
                backend: backend.backend.clone(),
            });
        }
        if !lanes.insert((backend.backend.as_str(), backend.variant.as_deref())) {
            return Err(CatalogError::DuplicateBackend {
                id,
                backend: backend.backend.clone(),
            });
        }
        validate_backend(&entry.id, &entry.task, backend)?;
        let counts = declared.entry(&backend.backend).or_default();
        counts.0 += 1;
        counts.1 += usize::from(backend.preferred);
    }
    for (&backend, &(rows, preferred)) in &declared {
        if rows > 1 && preferred != 1 {
            return Err(CatalogError::InvalidBackendField {
                id,
                backend: backend.into(),
                field: "preferred",
                value: format!("expected one preferred row, found {preferred}"),
            });
        }
    }

    let mut paths = BTreeSet::new();
    for file in &entry.files {
        if let Some(upstream) = &file.upstream {
            validate_upstream(&id, upstream)?;
        }
        if entry.task == "read_page"
            && (file.size_bytes == 0
                || !file.path.ends_with(if file.role == "layout" {
                    ".onnx"
                } else {
                    ".gguf"
                }))
        {
            return Err(CatalogError::Malformed(format!(
                "invalid page reading asset for {id}: {}",
                file.path
            )));
        }
        if !paths.insert(file.path.as_str()) {
            return Err(CatalogError::DuplicateFilePath {
                id,
                path: file.path.clone(),
            });
        }
        if !ALLOWED_ROLES.contains(&file.role.as_str()) {
            return Err(CatalogError::UnknownRole {
                id,
                path: file.path.clone(),
                role: file.role.clone(),
            });
        }
        if !is_lower_hex(&file.sha256, 64) {
            return Err(CatalogError::InvalidSha256 {
                id,
                path: file.path.clone(),
                sha256: file.sha256.clone(),
            });
        }
        if file.backends.is_empty() {
            return Err(CatalogError::FileBackendsEmpty {
                id,
                path: file.path.clone(),
            });
        }
        if let Some(undeclared) = file
            .backends
            .iter()
            .find(|backend| !declared.contains_key(backend.as_str()))
        {
            return Err(CatalogError::FileBackendUndeclared {
                id,
                path: file.path.clone(),
                backend: undeclared.clone(),
            });
        }
    }
    validate_file_roles(entry)?;

    if entry.task == "read_page" {
        if entry.self_check.is_some()
            || entry.backends.is_empty()
            || entry.page.as_ref().is_none_or(|p| {
                [
                    &p.license,
                    &p.text_prompt,
                    &p.table_prompt,
                    &p.formula_prompt,
                    &p.self_check_text,
                ]
                .iter()
                .any(|value| value.trim().is_empty())
            })
        {
            return Err(CatalogError::Malformed(format!(
                "invalid page reading configuration for {id}"
            )));
        }
        let page = entry
            .page
            .as_ref()
            .expect("validated page reading configuration");
        for backend in &entry.backends {
            let files = entry.backend_files(&backend.backend);
            // Version the page fingerprint separately from existing text and
            // speech lanes. The projector is as much a model input as the GGUF.
            // Callers keep answers, also unfinished ones, until this fingerprint
            // changes. So raise `read_page_v1` when the worker reads differently:
            // another rule for stopping, or another way to prepare a picture.
            let key = serde_json::json!([
                "read_page_v1",
                synapse_core::worker_engine_names::LLAMA_WORKER_VERSION,
                backend.backend,
                files["model"].sha256,
                files["projector"].sha256,
                backend.max_tokens,
                page.text_prompt,
                page.table_prompt,
                page.formula_prompt,
            ]);
            let canonical = jcs(&key).map_err(CatalogError::Malformed)?;
            if backend.fingerprint != hex::encode(Sha256::digest(canonical.as_bytes())) {
                return Err(CatalogError::InvalidFingerprint {
                    id,
                    backend: backend.backend.clone(),
                    fingerprint: backend.fingerprint.clone(),
                });
            }
        }
        return Ok(());
    }
    if entry.page.is_some() || (entry.task == "transcribe" && entry.self_check.is_some()) {
        return Err(CatalogError::SelfCheckUnexpected { id });
    }
    match (&entry.self_check, entry.backends.is_empty()) {
        (None, false)
            if entry.backends.iter().all(|backend| {
                backend.profile.is_some() || backend.engine == crate::cpu_host::ENGINE
            }) =>
        {
            Ok(())
        }
        (None, false) => Err(CatalogError::SelfCheckMissing { id }),
        (Some(_), true) => Err(CatalogError::SelfCheckUnexpected { id }),
        (None, true) => Ok(()),
        (Some(check), false) => validate_self_check(entry, embed, check)
            .map_err(|reason| CatalogError::SelfCheckShape { id, reason }),
    }
}

fn validate_file_roles(entry: &CatalogEntry) -> Result<(), CatalogError> {
    for backend in &entry.backends {
        let multiple = backend.family.as_deref() == Some("qwen3-asr");
        let maximum = if multiple { usize::MAX } else { 1 };
        let files = entry.backend_named_files(&backend.backend);
        for (role, min, max) in [
            ("model", 1, maximum),
            (
                "tokenizer",
                usize::from(entry.task != "read_page"),
                usize::from(entry.task != "read_page"),
            ),
            (
                "config",
                0,
                if entry.task == "read_page" {
                    0
                } else {
                    maximum
                },
            ),
            (
                "projector",
                usize::from(entry.task == "read_page"),
                usize::from(entry.task == "read_page"),
            ),
            ("layout", 0, usize::from(entry.task == "read_page")),
        ] {
            let count = files.clone().filter(|(_, file)| file.role == role).count();
            if count < min || count > max {
                return Err(CatalogError::RoleCardinality {
                    id: entry.id.clone(),
                    backend: backend.backend.clone(),
                    role,
                    count,
                });
            }
        }
    }
    Ok(())
}

fn profile_manifest(
    profile: &str,
    task: &str,
) -> Result<&'static synapse_parity::manifest::Manifest, String> {
    let manifest = &synapse_parity::manifest::compiled()
        .map_err(|error| error.to_string())?
        .typed;
    if task == "transcribe" {
        synapse_certify::self_check::speech::load(profile).map_err(|error| error.to_string())?;
        manifest
            .profile_entry(profile)
            .map_err(|error| error.to_string())?;
    } else {
        synapse_certify::self_check::load(profile).map_err(|error| error.to_string())?;
    }
    Ok(manifest)
}

fn validate_profile_files(entry: &CatalogEntry) -> Result<(), CatalogError> {
    for backend in &entry.backends {
        if backend.asr.is_some() {
            qwen_asr::validate_source_pins(entry, backend)?;
            continue;
        }
        let Some(profile) = backend.profile.as_deref() else {
            continue;
        };
        let manifest = profile_manifest(profile, &entry.task).map_err(|error| {
            CatalogError::SelfCheckShape {
                id: entry.id.clone(),
                reason: error.to_string(),
            }
        })?;
        let model = manifest
            .model(&entry.id)
            .expect("profile model was validated");
        for (_, file) in entry.backend_named_files(&backend.backend) {
            if model.files.get(&file.path) != Some(&file.sha256) {
                return Err(CatalogError::SelfCheckShape {
                    id: entry.id.clone(),
                    reason: format!("profile {profile} disagrees with pinned file {}", file.path),
                });
            }
        }
        if model.hf_repo != entry.upstream.hf_repo || model.hf_revision != entry.upstream.revision {
            return Err(CatalogError::SelfCheckShape {
                id: entry.id.clone(),
                reason: format!("profile {profile} disagrees with upstream"),
            });
        }
    }
    Ok(())
}

fn validate_backend(id: &str, task: &str, row: &CatalogBackend) -> Result<(), CatalogError> {
    if (row.backend == "cpu" || row.engine == crate::cpu_host::ENGINE)
        && (row.backend != "cpu"
            || row.engine != crate::cpu_host::ENGINE
            || task != "embed"
            || row.family.as_deref() != Some("gte-modernbert")
            || row.dtype.as_deref() != Some("f32")
            || row.execution.as_deref() != Some("explicit")
            || row.variant.is_some()
            || row.profile.is_some()
            || row.asr.is_some()
            || row.pooling.as_deref() != Some("mean")
            || row.normalize != Some(true)
            || row.dims != Some(384)
            || row.max_tokens != Some(8192))
    {
        return Err(CatalogError::Malformed(format!(
            "invalid processor embedding lane {id}/{}",
            row.backend
        )));
    }
    if task == "read_page" {
        if row.engine != "llama.cpp"
            || !matches!(row.backend.as_str(), "metal" | "vulkan")
            || row.profile.is_some()
            || row.asr.is_some()
            || row.variant.is_some()
            || row.max_duration_ms.is_some()
            || row.certified_max_duration_ms.is_some()
            || row.pooling.is_some()
            || row.normalize.is_some()
            || row.dims.is_some()
            || row.attention_units.is_some()
            || row
                .max_tokens
                .is_none_or(|n| n == 0 || n > u64::from(u32::MAX))
            || row.min_physical_memory_bytes.is_some()
        {
            return Err(CatalogError::Malformed(format!(
                "invalid page reading backend {id}/{}",
                row.backend
            )));
        }
        return if is_lower_hex(&row.fingerprint, 64) {
            Ok(())
        } else {
            Err(CatalogError::InvalidFingerprint {
                id: id.into(),
                backend: row.backend.clone(),
                fingerprint: row.fingerprint.clone(),
            })
        };
    }
    if let Some(bytes) = row.min_physical_memory_bytes {
        if bytes == 0 || task != "transcribe" || !matches!(row.backend.as_str(), "metal" | "ane") {
            return Err(CatalogError::InvalidBackendField {
                id: id.into(),
                backend: row.backend.clone(),
                field: "min_physical_memory_bytes",
                value: bytes.to_string(),
            });
        }
    }
    if row.asr.is_some() || row.family.as_deref() == Some("qwen3-asr") {
        return qwen_asr::validate_backend(id, task, row);
    }
    let backend = row.backend.clone();
    if !ALLOWED_ENGINES.contains(&row.engine.as_str()) {
        return Err(CatalogError::UnknownEngine {
            id: id.to_string(),
            backend,
            engine: row.engine.clone(),
        });
    }
    let missing = |field: &'static str| CatalogError::MissingBackendField {
        id: id.to_string(),
        backend: backend.clone(),
        field,
    };
    let invalid = |field: &'static str, value: String| CatalogError::InvalidBackendField {
        id: id.to_string(),
        backend: backend.clone(),
        field,
        value,
    };
    if let Some(variant) = &row.variant {
        if variant.len() > 16
            || !variant
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_lowercase)
            || !variant
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        {
            return Err(invalid("variant", variant.clone()));
        }
    }
    for (field, value) in [
        ("family", &row.family),
        ("dtype", &row.dtype),
        ("execution", &row.execution),
    ] {
        match value {
            None => return Err(missing(field)),
            Some(text) if text.trim().is_empty() => return Err(invalid(field, text.clone())),
            Some(_) => {}
        }
    }
    let profile_backend = match row.engine.as_str() {
        "owned-metal"
            if task == "transcribe"
                || row.variant.is_some()
                || synapse_parity::manifest::MULTILINGUAL_MODEL_SLUGS.contains(&id) =>
        {
            Some("metal")
        }
        "ane-direct-worker" => Some("ane"),
        "owned-cuda" => Some("cuda"),
        "owned-vulkan" => Some("vulkan"),
        _ => None,
    };
    if let Some(expected_backend) = profile_backend {
        let profile = row.profile.as_deref().ok_or_else(|| missing("profile"))?;
        let manifest =
            profile_manifest(profile, task).map_err(|error| invalid("profile", error))?;
        let declared = &manifest.profiles[profile];
        let lane = row.variant.as_ref().map_or_else(
            || row.engine.clone(),
            |variant| format!("{}-{variant}", row.engine),
        );
        if row.backend != expected_backend
            || declared.model != id
            || declared.lane.as_str() != lane
            || serde_json::to_value(declared.storage_dtype).expect("dtype serializes")
                != serde_json::json!(row.dtype)
        {
            return Err(invalid("profile", profile.into()));
        }
    } else if row.profile.is_some() {
        return Err(invalid(
            "profile",
            "legacy lanes do not use a manifest profile".into(),
        ));
    }
    if task == "transcribe" {
        let duration = row
            .max_duration_ms
            .ok_or_else(|| missing("max_duration_ms"))?;
        if let Some(certified) = row.certified_max_duration_ms {
            if certified == 0 || certified > duration {
                return Err(invalid("certified_max_duration_ms", certified.to_string()));
            }
        }
        let profile = crate::transcribe_host::TranscribeProfile::pinned(
            row.profile.as_deref().ok_or_else(|| missing("profile"))?,
        )
        .map_err(|error| invalid("profile", error.to_string()))?;
        if duration != profile.max_duration_ms
            || row.family.as_deref() != Some("parakeet-tdt")
            || row.execution.as_deref()
                != Some(if row.engine == "owned-metal" {
                    "explicit"
                } else {
                    "supervised"
                })
        {
            return Err(invalid(
                "max_duration_ms/family/execution",
                duration.to_string(),
            ));
        }
        for (field, present) in [
            ("max_tokens", row.max_tokens.is_some()),
            ("attention_units", row.attention_units.is_some()),
            ("pooling", row.pooling.is_some()),
            ("normalize", row.normalize.is_some()),
            ("dims", row.dims.is_some()),
        ] {
            if present {
                return Err(CatalogError::ForbiddenBackendField {
                    id: id.into(),
                    backend,
                    task: task.into(),
                    field,
                });
            }
        }
    } else {
        if row.certified_max_duration_ms.is_some() {
            return Err(CatalogError::ForbiddenBackendField {
                id: id.into(),
                backend,
                task: task.into(),
                field: "certified_max_duration_ms",
            });
        }
        if row.max_duration_ms.is_some() {
            return Err(CatalogError::ForbiddenBackendField {
                id: id.into(),
                backend,
                task: task.into(),
                field: "max_duration_ms",
            });
        }
        let attention_units = row
            .attention_units
            .ok_or_else(|| missing("attention_units"))?;
        let max_tokens = row.max_tokens.ok_or_else(|| missing("max_tokens"))?;
        if max_tokens == 0 {
            return Err(invalid("max_tokens", "0".to_string()));
        }
        if u128::from(attention_units) < u128::from(max_tokens) * u128::from(max_tokens) {
            return Err(CatalogError::AttentionUnitsBelowContext {
                id: id.to_string(),
                backend,
                attention_units,
                max_tokens,
            });
        }
        if task == "embed" {
            let pooling = row.pooling.as_ref().ok_or_else(|| missing("pooling"))?;
            if !ALLOWED_POOLING.contains(&pooling.as_str()) {
                return Err(invalid("pooling", pooling.clone()));
            }
            row.normalize.ok_or_else(|| missing("normalize"))?;
            match row.dims {
                None => return Err(missing("dims")),
                Some(0) => return Err(invalid("dims", "0".to_string())),
                Some(_) => {}
            }
        } else {
            for (field, present) in [
                ("pooling", row.pooling.is_some()),
                ("normalize", row.normalize.is_some()),
                ("dims", row.dims.is_some()),
            ] {
                if present {
                    return Err(CatalogError::EmbedFieldOnRerank {
                        id: id.to_string(),
                        backend,
                        field,
                    });
                }
            }
        }
    }
    if !is_lower_hex(&row.fingerprint, 64) {
        return Err(CatalogError::InvalidFingerprint {
            id: id.to_string(),
            backend,
            fingerprint: row.fingerprint.clone(),
        });
    }
    Ok(())
}

fn validate_self_check(entry: &CatalogEntry, embed: bool, check: &SelfCheck) -> Result<(), String> {
    if check.fixture_revision <= 0 {
        return Err(format!(
            "fixture_revision must be a positive integer, found {}",
            check.fixture_revision
        ));
    }
    if check.reference_tool.trim().is_empty() {
        return Err("reference_tool is empty".to_string());
    }
    if embed {
        if check.inputs.len() != EMBED_SELF_CHECK_INPUTS {
            return Err(format!(
                "embed self_check needs {EMBED_SELF_CHECK_INPUTS} inputs, found {}",
                check.inputs.len()
            ));
        }
        if !check
            .inputs
            .iter()
            .all(|input| matches!(input, SelfCheckInput::Text(_)))
        {
            return Err("embed self_check inputs must be strings".to_string());
        }
        if check.reference.scores.is_some() {
            return Err("embed self_check reference must not carry scores".to_string());
        }
        let vectors = check
            .reference
            .vectors
            .as_ref()
            .ok_or("embed self_check reference has no vectors")?;
        if vectors.len() != check.inputs.len() {
            return Err(format!(
                "embed self_check has {} inputs but {} reference vectors",
                check.inputs.len(),
                vectors.len()
            ));
        }
        // Every embed backend declares dims; the vectors must match each.
        for backend in entry
            .backends
            .iter()
            .filter(|backend| backend.profile.is_none())
        {
            let dims = backend.dims.unwrap_or_default();
            if let Some((index, vector)) = vectors
                .iter()
                .enumerate()
                .find(|(_, vector)| vector.len() as u64 != dims)
            {
                return Err(format!(
                    "reference vector {index} has {} values, backend '{}' declares dims {dims}",
                    vector.len(),
                    backend.backend
                ));
            }
        }
        if vectors.iter().flatten().any(|value| !value.is_finite()) {
            return Err("reference vectors must be finite".to_string());
        }
    } else {
        if check.inputs.len() != RERANK_SELF_CHECK_INPUTS {
            return Err(format!(
                "rerank self_check needs {RERANK_SELF_CHECK_INPUTS} inputs, found {}",
                check.inputs.len()
            ));
        }
        if check.reference.vectors.is_some() {
            return Err("rerank self_check reference must not carry vectors".to_string());
        }
        let scores = check
            .reference
            .scores
            .as_ref()
            .ok_or("rerank self_check reference has no scores")?;
        if scores.len() != check.inputs.len() {
            return Err(format!(
                "rerank self_check has {} inputs but {} score rows",
                check.inputs.len(),
                scores.len()
            ));
        }
        for (index, (input, row)) in check.inputs.iter().zip(scores).enumerate() {
            let SelfCheckInput::Rerank(input) = input else {
                return Err("rerank self_check inputs must be {query, candidates}".to_string());
            };
            if input.candidates.is_empty() {
                return Err(format!("rerank self_check input {index} has no candidates"));
            }
            if row.len() != input.candidates.len() {
                return Err(format!(
                    "rerank self_check input {index} has {} candidates but {} scores",
                    input.candidates.len(),
                    row.len()
                ));
            }
            // Scores are sigmoid(raw logit), so they lie in [0, 1].
            if row
                .iter()
                .any(|score| !(score.is_finite() && (0.0..=1.0).contains(score)))
            {
                return Err(format!(
                    "rerank self_check scores for input {index} must be finite and within [0, 1]"
                ));
            }
        }
    }
    Ok(())
}

/// The frozen load literals of one declared backend in this release.
struct FrozenBackend {
    backend: &'static str,
    engine: &'static str,
    profile: Option<&'static str>,
    family: &'static str,
    dtype: &'static str,
    execution: &'static str,
    attention_units: Option<u64>,
    max_tokens: Option<u64>,
    max_duration_ms: Option<u64>,
    pooling: Option<&'static str>,
    normalize: Option<bool>,
    dims: Option<u64>,
}

/// The frozen identity of one compiled catalog entry in this release.
struct FrozenEntry {
    id: &'static str,
    hf_repo: &'static str,
    revision: &'static str,
    default_for_task: bool,
    backends: &'static [FrozenBackend],
}

/// `max_tokens` 8192 needs `attention_units >= 8192²`.
const FROZEN_ATTENTION_UNITS: u64 = 67_108_864;
const FROZEN_MAX_TOKENS: u64 = 8192;

/// What this release ships. Changing any value here is a release decision
/// that needs new evidence records for the affected backends.
const FROZEN_ENTRIES: [FrozenEntry; 8] = [
    FrozenEntry {
        id: "bekko-embedding-a25m",
        hf_repo: "hotchpotch/bekko-embedding-v1-a25m",
        revision: "44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c",
        default_for_task: false,
        backends: &[
            FrozenBackend {
                backend: "metal",
                engine: "owned-metal",
                profile: Some("bekko-embedding-a25m.owned-metal"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("mean"),
                normalize: Some(true),
                dims: Some(384),
            },
            FrozenBackend {
                backend: "cuda",
                engine: "owned-cuda",
                profile: Some("bekko-embedding-a25m.owned-cuda"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("mean"),
                normalize: Some(true),
                dims: Some(384),
            },
            FrozenBackend {
                backend: "vulkan",
                engine: "owned-vulkan",
                profile: Some("bekko-embedding-a25m.owned-vulkan"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("mean"),
                normalize: Some(true),
                dims: Some(384),
            },
            FrozenBackend {
                backend: "cpu",
                engine: "owned-cpu",
                profile: None,
                family: "gte-modernbert",
                dtype: "f32",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("mean"),
                normalize: Some(true),
                dims: Some(384),
            },
        ],
    },
    FrozenEntry {
        id: "gte-modernbert-base",
        hf_repo: "Alibaba-NLP/gte-modernbert-base",
        revision: "e7f32e3c00f91d699e8c43b53106206bcc72bb22",
        default_for_task: false,
        backends: &[
            FrozenBackend {
                backend: "metal",
                engine: "owned-metal",
                profile: None,
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("cls"),
                normalize: Some(true),
                dims: Some(768),
            },
            FrozenBackend {
                backend: "ane",
                engine: "ane-direct-worker",
                profile: Some("gte-modernbert-base.ane-direct-worker"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("cls"),
                normalize: Some(true),
                dims: Some(768),
            },
            FrozenBackend {
                backend: "cuda",
                engine: "owned-cuda",
                profile: Some("gte-modernbert-base.owned-cuda"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("cls"),
                normalize: Some(true),
                dims: Some(768),
            },
            FrozenBackend {
                backend: "vulkan",
                engine: "owned-vulkan",
                profile: Some("gte-modernbert-base.owned-vulkan"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("cls"),
                normalize: Some(true),
                dims: Some(768),
            },
        ],
    },
    FrozenEntry {
        id: "gte-reranker-modernbert-base",
        hf_repo: "Alibaba-NLP/gte-reranker-modernbert-base",
        revision: "f7481e6055501a30fb19d090657df9ec1f79ab2c",
        default_for_task: true,
        backends: &[
            FrozenBackend {
                backend: "metal",
                engine: "owned-metal",
                profile: None,
                family: "gte-modernbert",
                dtype: "f32",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "metal",
                engine: "owned-metal",
                profile: Some("gte-reranker-modernbert-base.owned-metal-f16"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "metal",
                engine: "owned-metal",
                profile: Some("gte-reranker-modernbert-base.owned-metal-f16v2"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "cuda",
                engine: "owned-cuda",
                profile: Some("gte-reranker-modernbert-base.owned-cuda"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "vulkan",
                engine: "owned-vulkan",
                profile: Some("gte-reranker-modernbert-base.owned-vulkan"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
        ],
    },
    FrozenEntry {
        id: "mmbert-reranker-base",
        hf_repo: "ibrahima2222/mmbert-reranker-base",
        revision: "c7c5a363bb227f9bd999260f9a26d7638c1096d1",
        default_for_task: false,
        backends: &[
            FrozenBackend {
                backend: "metal",
                engine: "owned-metal",
                profile: Some("mmbert-reranker-base.owned-metal"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "cuda",
                engine: "owned-cuda",
                profile: Some("mmbert-reranker-base.owned-cuda"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "vulkan",
                engine: "owned-vulkan",
                profile: Some("mmbert-reranker-base.owned-vulkan"),
                family: "gte-modernbert",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
        ],
    },
    FrozenEntry {
        id: "parakeet-tdt-0.6b-v3",
        hf_repo: "nvidia/parakeet-tdt-0.6b-v3",
        revision: "541d1f99c6b0c3cd0b11a95167540bb8edefd82b",
        default_for_task: true,
        backends: &[
            FrozenBackend {
                backend: "metal",
                engine: "owned-metal",
                profile: Some("parakeet-tdt-0.6b-v3.owned-metal"),
                family: "parakeet-tdt",
                dtype: "f32",
                execution: "explicit",
                attention_units: None,
                max_tokens: None,
                max_duration_ms: Some(600_000),
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "ane",
                engine: "ane-direct-worker",
                profile: Some("parakeet-tdt-0.6b-v3.ane-direct-worker"),
                family: "parakeet-tdt",
                dtype: "f16",
                execution: "supervised",
                attention_units: None,
                max_tokens: None,
                max_duration_ms: Some(600_000),
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "cuda",
                engine: "owned-cuda",
                profile: Some("parakeet-tdt-0.6b-v3.owned-cuda"),
                family: "parakeet-tdt",
                dtype: "f32",
                execution: "supervised",
                attention_units: None,
                max_tokens: None,
                max_duration_ms: Some(600_000),
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "vulkan",
                engine: "owned-vulkan",
                profile: Some("parakeet-tdt-0.6b-v3.owned-vulkan"),
                family: "parakeet-tdt",
                dtype: "f32",
                execution: "supervised",
                attention_units: None,
                max_tokens: None,
                max_duration_ms: Some(600_000),
                pooling: None,
                normalize: None,
                dims: None,
            },
        ],
    },
    FrozenEntry {
        id: "qwen3-asr-1.7b",
        hf_repo: "Qwen/Qwen3-ASR-1.7B",
        revision: "7278e1e70fe206f11671096ffdd38061171dd6e5",
        default_for_task: false,
        backends: &[
            qwen_asr::frozen_backend(
                "metal",
                "owned-metal",
                "qwen3-asr-1.7b.owned-metal",
                "explicit",
            ),
            qwen_asr::frozen_backend(
                "cuda",
                "owned-cuda",
                "qwen3-asr-1.7b.owned-cuda",
                "supervised",
            ),
            qwen_asr::frozen_backend(
                "vulkan",
                "owned-vulkan",
                "qwen3-asr-1.7b.owned-vulkan",
                "supervised",
            ),
        ],
    },
    FrozenEntry {
        id: "qwen3-embedding-0.6b",
        hf_repo: "Qwen/Qwen3-Embedding-0.6B",
        revision: "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        default_for_task: true,
        backends: &[
            FrozenBackend {
                backend: "metal",
                engine: "owned-metal",
                profile: None,
                family: "qwen3-0.6b",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("last"),
                normalize: Some(true),
                dims: Some(1024),
            },
            FrozenBackend {
                backend: "ane",
                engine: "ane-direct-worker",
                profile: Some("qwen3-embedding-0.6b.ane-direct-worker"),
                family: "qwen3-0.6b",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("last"),
                normalize: Some(true),
                dims: Some(1024),
            },
            FrozenBackend {
                backend: "cuda",
                engine: "owned-cuda",
                profile: Some("qwen3-embedding-0.6b.owned-cuda"),
                family: "qwen3-0.6b",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("last"),
                normalize: Some(true),
                dims: Some(1024),
            },
            FrozenBackend {
                backend: "vulkan",
                engine: "owned-vulkan",
                profile: Some("qwen3-embedding-0.6b.owned-vulkan"),
                family: "qwen3-0.6b",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: Some("last"),
                normalize: Some(true),
                dims: Some(1024),
            },
        ],
    },
    FrozenEntry {
        id: "qwen3-reranker-0.6b",
        hf_repo: "Qwen/Qwen3-Reranker-0.6B",
        revision: "e61197ed45024b0ed8a2d74b80b4d909f1255473",
        default_for_task: false,
        backends: &[
            FrozenBackend {
                backend: "ane",
                engine: "ane-direct-worker",
                profile: Some("qwen3-reranker-0.6b.ane-direct-worker"),
                family: "qwen3-0.6b",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "cuda",
                engine: "owned-cuda",
                profile: Some("qwen3-reranker-0.6b.owned-cuda"),
                family: "qwen3-0.6b",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
            FrozenBackend {
                backend: "vulkan",
                engine: "owned-vulkan",
                profile: Some("qwen3-reranker-0.6b.owned-vulkan"),
                family: "qwen3-0.6b",
                dtype: "f16",
                execution: "explicit",
                attention_units: Some(FROZEN_ATTENTION_UNITS),
                max_tokens: Some(FROZEN_MAX_TOKENS),
                max_duration_ms: None,
                pooling: None,
                normalize: None,
                dims: None,
            },
        ],
    },
];

/// Schema validation plus the frozen-set rules that apply only to the
/// compiled catalog of this release.
pub(crate) fn validate_release(catalog: &Catalog) -> Result<(), CatalogError> {
    validate_schema(catalog)?;
    let expected: Vec<String> = FROZEN_ENTRIES
        .iter()
        .map(|entry| entry.id.to_string())
        .collect();
    let mut actual: Vec<String> = catalog
        .profiled_releases()
        .map(|entry| entry.id.clone())
        .collect();
    actual.sort();
    if actual != expected {
        return Err(CatalogError::FrozenIdSet { expected, actual });
    }
    for frozen in &FROZEN_ENTRIES {
        let entry = catalog
            .entry(frozen.id)
            .expect("the id set was checked above");
        let mismatch = |field: String, expected: String, actual: String| {
            Err(CatalogError::FrozenMismatch {
                id: entry.id.clone(),
                field,
                expected,
                actual,
            })
        };
        if entry.upstream.hf_repo != frozen.hf_repo {
            return mismatch(
                "upstream.hf_repo".into(),
                frozen.hf_repo.into(),
                entry.upstream.hf_repo.clone(),
            );
        }
        if entry.upstream.revision != frozen.revision {
            return mismatch(
                "upstream.revision".into(),
                frozen.revision.into(),
                entry.upstream.revision.clone(),
            );
        }
        if entry.default_for_task != frozen.default_for_task {
            return mismatch(
                "default_for_task".into(),
                frozen.default_for_task.to_string(),
                entry.default_for_task.to_string(),
            );
        }
        let expected_set: Vec<&str> = frozen.backends.iter().map(|row| row.backend).collect();
        let actual_set: Vec<&str> = entry
            .backends
            .iter()
            .map(|row| row.backend.as_str())
            .collect();
        if actual_set != expected_set {
            return mismatch(
                "backends".into(),
                format!("{expected_set:?}"),
                format!("{actual_set:?}"),
            );
        }
        for (row, frozen_row) in entry.backends.iter().zip(frozen.backends) {
            let variant = frozen_row.profile.and_then(|profile| {
                profile
                    .rsplit_once('.')?
                    .1
                    .strip_prefix(frozen_row.engine)?
                    .strip_prefix('-')
            });
            let preferred =
                frozen_row.profile == Some("gte-reranker-modernbert-base.owned-metal-f16v2");
            let literals: [(&str, String, String); 13] = [
                ("variant", show(variant), show(row.variant.as_deref())),
                (
                    "preferred",
                    preferred.to_string(),
                    row.preferred.to_string(),
                ),
                ("engine", frozen_row.engine.into(), row.engine.clone()),
                (
                    "profile",
                    show(frozen_row.profile),
                    show(row.profile.as_deref()),
                ),
                (
                    "family",
                    show(Some(frozen_row.family)),
                    show(row.family.as_deref()),
                ),
                (
                    "dtype",
                    show(Some(frozen_row.dtype)),
                    show(row.dtype.as_deref()),
                ),
                (
                    "execution",
                    show(Some(frozen_row.execution)),
                    show(row.execution.as_deref()),
                ),
                (
                    "attention_units",
                    show(frozen_row.attention_units),
                    show(row.attention_units),
                ),
                (
                    "max_tokens",
                    show(frozen_row.max_tokens),
                    show(row.max_tokens),
                ),
                (
                    "pooling",
                    show(frozen_row.pooling),
                    show(row.pooling.as_deref()),
                ),
                ("normalize", show(frozen_row.normalize), show(row.normalize)),
                ("dims", show(frozen_row.dims), show(row.dims)),
                (
                    "max_duration_ms",
                    show(frozen_row.max_duration_ms),
                    show(row.max_duration_ms),
                ),
            ];
            for (field, expected, actual) in literals {
                if expected != actual {
                    return mismatch(
                        format!("backends[{}].{field}", row.selector()),
                        expected,
                        actual,
                    );
                }
            }
        }
    }
    for entry in catalog.profiled_releases() {
        validate_profile_files(entry)?;
    }
    Ok(())
}

fn show<T: std::fmt::Display>(value: Option<T>) -> String {
    value.map_or_else(|| "absent".to_string(), |value| value.to_string())
}

#[cfg(test)]
mod fingerprint_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn metal_variants_have_exact_ids_shared_files_and_one_preferred_row() {
        let mut catalog = (*compiled_catalog().unwrap()).clone();
        let id = "gte-reranker-modernbert-base-metal-f16v2";
        let (entry, selector) = catalog.resolve_reserved(id).unwrap();
        assert_eq!(selector, Some("metal-f16v2"));
        let preferred = entry.backend(selector.unwrap()).unwrap();
        let legacy = entry.backend("metal").unwrap();
        assert_eq!(preferred.lane_id(&entry.id), id);
        assert_eq!(
            entry.backend("metal-f16").unwrap().lane_id(&entry.id),
            "gte-reranker-modernbert-base-metal-f16"
        );
        assert_eq!(
            legacy.lane_id(&entry.id),
            "gte-reranker-modernbert-base-metal"
        );
        assert_eq!(
            entry.backend_files(&legacy.backend),
            entry.backend_files(&preferred.backend)
        );
        assert_eq!(
            entry
                .backends_in_preference_order()
                .next()
                .unwrap()
                .lane_id(&entry.id),
            id
        );

        let entry = catalog
            .models
            .iter_mut()
            .find(|e| e.task == "rerank" && e.default_for_task)
            .unwrap();
        let index = entry.backends.iter().position(|row| row.preferred).unwrap();
        entry.backends[index].preferred = false;
        assert!(matches!(
            validate_schema(&catalog),
            Err(CatalogError::InvalidBackendField {
                field: "preferred",
                ..
            })
        ));
    }

    #[test]
    fn variant_file_membership_must_use_the_shared_backend_key() {
        let mut catalog = (*compiled_catalog().unwrap()).clone();
        let entry = catalog
            .models
            .iter_mut()
            .find(|e| e.task == "rerank" && e.default_for_task)
            .unwrap();
        entry.files[0].backends.push("metal-f16".into());
        assert!(matches!(
            validate_schema(&catalog),
            Err(CatalogError::FileBackendUndeclared { .. })
        ));
    }

    // Fetch the real checksum-named tokenizer inputs, then supply the original
    // Qwen checkpoint snapshot at the catalog's pinned revision. The verified
    // install path converts the checkpoint in an isolated cache; it never runs
    // accelerator inference or opens the production store.
    //
    // python3 scripts/fetch-token-identity-assets.py
    // SYNAPSE_TOKEN_IDENTITY_ASSETS="$PWD/target/token-identity-assets" \
    // SYNAPSE_GOLDEN_QWEN_SNAPSHOT="/path/to/pinned/qwen/snapshot" \
    //   cargo test -p synapse-module --lib \
    //   catalog::tests::qwen3_ane_catalog_install_matches_golden_identity \
    //   -- --ignored --exact --nocapture
    #[test]
    #[ignore = "requires checksum-pinned tokenizer and original checkpoint; no accelerator inference"]
    fn qwen3_ane_catalog_install_matches_golden_identity() {
        use super::fingerprint_tests::qwen3_ane_golden;
        use crate::{
            catalog_profile_lane_spec, catalog_runtime_tests::isolated_catalog_state, sha256_file,
            CatalogProfile, InlineConfig, JobConfig,
        };
        use std::{env, fs, path::PathBuf};
        use synapse_core::fingerprint::NumericProfile;

        let assets = PathBuf::from(
            env::var_os("SYNAPSE_TOKEN_IDENTITY_ASSETS").expect("SYNAPSE_TOKEN_IDENTITY_ASSETS"),
        );
        let snapshot = PathBuf::from(
            env::var_os("SYNAPSE_GOLDEN_QWEN_SNAPSHOT").expect("SYNAPSE_GOLDEN_QWEN_SNAPSHOT"),
        );
        let (root, state) = isolated_catalog_state("qwen3-ane-golden", false);
        let entry = state
            .runtime
            .release_catalog
            .entry("qwen3-embedding-0.6b")
            .unwrap();
        let backend = entry.backend("ane").unwrap();
        let files = entry.backend_files("ane");
        fs::create_dir_all(state.model_cache.blob_path("placeholder").parent().unwrap()).unwrap();
        for (role, source) in [
            ("tokenizer", assets.join(&files["tokenizer"].sha256)),
            ("model", snapshot.join(&files["model"].path)),
        ] {
            let file = &files[role];
            assert_eq!(
                fs::metadata(&source).unwrap().len(),
                file.size_bytes,
                "{role}"
            );
            assert_eq!(sha256_file(&source).unwrap(), file.sha256, "{role}");
            fs::copy(&source, state.model_cache.blob_path(&file.sha256)).unwrap();
        }
        let profile_id = backend.profile.as_deref().unwrap();
        let spec = catalog_profile_lane_spec(&state, entry, backend, profile_id, true).unwrap();
        assert_eq!(spec.fingerprint.0, qwen3_ane_golden::FINGERPRINT);
        assert_eq!(backend.fingerprint, qwen3_ane_golden::FINGERPRINT);
        assert_eq!(spec.model_id, "qwen3-embedding-0.6b-ane");
        let expected_engine: synapse_core::EngineIdentity =
            serde_json::from_slice(qwen3_ane_golden::ENGINE_IDENTITY).unwrap();
        assert_eq!(spec.engine_identity, expected_engine);
        assert_eq!(
            serde_json::to_vec(&spec.engine_identity).unwrap(),
            qwen3_ane_golden::ENGINE_IDENTITY
        );

        // StoredModelConfig retains hashes but not NumericProfile bytes. Rebuild
        // the profile from the returned install settings, then bind its hash to
        // the stored numeric_profile_id and fingerprint before comparing bytes.
        let inline = InlineConfig::default();
        let jobs = JobConfig::default();
        let mut numeric: NumericProfile = serde_json::from_value(json!({
            "model_digest": spec.artifact_digest,
            "quant": spec.quant,
            "engine": spec.engine_identity,
            "sanitized_tokenizer_digest": spec.tokenizer_sanitized_digest,
            "pooling": if spec.pooling == "last" { "last_token" } else { &spec.pooling },
            "normalization": if spec.normalize { "l2" } else { "none" },
            "dtype": spec.owned_dtype,
            "flash_attention": "disabled",
            "certified_shape": {
                "max_context_tokens": spec.max_tokens,
                "max_batch_tokens": inline.max_tokens,
                "max_micro_batch_tokens": jobs.bulk_quantum_tokens,
                "max_sequences": inline.max_items,
            },
            "thread_policy": "balanced",
        }))
        .unwrap();
        CatalogProfile::load(profile_id)
            .unwrap()
            .apply_numeric_profile(&mut numeric);
        assert_eq!(numeric.numeric_profile_id(), spec.numeric_profile_id);
        assert_eq!(numeric.fingerprint(), spec.fingerprint);
        assert_eq!(numeric.stable_bytes(), qwen3_ane_golden::STABLE_BYTES);
        drop(state);
        fs::remove_dir_all(root).unwrap();
    }

    fn sha(seed: char) -> String {
        seed.to_string().repeat(64)
    }

    /// Schema fixtures share a tokenizer path across embed and rerank entries.
    /// The compiled speech entry supplies the third task's default and profile.
    fn fixture() -> Value {
        let vector = json!([0.5, 0.5, 0.5, 0.5]);
        let mut doc = json!({
            "catalog_revision": 3,
            "models": [
                {
                    "id": "fixture-embed",
                    "task": "embed",
                    "name": "Fixture Embed",
                    "description": "An embedding fixture.",
                    "publisher": "Example",
                    "default_for_task": true,
                    "upstream": {"hf_repo": "fixture/embed", "revision": "a".repeat(40)},
                    "files": [
                        {"path": "model.safetensors", "role": "model", "sha256": sha('1'), "size_bytes": 100, "backends": ["metal"]},
                        {"path": "tokenizer.json", "role": "tokenizer", "sha256": sha('2'), "size_bytes": 20, "backends": ["metal"]},
                        {"path": "config.json", "role": "config", "sha256": sha('3'), "size_bytes": 3, "backends": ["metal"]}
                    ],
                    "backends": [
                        {"backend": "metal", "engine": "owned-metal", "family": "gte-modernbert", "dtype": "f16", "execution": "explicit", "attention_units": 256, "max_tokens": 16, "pooling": "cls", "normalize": true, "dims": 4, "fingerprint": sha('f')}
                    ],
                    "self_check": {
                        "fixture_revision": 1,
                        "reference_tool": "fixture tool 1.0",
                        "inputs": ["a", "b", "c", "d", "e", "f", "g", "h"],
                        "reference": {"vectors": [vector, vector, vector, vector, vector, vector, vector, vector]}
                    }
                },
                {
                    "id": "fixture-rerank",
                    "task": "rerank",
                    "name": "Fixture Rerank",
                    "description": "A reranking fixture.",
                    "publisher": "Example",
                    "default_for_task": true,
                    "upstream": {"hf_repo": "fixture/rerank", "revision": "b".repeat(40)},
                    "files": [
                        {"path": "model.safetensors", "role": "model", "sha256": sha('4'), "size_bytes": 200, "backends": ["metal"]},
                        {"path": "tokenizer.json", "role": "tokenizer", "sha256": sha('2'), "size_bytes": 20, "backends": ["metal"]}
                    ],
                    "backends": [
                        {"backend": "metal", "engine": "owned-metal", "family": "gte-modernbert", "dtype": "f32", "execution": "explicit", "attention_units": 256, "max_tokens": 16, "fingerprint": sha('e')}
                    ],
                    "self_check": {
                        "fixture_revision": 1,
                        "reference_tool": "fixture tool 1.0",
                        "inputs": [
                            {"query": "q1", "candidates": ["x", "y"]},
                            {"query": "q2", "candidates": ["x"]},
                            {"query": "q3", "candidates": ["x", "y", "z"]},
                            {"query": "q4", "candidates": ["x", "y"]}
                        ],
                        "reference": {"scores": [[0.9, 0.1], [0.5], [0.8, 0.2, 0.1], [0.3, 0.7]]}
                    }
                }
            ]
        });
        doc["models"].as_array_mut().unwrap().push(
            compiled_value()["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|entry| entry["task"] == "transcribe")
                .unwrap()
                .clone(),
        );
        doc
    }

    fn schema(document: &Value) -> Result<Catalog, CatalogError> {
        load_schema_valid(&document.to_string())
    }

    /// Applies `mutate` to the valid fixture and returns the schema error.
    fn schema_error(mutate: impl FnOnce(&mut Value)) -> CatalogError {
        let mut document = fixture();
        mutate(&mut document);
        schema(&document).expect_err("mutated fixture must fail schema validation")
    }

    fn embed(document: &mut Value) -> &mut Value {
        &mut document["models"][0]
    }

    fn rerank(document: &mut Value) -> &mut Value {
        &mut document["models"][1]
    }

    fn compiled_value() -> Value {
        serde_json::from_str(COMPILED_CATALOG_JSON).unwrap()
    }

    fn compiled_entry_index(id: &str) -> usize {
        compiled_value()["models"]
            .as_array()
            .unwrap()
            .iter()
            .position(|entry| entry["id"] == id)
            .unwrap()
    }

    /// Applies `mutate` to the compiled catalog and returns the release error.
    fn release_error(mutate: impl FnOnce(&mut Value)) -> CatalogError {
        let mut document = compiled_value();
        mutate(&mut document);
        load_release_valid(&document.to_string())
            .expect_err("mutated compiled catalog must fail release validation")
    }

    #[test]
    fn fixture_catalog_is_schema_valid_with_one_path_in_two_entries() {
        let catalog = schema(&fixture()).expect("fixture is schema-valid");
        let with_tokenizer = catalog
            .models
            .iter()
            .filter(|entry| entry.files.iter().any(|file| file.path == "tokenizer.json"))
            .count();
        assert_eq!(with_tokenizer, 3);
    }

    #[test]
    fn fixture_catalog_is_not_release_valid() {
        assert!(matches!(
            load_release_valid(&fixture().to_string()),
            Err(CatalogError::FrozenIdSet { .. })
        ));
    }

    #[test]
    fn schema_rejects_duplicate_entry_ids() {
        let error = schema_error(|doc| {
            let copy = doc["models"][0].clone();
            doc["models"].as_array_mut().unwrap().push(copy);
        });
        assert_eq!(
            error,
            CatalogError::DuplicateEntryId("fixture-embed".into())
        );
    }

    #[test]
    fn schema_rejects_invalid_entry_ids() {
        let error = schema_error(|doc| embed(doc)["id"] = json!("Fixture-Embed"));
        assert!(matches!(error, CatalogError::InvalidEntryId(_)), "{error}");
    }

    #[test]
    fn schema_rejects_a_catalog_id_equal_to_another_entrys_lane_id() {
        let error = schema_error(|doc| rerank(doc)["id"] = json!("fixture-embed-cuda"));
        assert_eq!(
            error,
            CatalogError::ReservedIdCollision {
                id: "fixture-embed-cuda".into(),
                owner: "fixture-embed".into()
            }
        );
    }

    #[test]
    fn schema_rejects_two_files_with_one_path_in_a_single_entry() {
        let error = schema_error(|doc| {
            let mut copy = embed(doc)["files"][2].clone();
            copy["path"] = json!("tokenizer.json");
            embed(doc)["files"][2] = copy;
        });
        assert_eq!(
            error,
            CatalogError::DuplicateFilePath {
                id: "fixture-embed".into(),
                path: "tokenizer.json".into()
            }
        );
    }

    #[test]
    fn schema_rejects_a_duplicate_backend_in_one_entry() {
        let error = schema_error(|doc| {
            let copy = embed(doc)["backends"][0].clone();
            embed(doc)["backends"].as_array_mut().unwrap().push(copy);
        });
        assert_eq!(
            error,
            CatalogError::DuplicateBackend {
                id: "fixture-embed".into(),
                backend: "metal".into()
            }
        );
    }

    #[test]
    fn schema_rejects_backend_values_outside_the_allowed_set() {
        for value in ["llama", "ort", "Metal"] {
            let error = schema_error(|doc| embed(doc)["backends"][0]["backend"] = json!(value));
            assert!(
                matches!(&error, CatalogError::UnknownBackend { backend, .. } if backend == value),
                "{value}: {error}"
            );
        }
    }

    #[test]
    fn schema_rejects_engines_outside_the_allowed_set() {
        for value in ["ort", "llama", "cpu"] {
            let error = schema_error(|doc| embed(doc)["backends"][0]["engine"] = json!(value));
            assert!(
                matches!(&error, CatalogError::UnknownEngine { engine, .. } if engine == value),
                "{value}: {error}"
            );
        }
    }

    #[test]
    fn profile_engines_require_their_backend_model_lane_and_dtype() {
        let catalog = compiled_catalog().unwrap();
        for entry in &catalog.models {
            for backend in entry.backends.iter().filter(|row| row.profile.is_some()) {
                validate_backend(&entry.id, &entry.task, backend).unwrap();
                let mut missing = backend.clone();
                missing.profile = None;
                assert!(matches!(
                    validate_backend(&entry.id, &entry.task, &missing),
                    Err(CatalogError::MissingBackendField {
                        field: "profile",
                        ..
                    })
                ));
                for field in ["backend", "model", "lane", "dtype"] {
                    let mut row = backend.clone();
                    let mut id = entry.id.as_str();
                    match field {
                        "backend" => {
                            // Only Apple's backends may name one.
                            row.min_physical_memory_bytes = None;
                            row.backend = if row.backend == "metal" {
                                "cuda"
                            } else {
                                "metal"
                            }
                            .into()
                        }
                        "model" => id = "another-model",
                        "lane" => {
                            row.profile = Some(format!(
                                "{}.{}",
                                entry.id,
                                if row.engine == "owned-cuda" {
                                    "owned-vulkan"
                                } else {
                                    "owned-cuda"
                                }
                            ))
                        }
                        "dtype" => {
                            row.dtype = Some(
                                if row.dtype.as_deref() == Some("f32") {
                                    "f16"
                                } else {
                                    "f32"
                                }
                                .into(),
                            )
                        }
                        _ => unreachable!(),
                    }
                    assert!(
                        matches!(
                            validate_backend(id, &entry.task, &row),
                            Err(CatalogError::InvalidBackendField {
                                field: "profile",
                                ..
                            })
                        ),
                        "{}-{}: {field}",
                        entry.id,
                        backend.backend
                    );
                }
            }
        }
    }

    #[test]
    fn schema_rejects_unknown_roles() {
        let error = schema_error(|doc| embed(doc)["files"][2]["role"] = json!("weights"));
        assert!(matches!(error, CatalogError::UnknownRole { .. }), "{error}");
    }

    #[test]
    fn schema_rejects_role_cardinality_violations() {
        let two_models = schema_error(|doc| embed(doc)["files"][2]["role"] = json!("model"));
        assert!(
            matches!(
                &two_models,
                CatalogError::RoleCardinality {
                    role: "model",
                    count: 2,
                    ..
                }
            ),
            "{two_models}"
        );
        let no_tokenizer = schema_error(|doc| {
            embed(doc)["files"].as_array_mut().unwrap().remove(1);
        });
        assert!(
            matches!(
                &no_tokenizer,
                CatalogError::RoleCardinality {
                    role: "tokenizer",
                    count: 0,
                    ..
                }
            ),
            "{no_tokenizer}"
        );
        let two_configs = schema_error(|doc| {
            let mut extra = embed(doc)["files"][2].clone();
            extra["path"] = json!("config-2.json");
            embed(doc)["files"].as_array_mut().unwrap().push(extra);
        });
        assert!(
            matches!(
                &two_configs,
                CatalogError::RoleCardinality {
                    role: "config",
                    count: 2,
                    ..
                }
            ),
            "{two_configs}"
        );
    }

    #[test]
    fn schema_rejects_empty_or_undeclared_file_backends() {
        let empty = schema_error(|doc| embed(doc)["files"][0]["backends"] = json!([]));
        assert!(
            matches!(empty, CatalogError::FileBackendsEmpty { .. }),
            "{empty}"
        );
        let undeclared =
            schema_error(|doc| embed(doc)["files"][0]["backends"] = json!(["metal", "ane"]));
        assert!(
            matches!(&undeclared, CatalogError::FileBackendUndeclared { backend, .. } if backend == "ane"),
            "{undeclared}"
        );
    }

    #[test]
    fn schema_rejects_embed_only_fields_on_rerank_backends() {
        for (field, value) in [
            ("pooling", json!("cls")),
            ("normalize", json!(true)),
            ("dims", json!(768)),
        ] {
            let error = schema_error(|doc| rerank(doc)["backends"][0][field] = value);
            assert!(
                matches!(&error, CatalogError::EmbedFieldOnRerank { field: found, .. } if *found == field),
                "{field}: {error}"
            );
        }
    }

    #[test]
    fn schema_rejects_embed_backends_missing_embed_fields() {
        for field in ["pooling", "normalize", "dims"] {
            let error = schema_error(|doc| {
                embed(doc)["backends"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove(field);
            });
            assert!(
                matches!(&error, CatalogError::MissingBackendField { field: found, .. } if *found == field),
                "{field}: {error}"
            );
        }
    }

    #[test]
    fn schema_rejects_backends_missing_load_fields() {
        for field in [
            "family",
            "dtype",
            "execution",
            "attention_units",
            "max_tokens",
        ] {
            let error = schema_error(|doc| {
                embed(doc)["backends"][0]
                    .as_object_mut()
                    .unwrap()
                    .remove(field);
            });
            assert!(
                matches!(&error, CatalogError::MissingBackendField { field: found, .. } if *found == field),
                "{field}: {error}"
            );
        }
    }

    #[test]
    fn schema_rejects_attention_units_below_max_tokens_squared() {
        let error = schema_error(|doc| embed(doc)["backends"][0]["attention_units"] = json!(255));
        assert_eq!(
            error,
            CatalogError::AttentionUnitsBelowContext {
                id: "fixture-embed".into(),
                backend: "metal".into(),
                attention_units: 255,
                max_tokens: 16
            }
        );
    }

    #[test]
    fn schema_rejects_revisions_that_are_not_40_lowercase_hex() {
        for revision in [
            "main".to_string(),
            "a".repeat(39),
            "A".repeat(40),
            "g".repeat(40),
        ] {
            let error = schema_error(|doc| embed(doc)["upstream"]["revision"] = json!(revision));
            assert!(
                matches!(error, CatalogError::InvalidRevision { .. }),
                "{revision}: {error}"
            );
        }
    }

    #[test]
    fn schema_rejects_sha256_and_fingerprints_that_are_not_64_lowercase_hex() {
        for bad in ["A".repeat(64), "a".repeat(63), "z".repeat(64)] {
            let sha = schema_error(|doc| embed(doc)["files"][0]["sha256"] = json!(bad));
            assert!(
                matches!(sha, CatalogError::InvalidSha256 { .. }),
                "{bad}: {sha}"
            );
            let fingerprint =
                schema_error(|doc| embed(doc)["backends"][0]["fingerprint"] = json!(bad));
            assert!(
                matches!(fingerprint, CatalogError::InvalidFingerprint { .. }),
                "{bad}: {fingerprint}"
            );
        }
    }

    #[test]
    fn schema_rejects_self_check_against_the_backends_rule() {
        let missing = schema_error(|doc| {
            embed(doc).as_object_mut().unwrap().remove("self_check");
        });
        assert!(
            matches!(missing, CatalogError::SelfCheckMissing { .. }),
            "{missing}"
        );
        let unexpected = schema_error(|doc| {
            let entry = rerank(doc);
            entry["backends"] = json!([]);
            entry["files"] = json!([]);
        });
        assert!(
            matches!(unexpected, CatalogError::SelfCheckUnexpected { .. }),
            "{unexpected}"
        );
    }

    #[test]
    fn schema_accepts_an_entry_with_no_backends_files_or_self_check() {
        let mut document = fixture();
        let entry = rerank(&mut document);
        entry["backends"] = json!([]);
        entry["files"] = json!([]);
        entry.as_object_mut().unwrap().remove("self_check");
        schema(&document).expect("a listed, never-runnable entry is schema-valid");
    }

    fn self_check_reason(error: CatalogError) -> String {
        match error {
            CatalogError::SelfCheckShape { reason, .. } => reason,
            other => panic!("expected a self_check shape error, got {other}"),
        }
    }

    #[test]
    fn schema_rejects_embed_self_checks_without_8_inputs_of_dims_vectors() {
        let seven = schema_error(|doc| {
            let check = &mut embed(doc)["self_check"];
            check["inputs"].as_array_mut().unwrap().pop();
            check["reference"]["vectors"].as_array_mut().unwrap().pop();
        });
        assert!(self_check_reason(seven).contains("needs 8 inputs"));
        let short_vector = schema_error(|doc| {
            embed(doc)["self_check"]["reference"]["vectors"][5] = json!([0.5, 0.5, 0.5]);
        });
        assert!(self_check_reason(short_vector).contains("reference vector 5 has 3 values"));
        let seven_vectors = schema_error(|doc| {
            embed(doc)["self_check"]["reference"]["vectors"]
                .as_array_mut()
                .unwrap()
                .pop();
        });
        assert!(self_check_reason(seven_vectors).contains("7 reference vectors"));
    }

    #[test]
    fn schema_rejects_rerank_self_checks_without_4_inputs_and_matching_scores() {
        let three = schema_error(|doc| {
            let check = &mut rerank(doc)["self_check"];
            check["inputs"].as_array_mut().unwrap().pop();
            check["reference"]["scores"].as_array_mut().unwrap().pop();
        });
        assert!(self_check_reason(three).contains("needs 4 inputs"));
        let short_row = schema_error(|doc| {
            rerank(doc)["self_check"]["reference"]["scores"][2] = json!([0.8, 0.2]);
        });
        assert!(self_check_reason(short_row).contains("input 2 has 3 candidates but 2 scores"));
    }

    #[test]
    fn schema_rejects_non_positive_catalog_revisions() {
        for revision in [0, -1] {
            let error = schema_error(|doc| doc["catalog_revision"] = json!(revision));
            assert_eq!(error, CatalogError::NonPositiveCatalogRevision(revision));
        }
    }

    #[test]
    fn schema_requires_exactly_one_default_per_task() {
        let none = schema_error(|doc| rerank(doc)["default_for_task"] = json!(false));
        assert_eq!(
            none,
            CatalogError::DefaultForTask {
                task: "rerank".into(),
                count: 0
            }
        );
        let two = schema_error(|doc| {
            let mut copy = doc["models"][0].clone();
            copy["id"] = json!("fixture-embed-two");
            doc["models"].as_array_mut().unwrap().push(copy);
        });
        assert_eq!(
            two,
            CatalogError::DefaultForTask {
                task: "embed".into(),
                count: 2
            }
        );
    }

    #[test]
    fn schema_rejects_embed_entries_that_mention_rerank() {
        for field in ["id", "name", "description"] {
            let error = schema_error(|doc| embed(doc)[field] = json!("fixture-reranker"));
            assert!(
                matches!(error, CatalogError::RerankWordInEmbedEntry { .. }),
                "{field}: {error}"
            );
        }
        let upper = schema_error(|doc| embed(doc)["name"] = json!("Fixture Reranker"));
        assert!(
            matches!(upper, CatalogError::RerankWordInEmbedEntry { .. }),
            "{upper}"
        );
    }

    #[test]
    fn suited_for_accepts_only_nonempty_text_and_code_lists() {
        for invalid in [json!([]), json!(["image"]), json!(null)] {
            let error = schema_error(|doc| doc["models"][0]["suited_for"] = invalid);
            assert!(matches!(error, CatalogError::Malformed(_)), "{error}");
        }
        let catalog = compiled_catalog().unwrap();
        let mut document = serde_json::to_value(catalog).unwrap();
        document["models"][0]["suited_for"] = json!(["text", "code"]);
        let updated = parse_catalog(&document.to_string()).unwrap();
        assert_eq!(
            updated.models[0].suited_for,
            Some(vec![SuitedFor::Text, SuitedFor::Code])
        );
        assert_eq!(
            updated.models[0].manifest_digest(),
            catalog.models[0].manifest_digest()
        );
    }

    #[test]
    fn query_template_needs_a_place_for_the_text() {
        for invalid in ["Query:", "{text} {text}", "{task} {task} {text}"] {
            let error = schema_error(|doc| embed(doc)["query_template"] = json!(invalid));
            assert!(matches!(error, CatalogError::Malformed(_)), "{error}");
        }
        for entry in &compiled_catalog().unwrap().models {
            let expected =
                (entry.id == "qwen3-embedding-0.6b").then_some("Instruct: {task}\nQuery:{text}");
            assert_eq!(entry.query_template.as_deref(), expected, "{}", entry.id);
        }
    }

    #[test]
    fn schema_rejects_unknown_fields() {
        let error = schema_error(|doc| embed(doc)["backends"][0]["quant"] = json!("q8"));
        assert!(matches!(error, CatalogError::Malformed(_)), "{error}");
    }

    #[test]
    fn compiled_catalog_passes_release_validation() {
        let catalog = compiled_catalog().expect("compiled models.json is release-valid");
        assert_eq!(catalog.catalog_revision, 2);
    }

    #[test]
    fn certified_duration_is_positive_bounded_and_transcribe_only() {
        let index = compiled_entry_index("parakeet-tdt-0.6b-v3");
        for certified in [0, 600_001] {
            let mut doc = compiled_value();
            doc["models"][index]["backends"][0]["certified_max_duration_ms"] = json!(certified);
            assert!(matches!(
                schema(&doc),
                Err(CatalogError::InvalidBackendField {
                    field: "certified_max_duration_ms",
                    ..
                })
            ));
        }
        for certified in [1, 81_850, 600_000] {
            let mut doc = compiled_value();
            doc["models"][index]["backends"][0]["certified_max_duration_ms"] = json!(certified);
            let asr_index = compiled_entry_index(qwen_asr::MODEL);
            doc["models"][asr_index]["backends"][0]["certified_max_duration_ms"] = json!(certified);
            let catalog = schema(&doc).unwrap();
            assert_eq!(
                catalog.models[index].backends[0].effective_max_duration_ms(),
                Some(certified)
            );
        }
        for task_index in [0, 1] {
            let mut doc = compiled_value();
            doc["models"][task_index]["backends"][0]["certified_max_duration_ms"] = json!(81_850);
            assert!(matches!(
                schema(&doc),
                Err(CatalogError::ForbiddenBackendField {
                    field: "certified_max_duration_ms",
                    ..
                })
            ));
        }
        for entry in &compiled_catalog().unwrap().models {
            for backend in &entry.backends {
                let capped = entry.task == "transcribe" && backend.backend == "ane";
                assert_eq!(backend.certified_max_duration_ms, capped.then_some(81_850));
                assert_eq!(
                    backend.effective_max_duration_ms(),
                    if capped {
                        Some(81_850)
                    } else {
                        backend.max_duration_ms
                    }
                );
            }
        }
    }

    #[test]
    fn transcribe_catalog_requires_audio_fields_and_forbids_token_fields() {
        let index = compiled_entry_index("parakeet-tdt-0.6b-v3");
        for field in ["profile", "family", "dtype", "execution", "max_duration_ms"] {
            let mut doc = compiled_value();
            doc["models"][index]["backends"][0]
                .as_object_mut()
                .unwrap()
                .remove(field);
            assert!(
                matches!(schema(&doc), Err(CatalogError::MissingBackendField { field: f, .. }) if f == field),
                "{field}"
            );
        }
        for (field, value) in [
            ("max_tokens", json!(8192)),
            ("attention_units", json!(67108864)),
            ("pooling", json!("cls")),
            ("normalize", json!(true)),
            ("dims", json!(1024)),
        ] {
            let mut doc = compiled_value();
            doc["models"][index]["backends"][0][field] = value;
            assert!(
                matches!(schema(&doc), Err(CatalogError::ForbiddenBackendField { field: f, .. }) if f == field),
                "{field}"
            );
        }
        let mut doc = compiled_value();
        doc["models"][index]["self_check"] = doc["models"][0]["self_check"].clone();
        assert!(matches!(
            schema(&doc),
            Err(CatalogError::SelfCheckUnexpected { .. })
        ));
        for task_index in [0, 1] {
            let mut doc = compiled_value();
            doc["models"][task_index]["backends"][0]["max_duration_ms"] = json!(600000);
            assert!(matches!(
                schema(&doc),
                Err(CatalogError::ForbiddenBackendField {
                    field: "max_duration_ms",
                    ..
                })
            ));
        }
        for count in [0, 2] {
            let mut catalog = compiled_catalog().unwrap().clone();
            catalog.models[index].default_for_task = count != 0;
            if count == 2 {
                let mut copy = catalog.models[index].clone();
                copy.id = "second-speech".into();
                copy.backends.clear();
                copy.files.clear();
                catalog.models.push(copy);
            }
            assert!(
                matches!(validate_schema(&catalog), Err(CatalogError::DefaultForTask { task, count: actual }) if task == "transcribe" && count == actual)
            );
        }
    }

    #[test]
    fn compiled_catalog_declares_the_eight_frozen_entries() {
        let catalog = compiled_catalog().unwrap();
        let ids: Vec<&str> = catalog
            .profiled_releases()
            .map(|entry| entry.id.as_str())
            .collect();
        assert_eq!(
            ids,
            [
                "gte-modernbert-base",
                "gte-reranker-modernbert-base",
                "qwen3-embedding-0.6b",
                "qwen3-reranker-0.6b",
                "parakeet-tdt-0.6b-v3",
                "qwen3-asr-1.7b",
                "bekko-embedding-a25m",
                "mmbert-reranker-base"
            ]
        );
        for (id, lanes) in [
            ("gte-modernbert-base", 4),
            ("gte-reranker-modernbert-base", 5),
            ("qwen3-embedding-0.6b", 4),
        ] {
            let entry = catalog.entry(id).unwrap();
            assert_eq!(entry.backends.len(), lanes, "{id}");
            let metal = entry.backend("metal").unwrap();
            assert_eq!(metal.engine, "owned-metal");
            assert_eq!(metal.attention_units, Some(67_108_864));
            assert_eq!(metal.max_tokens, Some(8192));
            assert_ne!(
                metal.fingerprint,
                "0".repeat(64),
                "{id} fingerprint was minted"
            );
            let files = entry.backend_files("metal");
            assert_eq!(
                files.keys().copied().collect::<Vec<_>>(),
                ["config", "model", "tokenizer"],
                "{id}"
            );
            assert!(files.values().all(|file| file.size_bytes > 0));
            let check = entry.self_check.as_ref().unwrap();
            assert_eq!(check.fixture_revision, 2);
            assert!(check.reference_tool.contains("transformers 5.16.1"));
            assert!(check.reference_tool.contains("torch 2.14.0"));
            assert!(check
                .reference_tool
                .contains("bench/parity/reference/generate_reference.py --catalog"));
        }
        let qwen_reranker = catalog.entry("qwen3-reranker-0.6b").unwrap();
        assert_eq!(qwen_reranker.backends.len(), 3);
        assert_eq!(qwen_reranker.files.len(), 2);
        assert!(qwen_reranker.self_check.is_none());
        // ANE backends check against fp32 reference inputs and expected outputs
        // from bench/parity, using the SHA-256-checked selection embedded by the
        // certifier. Require those references to load without keeping a second
        // copy of their scores or vectors in the browsing catalog.
        for id in [
            "gte-modernbert-base",
            "qwen3-embedding-0.6b",
            "qwen3-reranker-0.6b",
        ] {
            let entry = catalog.entry(id).unwrap();
            let ane = entry.backend("ane").unwrap();
            assert_eq!(lane_id(id, "ane"), format!("{id}-ane"));
            assert_eq!(ane.engine, "ane-direct-worker");
            assert_eq!(
                ane.profile.as_deref(),
                Some(format!("{id}.ane-direct-worker").as_str())
            );
            assert_eq!(ane.max_tokens, Some(8192));
            assert!(synapse_certify::self_check::load(ane.profile.as_deref().unwrap()).is_ok());
        }
        assert_eq!(
            qwen_reranker.upstream.revision,
            "e61197ed45024b0ed8a2d74b80b4d909f1255473"
        );
        assert_eq!(
            catalog
                .entry("gte-reranker-modernbert-base")
                .unwrap()
                .upstream
                .revision,
            "f7481e6055501a30fb19d090657df9ec1f79ab2c"
        );
        assert_eq!(
            catalog
                .profiled_releases()
                .map(|entry| entry.backends.len())
                .sum::<usize>(),
            30
        );
        for entry in catalog.profiled_releases() {
            for backend in &entry.backends {
                assert_ne!(
                    backend.fingerprint,
                    "0".repeat(64),
                    "{}-{} fingerprint must be minted on Linux and Windows before merge",
                    entry.id,
                    backend.backend
                );
            }
        }
    }

    #[test]
    fn release_rejects_id_sets_other_than_the_frozen_set() {
        let missing = release_error(|doc| {
            // Remove an entry that is no task's default, so the general schema's
            // one-default-per-task check passes and the frozen id set is tested.
            let index = compiled_entry_index("qwen3-reranker-0.6b");
            doc["models"].as_array_mut().unwrap().remove(index);
        });
        assert!(
            matches!(missing, CatalogError::FrozenIdSet { .. }),
            "{missing}"
        );
        let extra = release_error(|doc| {
            // Copy an entry that passes the general catalog schema so this tests
            // rejection of a model id outside the release's approved list. An
            // entry with a manifest profile for another model would fail the
            // profile-to-model consistency check before reaching that rejection.
            let mut copy = doc["models"][1].clone();
            copy["backends"]
                .as_array_mut()
                .unwrap()
                .retain(|row| row["backend"] == "metal" && row["variant"].is_null());
            for file in copy["files"].as_array_mut().unwrap() {
                file["backends"] = json!(["metal"]);
            }
            copy["id"] = json!("minilm");
            copy["default_for_task"] = json!(false);
            doc["models"].as_array_mut().unwrap().push(copy);
        });
        assert!(matches!(extra, CatalogError::FrozenIdSet { .. }), "{extra}");
    }

    #[test]
    fn existing_catalog_lane_ids_and_fingerprints_are_unchanged() {
        let catalog = compiled_catalog().unwrap();
        let pins = [
            (
                "bekko-embedding-a25m",
                "cpu",
                "721d12cee144da5944fd85db4a8613ec1fb3200b897f47f3a6a8e205e02b5c2c",
            ),
            (
                "bekko-embedding-a25m",
                "metal",
                "85b0988a4ffc341deb87b5a4449bda95f52b7440df357dfdd6523b77b23a4fa5",
            ),
            (
                "bekko-embedding-a25m",
                "cuda",
                "56b878feebe43c882885225d21b61597511f5da275d36146ac4cc64e6de25bda",
            ),
            (
                "bekko-embedding-a25m",
                "vulkan",
                "a406b1468f256d960ff1a81382245818db03441cffee171b05fa3235e8911085",
            ),
            (
                "mmbert-reranker-base",
                "metal",
                "0e2ce8905fcbfcd926e288ef8735d84e9af07ad79c19436f16db839bb0a6abac",
            ),
            (
                "mmbert-reranker-base",
                "cuda",
                "a59163b6a9d7bd833a21603d5b25c83f073d6e1834d18f3d344266acd59e342b",
            ),
            (
                "mmbert-reranker-base",
                "vulkan",
                "0921aa306aad52fca0c1703babc8b5488add7beed8ee3476a9c7908b71cf87e1",
            ),
            // This catalog lane's fingerprint changed on purpose: it opts in to
            // f16 weight projections, recorded in its engine identity as
            // projection_dtype = f16 and graph revision 5. It was
            // b904dd7b9b8b1ca713f489127bde3566467aedfaffe8c3286031a65e1f1027f3
            // without the opt-in. The reranker also intentionally changes from
            // logits to probabilities; all other listed lanes retain their pins.
            (
                "gte-modernbert-base",
                "metal",
                "471684f94ff4cd408c35e93441c8a1d95907fa684f852893835171f9db22c126",
            ),
            (
                "gte-modernbert-base",
                "ane",
                "fa07e22359bfdff6deb529b64db81adf54ca0c6e23f146a0bc48ee3eadd08c5a",
            ),
            (
                "gte-reranker-modernbert-base",
                "metal",
                // Sigmoid changes the served scores from logits to probabilities,
                // so rerank_readout in the numeric identity intentionally changes
                // this pin from 6da1fa7f1dfa0c7c883dd34ca9c3e5d06e50ceaaabbb13d49fd7b7b291b0b9b9.
                "f6c27197647b9d6302971dcda763d23391d5c7e7d45e78606e826bdf0bac4c4d",
            ),
            (
                "qwen3-embedding-0.6b",
                "metal",
                "62b20d3a03d6e17a6022925dc3c5da4766bc89b1e11233d8c5c10d146871b37c",
            ),
            (
                "qwen3-embedding-0.6b",
                "ane",
                "5f7ac7cdbf63e71f04405b2130b2bde8eb7b307e5d929419bcd747b129806a6b",
            ),
            (
                "qwen3-reranker-0.6b",
                "ane",
                "afa50ba3e4c56f42c750d10751f91b700f812c73862bdec8977d3a3db169aef3",
            ),
            (
                "gte-modernbert-base",
                "cuda",
                "5f07dca3b028ed3db106e4f9d05ad0452ea43199c0830e600a480b0c2eb81010",
            ),
            (
                "gte-modernbert-base",
                "vulkan",
                "9d281846adc39572fcc10bdd06ee43eefd17d45f4702a85a05e0ca285a922182",
            ),
            (
                "gte-reranker-modernbert-base",
                "metal-f16",
                "73d1b58a381d32fe38875d824b947b5f93312354db66e0e9ec9e7ac4dd30877f",
            ),
            (
                "gte-reranker-modernbert-base",
                "metal-f16v2",
                "7a1907e3488b3a5a616ad658ade91798c745de59363962d14dbc09e0c93e0d5a",
            ),
            (
                "gte-reranker-modernbert-base",
                "cuda",
                "829c20af3757ecd5bb53ab89507ff64d4382225688f5888d6236ffc1670f2d4d",
            ),
            (
                "gte-reranker-modernbert-base",
                "vulkan",
                "160e6ae78d2bad1aa4b5a8a4125dc0f2e820e2aea5509057d7ac7cd656426c99",
            ),
            (
                "qwen3-embedding-0.6b",
                "cuda",
                "9628e6a8b0f30e9eb459f09cfb985306bbbaf2440579d38660e9795c4353554b",
            ),
            (
                "qwen3-embedding-0.6b",
                "vulkan",
                "9a33500fe3db4e4ff48e1afd8319f195e18a64a79d955e1dfaa5e4b3ee54aeb9",
            ),
            (
                "qwen3-reranker-0.6b",
                "cuda",
                "28ac017d49cf3ec25f1a343a5316287cfeefb131ac6ed5bbf3c56ca392090688",
            ),
            (
                "qwen3-reranker-0.6b",
                "vulkan",
                "be2a9be41f50a203e9b2ae9dbd7a998eb6522f9376aa40224a3a588357c947d7",
            ),
            (
                "parakeet-tdt-0.6b-v3",
                "metal",
                "a9fd8c153e040e61e457d4c8e40b942e2d91310501c9ec56510c994db319dcf6",
            ),
            (
                "parakeet-tdt-0.6b-v3",
                "ane",
                "716c0d8eb47500d371fe218beaa0e89853c105530fb457e425653375139abc19",
            ),
            (
                "parakeet-tdt-0.6b-v3",
                "cuda",
                "be2c2b674600f7230a853c7d7023ad5844b61a246525825c9bcec7d1c462e782",
            ),
            (
                "parakeet-tdt-0.6b-v3",
                "vulkan",
                "2db5308d1a3612e99e9e507c4ffe2fe85096cf8f8eeea5d6e15a8e0de85b9393",
            ),
            (
                "qwen3-asr-1.7b",
                "metal",
                "411ce5158d375128851517fe0460e6e4dab7a8ac8343341acf69c80356b0dfa5",
            ),
            (
                "qwen3-asr-1.7b",
                "cuda",
                "c5feb9f968f73192b14184b63962b671d1b71223a9c6ec5079433e00a372b6c5",
            ),
            (
                "qwen3-asr-1.7b",
                "vulkan",
                "a5ff92fcdf7a5726c63c390995440f3caec528ef6b7029fcd653ada574b58f00",
            ),
        ];
        assert_eq!(
            pins.len(),
            catalog
                .profiled_releases()
                .map(|entry| entry.backends.len())
                .sum::<usize>()
        );
        for (id, backend, fingerprint) in pins {
            assert_eq!(lane_id(id, backend), format!("{id}-{backend}"));
            assert_eq!(
                catalog
                    .entry(id)
                    .unwrap()
                    .backend(backend)
                    .unwrap()
                    .fingerprint,
                fingerprint
            );
        }
    }

    #[test]
    fn release_rejects_the_gte_reranker_revision_on_qwen3_reranker() {
        let index = compiled_entry_index("qwen3-reranker-0.6b");
        let error = release_error(|doc| {
            doc["models"][index]["upstream"]["revision"] =
                json!("f7481e6055501a30fb19d090657df9ec1f79ab2c");
        });
        assert!(
            matches!(&error, CatalogError::FrozenMismatch { id, field, .. }
                if id == "qwen3-reranker-0.6b" && field == "upstream.revision"),
            "{error}"
        );
    }

    #[test]
    fn release_rejects_a_changed_repo_or_revision() {
        let index = compiled_entry_index("gte-modernbert-base");
        let revision = release_error(|doc| {
            doc["models"][index]["upstream"]["revision"] = json!("0".repeat(40));
        });
        assert!(
            matches!(&revision, CatalogError::FrozenMismatch { field, .. } if field == "upstream.revision"),
            "{revision}"
        );
        let repo = release_error(|doc| {
            doc["models"][index]["upstream"]["hf_repo"] = json!("Alibaba-NLP/gte-modernbert-large");
        });
        assert!(
            matches!(&repo, CatalogError::FrozenMismatch { field, .. } if field == "upstream.hf_repo"),
            "{repo}"
        );
    }

    #[test]
    fn release_rejects_backend_sets_outside_the_frozen_set() {
        let index = compiled_entry_index("gte-modernbert-base");
        let missing_cuda = release_error(|doc| {
            let entry = &mut doc["models"][index];
            entry["backends"]
                .as_array_mut()
                .unwrap()
                .retain(|row| row["backend"] != "cuda");
            for file in entry["files"].as_array_mut().unwrap() {
                file["backends"]
                    .as_array_mut()
                    .unwrap()
                    .retain(|backend| backend != "cuda");
            }
        });
        assert!(
            matches!(&missing_cuda, CatalogError::FrozenMismatch { field, .. } if field == "backends"),
            "{missing_cuda}"
        );
        let reordered = release_error(|doc| {
            doc["models"][index]["backends"]
                .as_array_mut()
                .unwrap()
                .swap(2, 3);
        });
        assert!(
            matches!(&reordered, CatalogError::FrozenMismatch { field, .. } if field == "backends"),
            "{reordered}"
        );
        let qwen_reranker = compiled_entry_index("qwen3-reranker-0.6b");
        let gte_reranker = compiled_entry_index("gte-reranker-modernbert-base");
        let runnable_qwen_reranker = release_error(|doc| {
            let donor = doc["models"][gte_reranker].clone();
            let entry = &mut doc["models"][qwen_reranker];
            entry["backends"] = json!([donor["backends"][0].clone()]);
            entry["files"] = donor["files"].clone();
            for file in entry["files"].as_array_mut().unwrap() {
                file["backends"] = json!(["metal"]);
            }
            entry["self_check"] = donor["self_check"].clone();
        });
        assert!(
            matches!(&runnable_qwen_reranker, CatalogError::FrozenMismatch { id, field, .. }
                if id == "qwen3-reranker-0.6b" && field == "backends"),
            "{runnable_qwen_reranker}"
        );
    }

    #[test]
    fn release_rejects_load_literals_outside_the_frozen_set() {
        let cases: [(&str, &str, Value); 6] = [
            ("gte-modernbert-base", "dtype", json!("f32")),
            ("gte-modernbert-base", "pooling", json!("mean")),
            ("gte-modernbert-base", "execution", json!("lazy")),
            ("gte-reranker-modernbert-base", "max_tokens", json!(4096)),
            ("qwen3-embedding-0.6b", "family", json!("gte-modernbert")),
            ("qwen3-embedding-0.6b", "dims", json!(768)),
        ];
        for (id, field, value) in cases {
            let index = compiled_entry_index(id);
            let mut document = compiled_value();
            document["models"][index]["backends"][0][field] = value;
            if field == "dims" {
                for vector in document["models"][index]["self_check"]["reference"]["vectors"]
                    .as_array_mut()
                    .unwrap()
                {
                    vector.as_array_mut().unwrap().truncate(768);
                }
            }
            let error = load_release_valid(&document.to_string()).unwrap_err();
            let expected_field = format!("backends[metal].{field}");
            assert!(
                matches!(&error, CatalogError::FrozenMismatch { id: found, field, .. }
                    if found == id && *field == expected_field),
                "{id}.{field}: {error}"
            );
        }
    }

    #[test]
    fn release_rejects_changed_defaults() {
        for (preferred, alternate) in [
            ("qwen3-embedding-0.6b", "gte-modernbert-base"),
            ("gte-reranker-modernbert-base", "qwen3-reranker-0.6b"),
        ] {
            let default = release_error(|doc| {
                doc["models"][compiled_entry_index(preferred)]["default_for_task"] = json!(false);
                doc["models"][compiled_entry_index(alternate)]["default_for_task"] = json!(true);
            });
            assert!(
                matches!(&default, CatalogError::FrozenMismatch { field, .. } if field == "default_for_task"),
                "{preferred}: {default}"
            );
        }
    }

    #[test]
    fn manifest_digest_is_the_sha256_of_the_jcs_manifest_and_is_stable() {
        // Expected values were computed independently in Python with
        // json.dumps(sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        // over {files: [{path, sha256, size_bytes}], upstream}, preserving file
        // order. This equals JCS for these ASCII-keyed, integer-only documents.
        let catalog = compiled_catalog().unwrap();
        let expected = [
            (
                "gte-modernbert-base",
                "fcfcb22cb62a099048c6c99daac7bd745c56f8ece1260043df854f161d6a967f",
            ),
            (
                "gte-reranker-modernbert-base",
                "7030a13bfd5dce8c6d1db3c93f5ebedad367823aaa0c44ca6541cca0d569a217",
            ),
            (
                "qwen3-embedding-0.6b",
                "4915a95f26bc97ed48d0176ab090f338b52f51c7b4ad502f717b455f04b0293f",
            ),
            (
                "qwen3-reranker-0.6b",
                "211130879bf19fc01d3aa497a412edb2a453a1eb435d87aaac06ec1c042cade6",
            ),
        ];
        for (id, digest) in expected {
            assert_eq!(catalog.entry(id).unwrap().manifest_digest(), digest, "{id}");
        }
    }

    #[test]
    fn manifest_digest_ignores_document_key_order_and_tracks_file_content() {
        let catalog = schema(&fixture()).unwrap();
        let entry = &catalog.models[0];
        let mut reordered = serde_json::Map::new();
        let original = serde_json::to_value(entry).unwrap();
        for (key, value) in original.as_object().unwrap().iter().rev() {
            reordered.insert(key.clone(), value.clone());
        }
        let reparsed: CatalogEntry = serde_json::from_value(Value::Object(reordered)).unwrap();
        assert_eq!(reparsed.manifest_digest(), entry.manifest_digest());

        let mut changed = entry.clone();
        changed.files[0].sha256 = sha('9');
        assert_ne!(changed.manifest_digest(), entry.manifest_digest());
        let mut fingerprint_only = entry.clone();
        fingerprint_only.backends[0].fingerprint = sha('0');
        assert_eq!(
            fingerprint_only.manifest_digest(),
            entry.manifest_digest(),
            "backends are not part of the manifest"
        );
    }

    #[test]
    fn manifest_digest_tracks_file_identity_and_upstream_but_not_file_usage() {
        let catalog = compiled_catalog().unwrap();
        let entry = &catalog.models[0];
        let digest = entry.manifest_digest();
        for change in 0..3 {
            let mut usage = entry.clone();
            match change {
                0 => usage.files[0].backends.push("vulkan".into()),
                1 => usage.files[0].backends.clear(),
                2 => usage.files[0].role = "different-role".into(),
                _ => unreachable!(),
            }
            assert_eq!(usage.manifest_digest(), digest, "change {change}");
        }

        for change in 0..6 {
            let mut changed = entry.clone();
            match change {
                0 => changed.files[0].path.push_str(".renamed"),
                1 => changed.files[0].size_bytes += 1,
                2 => changed.files[0].sha256 = sha('9'),
                3 => changed.upstream.revision.push('9'),
                4 => changed.upstream.hf_repo.push_str("-other"),
                5 => changed.files.swap(0, 1),
                _ => unreachable!(),
            }
            assert_ne!(changed.manifest_digest(), digest, "change {change}");
        }
    }

    #[test]
    fn jcs_sorts_by_utf16_code_units_and_escapes_minimally() {
        // U+1F600 encodes as the surrogate 0xD83D, which sorts before U+E000
        // in UTF-16 even though its code point is larger.
        let value =
            json!({"\u{e000}": 1, "\u{1f600}": 2, "b": [true, null, -3], "a": "\u{7}\n\"/é"});
        assert_eq!(
            jcs(&value).unwrap(),
            "{\"a\":\"\\u0007\\n\\\"/é\",\"b\":[true,null,-3],\"\u{1f600}\":2,\"\u{e000}\":1}"
        );
    }

    #[test]
    fn jcs_refuses_numbers_it_cannot_serialize_canonically() {
        assert!(jcs(&json!(0.5)).is_err());
        assert!(jcs(&json!(1u64 << 53)).is_err());
        assert_eq!(jcs(&json!((1u64 << 53) - 1)).unwrap(), "9007199254740991");
    }

    #[test]
    fn reserved_ids_cover_catalog_ids_and_every_allowed_backend_suffix() {
        let catalog = compiled_catalog().unwrap();
        let (entry, backend) = catalog.resolve_reserved("gte-modernbert-base").unwrap();
        assert_eq!((entry.id.as_str(), backend), ("gte-modernbert-base", None));
        let (entry, backend) = catalog.resolve_reserved("gte-modernbert-base-ane").unwrap();
        assert_eq!(
            (entry.id.as_str(), backend),
            ("gte-modernbert-base", Some("ane"))
        );
        assert!(catalog.is_reserved_id("qwen3-reranker-0.6b-metal"));
        assert!(!catalog.is_reserved_id("gte-modernbert-base-f16"));
        assert!(!catalog.is_reserved_id("gte-modernbert-base-cpu"));
        assert!(catalog.is_reserved_id("bekko-embedding-a25m-cpu"));
        assert!(!catalog.is_reserved_id("minilm"));
        assert_eq!(
            lane_id("qwen3-embedding-0.6b", "metal"),
            "qwen3-embedding-0.6b-metal"
        );
    }

    #[test]
    fn download_bytes_sums_distinct_files_of_runnable_backends() {
        let catalog = compiled_catalog().unwrap();
        let entry = catalog.entry("gte-modernbert-base").unwrap();
        assert_eq!(
            entry.download_bytes(&["metal"]),
            298_041_568 + 3_583_228 + 1_184
        );
        assert_eq!(entry.download_bytes(&[]), 0);
        for (id, expected) in [
            ("gte-modernbert-base", 298_041_568 + 3_583_228),
            ("gte-reranker-modernbert-base", 598_436_708 + 3_583_499),
            ("qwen3-embedding-0.6b", 1_191_586_416 + 11_423_705),
            ("qwen3-reranker-0.6b", 1_191_588_280 + 11_422_654),
        ] {
            let entry = catalog.entry(id).unwrap();
            assert_eq!(entry.download_bytes(&["cuda"]), expected, "{id}");
            assert_eq!(entry.download_bytes(&["vulkan"]), expected, "{id}");
            assert_eq!(
                entry.download_bytes(&["cuda", "vulkan", "cuda"]),
                expected,
                "{id}"
            );
            for backend in ["cuda", "vulkan"] {
                assert_eq!(
                    entry
                        .backend_files(backend)
                        .keys()
                        .copied()
                        .collect::<Vec<_>>(),
                    ["model", "tokenizer"]
                );
            }
        }
        let unservable = catalog.entry("qwen3-reranker-0.6b").unwrap();
        assert_eq!(unservable.download_bytes(&["metal"]), 0);
    }
}
