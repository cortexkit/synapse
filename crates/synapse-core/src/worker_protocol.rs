use std::collections::BTreeMap;
use std::fmt;

use serde::{Deserialize, Serialize};

use crate::worker_engine_names::{
    ANE_DIRECT_WORKER_ENGINE, CUDA_WORKER_ENGINE, VULKAN_WORKER_ENGINE,
};
use crate::EngineIdentity;

/// Version every worker HELLO carries in `v`; the host accepts only an exact
/// match. Version 5 adds page reading requests and replies.
/// synapse-module and workers deploy together: an older worker is rejected at
/// HELLO before receiving a request whose raw frame it cannot recognize.
pub const WORKER_PROTOCOL_VERSION: u8 = 5;
pub const DEFAULT_MAX_FRAME_BYTES: u32 = 64 * 1024 * 1024;
pub const PAGE_MAX_IMAGE_BYTES: usize = 2 * 1024 * 1024;
pub const PAGE_MAX_IMAGE_PIXELS: u64 = 50_000_000;
pub const LOAD_PROJECTOR_PATH: &str = "projector_path";
pub const LOAD_PROJECTOR_DIGEST: &str = "projector_digest";
pub const PAGE_LAYOUT_FORMAT: &str = "onnx";
pub const ERR_PAGE_IMAGE_UNREADABLE: &str = "image_unreadable";
pub const ERR_PAGE_IMAGE_PIXELS: &str = "image_pixels_exceeded";
pub const ERR_DEADLINE_EXCEEDED: &str = "deadline_exceeded";

/// HELLO engine identities of the owned embed/rerank workers (CUDA, Vulkan and
/// direct ANE). Only these are bound to a model manifest and kernel revision;
/// the llama worker omits both HELLO fields.
pub const OWNED_WORKER_HELLO_ENGINES: [&str; 3] = [
    CUDA_WORKER_ENGINE,
    VULKAN_WORKER_ENGINE,
    ANE_DIRECT_WORKER_ENGINE,
];

pub fn is_owned_worker_hello_engine(engine: &str) -> bool {
    OWNED_WORKER_HELLO_ENGINES.contains(&engine)
}

/// Worker `ERR` codes and HELLO refusal codes the host reports by name.
pub const ERR_UNSUPPORTED_REQUEST: &str = "unsupported_request";
pub const ERR_MANIFEST_MISMATCH: &str = "manifest_mismatch";
pub const ERR_KERNEL_REVISION_MISMATCH: &str = "kernel_revision_mismatch";
pub const ERR_MODEL_UNSUPPORTED: &str = "model_unsupported";
pub const ERR_OPERATION_MISMATCH: &str = "operation_mismatch";
pub const ERR_PACKAGE_DIGEST_MISMATCH: &str = "package_digest_mismatch";
pub const ERR_HEAD_TENSOR_MISSING: &str = "head_tensor_missing";
pub const ERR_SHAPE_NOT_ADMITTED: &str = "shape_not_admitted";
pub const ERR_ANE_LANE_BUSY: &str = "ane_lane_busy";

/// `LOAD.runtime_config` key naming the manifest profile id
/// (`<slug>.<lane identity>`) an owned worker must load.
pub const LOAD_RUNTIME_PROFILE: &str = "profile";
/// `LOAD.runtime_config` key naming the operation (`embed` or `rerank`) the
/// owned worker checks against its embedded manifest before reading weights.
pub const LOAD_RUNTIME_OPERATION: &str = "operation";

/// LOAD uses a manifest rather than a single tensor package for this format.
pub const QWEN3_ASR_FORMAT: &str = "qwen3-asr";
/// Optional LOAD runtime configuration supplied by the speech catalog host.
pub const ASR_RESIDENT_BOUND_BYTES: &str = "asr_resident_bound_bytes";
pub const ASR_MEL_BINS: usize = 128;
pub const ASR_ENCODER_WIDTH: usize = 2048;

/// The three artifacts covered by the Qwen3-ASR LOAD manifest. LOAD's own
/// `artifact_digest` identifies the bytes of this JSON, not any one entry.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsrLoadManifest {
    pub q8_0: AsrLoadArtifact,
    pub tensor_index: AsrLoadArtifact,
    pub f16: AsrLoadArtifact,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsrLoadArtifact {
    pub path: String,
    /// `sha256:` followed by 64 lowercase hexadecimal digits.
    pub digest: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AsrAudioSpan {
    pub start: usize,
    pub len: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerHello {
    pub v: u8,
    pub nonce: String,
    pub engine: EngineIdentity,
    pub pid: u32,
    pub max_frame: u32,
    /// Lowercase hex SHA-256 of the canonical model-manifest bytes the worker
    /// was built with. Sent by owned workers; omitted by the others.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_digest: Option<String>,
    /// Kernel or shader revision the worker executes. Sent by owned workers;
    /// omitted by the others.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kernel_revision: Option<String>,
    /// Optional packed-execution capability, outside the hashed EngineIdentity.
    /// Legacy v2 peers omit it and must receive standalone requests only.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub packed: Option<PackedCapability>,
}

pub const PACKED_WIDTH: usize = 256;
pub const PACKED_PROGRAM_REVISION: u32 = 1;

/// Version-one fixtures compare packed embedding output with standalone output.
/// Rows end at and cross the 128-column attention tile boundary; repeated and
/// reordered rows test scattering, and a 257-token row tests standalone fallback.
pub fn packed_qualification_fixtures_v1() -> Vec<Vec<Vec<u32>>> {
    let row = |len: usize, seed: u32| {
        (0..len)
            .map(|i| 16 + (seed + i as u32 * 7) % 1000)
            .collect::<Vec<_>>()
    };
    vec![
        vec![row(127, 1), row(129, 2), row(1, 3), row(255, 4)],
        vec![
            row(128, 5),
            row(128, 6),
            row(129, 7),
            row(126, 8),
            row(1, 9),
        ],
        vec![
            row(127, 1),
            row(257, 10),
            row(127, 1),
            row(129, 2),
            row(1, 3),
            row(256, 11),
        ],
    ]
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedCapability {
    pub width: usize,
    pub program_revision: u32,
}

impl PackedCapability {
    pub fn tight256() -> Self {
        Self {
            width: PACKED_WIDTH,
            program_revision: PACKED_PROGRAM_REVISION,
        }
    }
}

/// Indices are in the request's original row order; each inner list is one pass.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackedPlan {
    pub passes: Vec<Vec<usize>>,
    pub singles: Vec<usize>,
}

/// Portable first-fit-decreasing planning, with original index breaking ties.
/// A short row alone gains nothing from packing and stays at its natural rung.
pub fn plan_packed(lengths: &[usize]) -> Result<PackedPlan, RawFrameError> {
    if lengths.contains(&0) {
        return Err(RawFrameError::new("empty_row"));
    }
    let mut order: Vec<_> = (0..lengths.len()).collect();
    order.sort_by_key(|&i| (std::cmp::Reverse(lengths[i]), i));
    let mut plan = PackedPlan::default();
    let mut used = Vec::<usize>::new();
    for index in order {
        if lengths[index] > PACKED_WIDTH {
            plan.singles.push(index);
        } else if let Some(pass) = used
            .iter()
            .position(|&n| n + lengths[index] <= PACKED_WIDTH)
        {
            used[pass] += lengths[index];
            plan.passes[pass].push(index);
        } else {
            used.push(lengths[index]);
            plan.passes.push(vec![index]);
        }
    }
    plan.passes.retain(|pass| {
        if pass.len() == 1 && lengths[pass[0]] <= 128 {
            plan.singles.push(pass[0]);
            false
        } else {
            true
        }
    });
    plan.singles.sort_unstable();
    Ok(plan)
}

/// Validate all pass boundaries before any executable is dispatched. Execution
/// requests contain packed rows only, so every row must occur exactly once.
pub fn validate_packed_passes(
    lengths: &[usize],
    passes: &[Vec<usize>],
) -> Result<(), RawFrameError> {
    if lengths.is_empty() || lengths.contains(&0) || passes.is_empty() {
        return Err(RawFrameError::new("empty_packed_plan"));
    }
    let mut seen = vec![false; lengths.len()];
    for pass in passes {
        if pass.is_empty() {
            return Err(RawFrameError::new("empty_pass"));
        }
        let mut used = 0usize;
        for &index in pass {
            let length = lengths
                .get(index)
                .ok_or_else(|| RawFrameError::new("invalid_row_index"))?;
            if seen[index] {
                return Err(RawFrameError::new("duplicate_row"));
            }
            seen[index] = true;
            used = used
                .checked_add(*length)
                .ok_or_else(|| RawFrameError::new("packed_length_overflow"))?;
        }
        if used > PACKED_WIDTH {
            return Err(RawFrameError::new("packed_rows_too_wide"));
        }
    }
    if seen.contains(&false) {
        return Err(RawFrameError::new("missing_row"));
    }
    Ok(())
}

/// Real queries attend causally inside their segment. Padding queries attend
/// themselves to keep softmax finite. Rotary positions restart in each segment.
pub fn packed_mask_positions(
    lengths: &[usize],
    width: usize,
) -> Result<(Vec<f32>, Vec<usize>), RawFrameError> {
    let total = lengths
        .iter()
        .try_fold(0usize, |n, &v| n.checked_add(v))
        .ok_or_else(|| RawFrameError::new("packed_length_overflow"))?;
    if lengths.is_empty() || lengths.contains(&0) || total > width || width > 512 {
        return Err(RawFrameError::new("invalid_segment_lengths"));
    }
    let mut mask = vec![-10_000.0; width * width];
    let mut positions = vec![0; width];
    let mut start = 0;
    for &length in lengths {
        for q in start..start + length {
            positions[q] = q - start;
            for k in start..=q {
                mask[q * width + k] = 0.0;
            }
        }
        start += length;
    }
    for q in total..width {
        mask[q * width + q] = 0.0;
    }
    Ok((mask, positions))
}

/// The manifest digest and kernel revision a host requires from an owned
/// worker's HELLO. Hosts pass one only for lanes bound to the model manifest;
/// without one, the HELLO fields are not checked.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpectedHelloBinding {
    pub manifest_digest: String,
    pub kernel_revision: String,
}

/// An owned worker's HELLO named a different (or no) manifest digest or kernel
/// revision than the host requires. `code` is [`ERR_MANIFEST_MISMATCH`] or
/// [`ERR_KERNEL_REVISION_MISMATCH`].
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{code}: worker {engine} HELLO {field} is {advertised:?}, expected {expected}")]
pub struct HelloBindingMismatch {
    pub code: &'static str,
    pub engine: String,
    pub field: &'static str,
    pub expected: String,
    pub advertised: Option<String>,
}

/// Checks an owned worker's HELLO against the binding the host requires.
///
/// With no expected binding nothing is checked, so lanes that are not bound to
/// the manifest keep accepting workers that omit both fields. With one, an
/// owned worker (see [`OWNED_WORKER_HELLO_ENGINES`]) must send exactly the
/// expected manifest digest, then exactly the expected kernel revision; a
/// missing field is refused like a different one. Other workers are never
/// bound and pass with both fields absent.
pub fn check_hello_binding(
    hello: &WorkerHello,
    expected: Option<&ExpectedHelloBinding>,
) -> Result<(), HelloBindingMismatch> {
    let Some(expected) = expected else {
        return Ok(());
    };
    if !is_owned_worker_hello_engine(&hello.engine.engine) {
        return Ok(());
    }
    let checks = [
        (
            ERR_MANIFEST_MISMATCH,
            "manifest_digest",
            &expected.manifest_digest,
            &hello.manifest_digest,
        ),
        (
            ERR_KERNEL_REVISION_MISMATCH,
            "kernel_revision",
            &expected.kernel_revision,
            &hello.kernel_revision,
        ),
    ];
    for (code, field, expected, advertised) in checks {
        if advertised.as_deref() != Some(expected.as_str()) {
            return Err(HelloBindingMismatch {
                code,
                engine: hello.engine.engine.clone(),
                field,
                expected: expected.clone(),
                advertised: advertised.clone(),
            });
        }
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerHelloAck {
    pub v: u8,
    pub accept: bool,
    pub max_frame: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerPooling {
    Mean,
    Cls,
    Last,
}

impl WorkerPooling {
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "mean" => Some(Self::Mean),
            "cls" => Some(Self::Cls),
            "last" => Some(Self::Last),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mean => "mean",
            Self::Cls => "cls",
            Self::Last => "last",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerTokenItem {
    pub id: String,
    pub n_tokens: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerCandidate {
    pub n_tokens: usize,
}

/// One fully composed rerank input (query, candidate and every special or
/// template token) in a `RERANK_SEQUENCES` request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WorkerSequence {
    pub n_tokens: usize,
}

/// Where a direct-ANE worker placed a model at one shape: which compiled
/// executables run which transformer layers, and which CPU stages it uses.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnePlacementInventory {
    pub executables: Vec<AneExecutable>,
    pub cpu_stages: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct AneExecutable {
    pub id: String,
    pub layers: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PageFinish {
    Complete,
    Limit,
    Repeated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PageBlockKind {
    Text,
    Title,
    Table,
    Formula,
    Picture,
    Header,
    Footer,
    Footnote,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PageBlock {
    pub kind: PageBlockKind,
    #[serde(rename = "box")]
    pub bounds: [u32; 4],
    pub score: f64,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WorkerRequest {
    Load {
        req_id: String,
        artifact_path: String,
        artifact_digest: String,
        format: String,
        #[serde(default)]
        runtime_config: BTreeMap<String, String>,
    },
    EmbedBatch {
        req_id: String,
        model_ref: String,
        pooling: WorkerPooling,
        normalize: bool,
        items: Vec<WorkerTokenItem>,
    },
    /// One raw i32 frame in original row order, with explicit pass boundaries.
    EmbedPacked {
        req_id: String,
        model_ref: String,
        program_revision: u32,
        items: Vec<WorkerTokenItem>,
        passes: Vec<Vec<usize>>,
    },
    AneAdmitPacked {
        req_id: String,
        model_ref: String,
        program_revision: u32,
    },
    AneEvictPacked {
        req_id: String,
        model_ref: String,
        program_revision: u32,
    },
    Rerank {
        req_id: String,
        model_ref: String,
        query_n_tokens: usize,
        candidates: Vec<WorkerCandidate>,
    },
    /// Owned-worker rerank: followed by one raw i32 frame holding the composed
    /// sequences concatenated in candidate order. The worker adds no token and
    /// answers `SCORES` plus one raw f32 frame in the same order.
    RerankSequences {
        req_id: String,
        model_ref: String,
        sequences: Vec<WorkerSequence>,
    },
    /// Direct ANE: compile and make `shape` resident for `model_ref`; answered
    /// by `ADMITTED`. No raw frame follows.
    AneAdmitShape {
        req_id: String,
        model_ref: String,
        shape: usize,
    },
    /// Direct ANE: release the executables of a resident shape; answered by
    /// `EVICTED`. No raw frame follows.
    AneEvictShape {
        req_id: String,
        model_ref: String,
        shape: usize,
    },
    Generate {
        req_id: String,
        model_ref: String,
        max_tokens: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        grammar: Option<String>,
    },
    /// One raw frame containing the encoded picture, not decoded pixels.
    ReadPage {
        req_id: String,
        model_ref: String,
        prompt: String,
        max_tokens: u32,
        repeat_guard: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop_after_ms: Option<u64>,
    },
    /// One raw frame containing the encoded picture, not decoded pixels.
    PageLayout {
        req_id: String,
        model_ref: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        stop_after_ms: Option<u64>,
    },
    /// One raw little-endian f32 frame, row-major with 128 mel bins per frame.
    Transcribe {
        req_id: String,
        model_ref: String,
        mel_frames: usize,
        valid_mel_frames: usize,
        observe: bool,
    },
    /// One raw little-endian f32 frame, row-major with 128 mel bins per frame.
    AsrTranscribe {
        req_id: String,
        model_ref: String,
        mel_frames: usize,
        valid_mel_frames: usize,
        observe: bool,
        prompt_ids: Vec<u32>,
        span: AsrAudioSpan,
        max_new_tokens: usize,
        /// When present, force these ids after prefill; an empty list observes
        /// only the prefill prediction instead of running free decoding.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        forced_ids: Option<Vec<u32>>,
    },
    Unload {
        req_id: String,
        model_ref: String,
    },
    Ping {
        req_id: String,
    },
    Shutdown {},
}

impl WorkerRequest {
    /// Wire `type` tag of this request.
    pub fn wire_type(&self) -> &'static str {
        match self {
            Self::Load { .. } => "LOAD",
            Self::EmbedBatch { .. } => "EMBED_BATCH",
            Self::EmbedPacked { .. } => "EMBED_PACKED",
            Self::AneAdmitPacked { .. } => "ANE_ADMIT_PACKED",
            Self::AneEvictPacked { .. } => "ANE_EVICT_PACKED",
            Self::Rerank { .. } => "RERANK",
            Self::RerankSequences { .. } => "RERANK_SEQUENCES",
            Self::AneAdmitShape { .. } => "ANE_ADMIT_SHAPE",
            Self::AneEvictShape { .. } => "ANE_EVICT_SHAPE",
            Self::Generate { .. } => "GENERATE",
            Self::ReadPage { .. } => "READ_PAGE",
            Self::PageLayout { .. } => "PAGE_LAYOUT",
            Self::Transcribe { .. } => "TRANSCRIBE",
            Self::AsrTranscribe { .. } => "ASR_TRANSCRIBE",
            Self::Unload { .. } => "UNLOAD",
            Self::Ping { .. } => "PING",
            Self::Shutdown {} => "SHUTDOWN",
        }
    }

    pub fn req_id(&self) -> Option<&str> {
        match self {
            Self::Load { req_id, .. }
            | Self::EmbedBatch { req_id, .. }
            | Self::EmbedPacked { req_id, .. }
            | Self::AneAdmitPacked { req_id, .. }
            | Self::AneEvictPacked { req_id, .. }
            | Self::Rerank { req_id, .. }
            | Self::RerankSequences { req_id, .. }
            | Self::AneAdmitShape { req_id, .. }
            | Self::AneEvictShape { req_id, .. }
            | Self::Generate { req_id, .. }
            | Self::ReadPage { req_id, .. }
            | Self::PageLayout { req_id, .. }
            | Self::Transcribe { req_id, .. }
            | Self::AsrTranscribe { req_id, .. }
            | Self::Unload { req_id, .. }
            | Self::Ping { req_id } => Some(req_id),
            Self::Shutdown {} => None,
        }
    }

    /// Whether one raw frame follows this request's JSON frame. A worker that
    /// refuses the request must still read that frame; otherwise it would parse
    /// the raw bytes as the next request and lose the connection.
    pub fn carries_raw_frame(&self) -> bool {
        matches!(
            self,
            Self::EmbedBatch { .. }
                | Self::EmbedPacked { .. }
                | Self::Rerank { .. }
                | Self::RerankSequences { .. }
                | Self::Generate { .. }
                | Self::ReadPage { .. }
                | Self::PageLayout { .. }
                | Self::Transcribe { .. }
                | Self::AsrTranscribe { .. }
        )
    }

    /// Validate a transcription payload after the transport enforces `max_frame`.
    pub fn validate_raw_frame(&self, bytes: &[u8]) -> Result<(), RawFrameError> {
        match self {
            Self::Transcribe { mel_frames, .. } => {
                validate_record_frame(bytes, *mel_frames, 128 * 4)
            }
            Self::AsrTranscribe {
                mel_frames,
                observe,
                forced_ids,
                ..
            } => {
                if !observe && forced_ids.is_some() {
                    return Err(RawFrameError::new("forced_ids requires observe: true"));
                }
                validate_record_frame(bytes, *mel_frames, ASR_MEL_BINS * 4)
            }
            _ => Ok(()),
        }
    }

    /// Check that the terminal ASR header agrees with the request before reading
    /// its payload. Observation describes the record layout, not just telemetry.
    pub fn validate_asr_tokens(&self, count: usize, observed: bool) -> Result<(), RawFrameError> {
        let Self::AsrTranscribe {
            observe,
            forced_ids,
            max_new_tokens,
            ..
        } = self
        else {
            return Err(RawFrameError::new("ASR_TOKENS requires ASR_TRANSCRIBE"));
        };
        if observed != *observe {
            return Err(RawFrameError::new(
                "ASR_TOKENS observe differs from request",
            ));
        }
        if let Some(ids) = forced_ids {
            if count.checked_sub(1) != Some(ids.len()) {
                return Err(RawFrameError::new(
                    "forced ASR_TOKENS requires one entry after prefill and each forced id",
                ));
            }
        } else if count > *max_new_tokens {
            return Err(RawFrameError::new("ASR_TOKENS exceeds max_new_tokens"));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TranscribeRevision {
    pub kernel_revision: String,
    pub decode_rule: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerProgressPhase {
    Setup,
    Inference,
    Control,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, thiserror::Error)]
#[error("speech device memory admission needs {needed_bytes} bytes, but only {free_bytes} bytes are free")]
pub struct SpeechMemoryRefusal {
    pub needed_bytes: u64,
    pub free_bytes: u64,
}

impl SpeechMemoryRefusal {
    pub fn check(needed_bytes: u64, free_bytes: u64) -> Result<(), Self> {
        if needed_bytes > free_bytes {
            Err(Self {
                needed_bytes,
                free_bytes,
            })
        } else {
            Ok(())
        }
    }

    pub fn response(self, req_id: String) -> WorkerResponse {
        WorkerResponse::Err {
            req_id: Some(req_id),
            code: crate::VULKAN_LOAD_DEVICE_MEMORY_EXHAUSTED.into(),
            msg: self.to_string(),
            memory_admission: Some(self),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
pub enum WorkerResponse {
    Progress {
        req_id: String,
        completed: u64,
        phase: WorkerProgressPhase,
    },
    Loaded {
        req_id: String,
        model_ref: String,
        dims: usize,
        cold_load_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        buckets: Option<Vec<usize>>,
        /// Direct ANE only: the ladder rungs whose compiled programs aned
        /// already holds (checked on each rung's first and last layer), so the
        /// module predicts a fast load instead of a compile for them. Workers
        /// that do not check omit it, and every rung is then treated as
        /// unknown.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ane_cached_shapes: Option<Vec<usize>>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        transcribe_revision: Option<TranscribeRevision>,
        /// Only set for a successful Qwen3-ASR LOAD.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        asr_revision: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        asr_residency: Option<AsrResidency>,
    },
    Vectors {
        req_id: String,
        dims: usize,
        n: usize,
    },
    Scores {
        req_id: String,
    },
    EncoderOutput {
        req_id: String,
        frames: usize,
    },
    DecodeTrace {
        req_id: String,
        steps: usize,
    },
    Transcript {
        req_id: String,
        valid_encoder_frames: usize,
        count: usize,
        /// Request-scoped engine-owned device allocation high-water mark, in bytes.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        peak_device_memory_bytes: Option<u64>,
        /// Largest storage-buffer allocation/range used by the request, in bytes.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        peak_storage_buffer_bytes: Option<u64>,
    },
    /// One little-endian f32 row of width 2,048 per audio token, after proj2.
    AsrEncoderOutput {
        req_id: String,
        audio_tokens: usize,
    },
    /// Each raw little-endian record starts with a u32 token id. Observation
    /// appends a u32 top-1 id and an f32 top-two logit margin to each record.
    AsrTokens {
        req_id: String,
        count: usize,
        observe: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        peak_device_memory_bytes: Option<u64>,
    },
    Text {
        req_id: String,
        text: String,
        n_prompt: usize,
        n_gen: usize,
        finish_reason: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        generated_token_ids: Vec<u32>,
    },
    PageText {
        req_id: String,
        text: String,
        finish: PageFinish,
        width: u32,
        height: u32,
        n_gen: u32,
    },
    PageBlocks {
        req_id: String,
        blocks: Vec<PageBlock>,
        width: u32,
        height: u32,
    },
    Unloaded {
        req_id: String,
    },
    /// Acknowledges `ANE_ADMIT_SHAPE` once the shape is compiled and resident.
    Admitted {
        req_id: String,
        inventory: AnePlacementInventory,
        /// How many of the shape's layers were loaded from aned's compiled
        /// copy and how many were compiled. The module learns load and
        /// compile times separately from them; a worker that omits them has
        /// every admission learned as a compile.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_hit_layers: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        compiled_layers: Option<u32>,
    },
    /// Acknowledges `ANE_EVICT_SHAPE` once the shape's executables are released.
    Evicted {
        req_id: String,
    },
    Pong {
        req_id: String,
        rss_mb: u64,
        models_loaded: usize,
        /// Retained for wire compatibility; no current worker sets this field.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        placement_share: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        buckets: Option<Vec<usize>>,
        /// Direct ANE only: resident padded lengths per loaded model, keyed by
        /// the `model_ref` the worker returned from LOAD.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ane_resident_shapes: Option<BTreeMap<String, Vec<usize>>>,
    },
    Err {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        req_id: Option<String>,
        code: String,
        msg: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        memory_admission: Option<SpeechMemoryRefusal>,
    },
}

impl WorkerResponse {
    pub fn error(req_id: Option<String>, code: impl Into<String>, msg: impl Into<String>) -> Self {
        Self::Err {
            req_id,
            code: code.into(),
            msg: msg.into(),
            memory_admission: None,
        }
    }

    /// Build a `LOADED` response through one entry point so workers do not need
    /// to name optional fields added by later protocol extensions.
    pub fn loaded(
        req_id: String,
        model_ref: String,
        dims: usize,
        cold_load_ms: u64,
        buckets: Option<Vec<usize>>,
        ane_cached_shapes: Option<Vec<usize>>,
    ) -> Self {
        Self::Loaded {
            req_id,
            model_ref,
            dims,
            cold_load_ms,
            buckets,
            ane_cached_shapes,
            transcribe_revision: None,
            asr_revision: None,
            asr_residency: None,
        }
    }

    pub fn req_id(&self) -> Option<&str> {
        match self {
            Self::Progress { req_id, .. }
            | Self::Loaded { req_id, .. }
            | Self::Vectors { req_id, .. }
            | Self::Scores { req_id }
            | Self::EncoderOutput { req_id, .. }
            | Self::DecodeTrace { req_id, .. }
            | Self::Transcript { req_id, .. }
            | Self::AsrEncoderOutput { req_id, .. }
            | Self::AsrTokens { req_id, .. }
            | Self::Text { req_id, .. }
            | Self::PageText { req_id, .. }
            | Self::PageBlocks { req_id, .. }
            | Self::Unloaded { req_id }
            | Self::Admitted { req_id, .. }
            | Self::Evicted { req_id }
            | Self::Pong { req_id, .. } => Some(req_id),
            Self::Err { req_id, .. } => req_id.as_deref(),
        }
    }
    /// Whether one raw frame follows this response's JSON frame.
    pub fn carries_raw_frame(&self) -> bool {
        matches!(
            self,
            Self::Vectors { .. }
                | Self::Scores { .. }
                | Self::EncoderOutput { .. }
                | Self::DecodeTrace { .. }
                | Self::Transcript { .. }
                | Self::AsrEncoderOutput { .. }
                | Self::AsrTokens { .. }
        )
    }

    /// Reject mismatched transcription counts as a protocol fault, not a partial result.
    pub fn validate_raw_frame(&self, bytes: &[u8]) -> Result<(), RawFrameError> {
        match self {
            Self::EncoderOutput { frames, .. } => validate_record_frame(bytes, *frames, 1024 * 4),
            Self::DecodeTrace { steps, .. } => {
                validate_record_frame(bytes, *steps, DECODE_TRACE_RECORD_BYTES)
            }
            Self::Transcript { count, .. } => {
                validate_record_frame(bytes, *count, TRANSCRIPT_RECORD_BYTES)
            }
            Self::AsrEncoderOutput { audio_tokens, .. } => {
                validate_record_frame(bytes, *audio_tokens, ASR_ENCODER_WIDTH * 4)
            }
            Self::AsrTokens { count, observe, .. } => {
                validate_record_frame(bytes, *count, asr_token_record_bytes(*observe))
            }
            _ => Ok(()),
        }
    }

    /// The `ERR unsupported_request` answer to a request this worker does not
    /// serve. Callers must already have drained the request's raw frame (see
    /// [`WorkerRequest::carries_raw_frame`]).
    pub fn unsupported_request(request: &WorkerRequest) -> Self {
        Self::error(
            request.req_id().map(str::to_owned),
            ERR_UNSUPPORTED_REQUEST,
            format!("{} is not supported by this worker", request.wire_type()),
        )
    }
}

/// Memory observed by the ASR worker immediately after a successful LOAD.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize, serde::Serialize)]
pub struct AsrResidency {
    pub device_bytes: u64,
    pub host_rss_bytes: u64,
}

#[cfg(target_os = "linux")]
pub fn asr_host_rss_bytes() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/statm").ok()?;
    let pages: u64 = stat.split_whitespace().nth(1)?.parse().ok()?;
    pages.checked_mul(rustix::param::page_size() as u64)
}

#[cfg(target_os = "windows")]
pub fn asr_host_rss_bytes() -> Option<u64> {
    synapse_native_probe::windows::current_rss_bytes()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
pub fn asr_host_rss_bytes() -> Option<u64> {
    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RawFrameError {
    message: String,
}

impl RawFrameError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for RawFrameError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.message.fmt(formatter)
    }
}

impl std::error::Error for RawFrameError {}

fn validate_record_frame(
    bytes: &[u8],
    count: usize,
    record_size: usize,
) -> Result<(), RawFrameError> {
    let expected = count
        .checked_mul(record_size)
        .ok_or_else(|| RawFrameError::new("raw frame declared length overflows"))?;
    if bytes.len() != expected {
        return Err(RawFrameError::new(format!(
            "raw frame length {} does not match {count} × {record_size} = {expected}",
            bytes.len()
        )));
    }
    Ok(())
}

pub const DECODE_TRACE_RECORD_BYTES: usize = 40;
pub const TRANSCRIPT_RECORD_BYTES: usize = 12;

const fn asr_token_record_bytes(observe: bool) -> usize {
    if observe {
        12
    } else {
        4
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AsrTokenObservation {
    pub top1_id: u32,
    pub margin: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AsrTokenFrame {
    pub ids: Vec<u32>,
    pub observations: Option<Vec<AsrTokenObservation>>,
}

pub fn encode_asr_tokens_frame(
    ids: &[u32],
    observations: Option<&[AsrTokenObservation]>,
) -> Result<Vec<u8>, RawFrameError> {
    if observations.is_some_and(|steps| steps.len() != ids.len()) {
        return Err(RawFrameError::new(
            "ASR observation and token counts differ",
        ));
    }
    let mut bytes = Vec::new();
    for (index, id) in ids.iter().enumerate() {
        bytes.extend_from_slice(&id.to_le_bytes());
        if let Some(steps) = observations {
            let step = steps[index];
            bytes.extend_from_slice(&step.top1_id.to_le_bytes());
            bytes.extend_from_slice(&step.margin.to_le_bytes());
        }
    }
    Ok(bytes)
}

pub fn decode_asr_tokens_frame(
    bytes: &[u8],
    count: usize,
    observe: bool,
) -> Result<AsrTokenFrame, RawFrameError> {
    let width = asr_token_record_bytes(observe);
    validate_record_frame(bytes, count, width)?;
    let mut ids = Vec::with_capacity(count);
    let mut observations = observe.then(|| Vec::with_capacity(count));
    for record in bytes.chunks_exact(width) {
        ids.push(u32::from_le_bytes(record[..4].try_into().unwrap()));
        if let Some(steps) = observations.as_mut() {
            steps.push(AsrTokenObservation {
                top1_id: u32::from_le_bytes(record[4..8].try_into().unwrap()),
                margin: f32::from_le_bytes(record[8..12].try_into().unwrap()),
            });
        }
    }
    Ok(AsrTokenFrame { ids, observations })
}

/// One decoder step combining encoder and predictor outputs to select a token
/// and duration. Duration ids index [0, 1, 2, 3, 4]; flags use only
/// bit 0 (emitted) and bit 1 (symbol cap hit).
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeTraceRecord {
    pub frame_index: i32,
    pub token_top1: i32,
    pub token_top2: i32,
    pub duration_top1: i32,
    pub duration_top2: i32,
    pub token_logit1: f32,
    pub token_logit2: f32,
    pub duration_logit1: f32,
    pub duration_logit2: f32,
    pub flags: u32,
}

pub fn encode_decode_trace_frame(records: &[DecodeTraceRecord]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(records.len() * DECODE_TRACE_RECORD_BYTES);
    for record in records {
        bytes.extend(encode_i32_frame(&[
            record.frame_index,
            record.token_top1,
            record.token_top2,
            record.duration_top1,
            record.duration_top2,
        ]));
        bytes.extend(encode_f32_frame(&[
            record.token_logit1,
            record.token_logit2,
            record.duration_logit1,
            record.duration_logit2,
        ]));
        bytes.extend_from_slice(&record.flags.to_le_bytes());
    }
    bytes
}

pub fn decode_decode_trace_frame(
    bytes: &[u8],
    steps: usize,
) -> Result<Vec<DecodeTraceRecord>, RawFrameError> {
    validate_record_frame(bytes, steps, DECODE_TRACE_RECORD_BYTES)?;
    bytes
        .as_chunks::<DECODE_TRACE_RECORD_BYTES>()
        .0
        .iter()
        .map(|record| {
            let ints = decode_i32_frame(&record[..20])?;
            let floats = decode_f32_frame(&record[20..36])?;
            let flags = u32::from_le_bytes(record[36..40].try_into().unwrap());
            if flags & !3 != 0 {
                return Err(RawFrameError::new("decode trace has reserved flags set"));
            }
            Ok(DecodeTraceRecord {
                frame_index: ints[0],
                token_top1: ints[1],
                token_top2: ints[2],
                duration_top1: ints[3],
                duration_top2: ints[4],
                token_logit1: floats[0],
                token_logit2: floats[1],
                duration_logit1: floats[2],
                duration_logit2: floats[3],
                flags,
            })
        })
        .collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TranscriptRecord {
    pub token_id: i32,
    pub frame_index: i32,
    pub duration: i32,
}

pub fn encode_transcript_frame(records: &[TranscriptRecord]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(records.len() * TRANSCRIPT_RECORD_BYTES);
    for record in records {
        bytes.extend(encode_i32_frame(&[
            record.token_id,
            record.frame_index,
            record.duration,
        ]));
    }
    bytes
}

pub fn decode_transcript_frame(
    bytes: &[u8],
    count: usize,
) -> Result<Vec<TranscriptRecord>, RawFrameError> {
    validate_record_frame(bytes, count, TRANSCRIPT_RECORD_BYTES)?;
    bytes
        .as_chunks::<TRANSCRIPT_RECORD_BYTES>()
        .0
        .iter()
        .map(|record| {
            let ints = decode_i32_frame(record)?;
            Ok(TranscriptRecord {
                token_id: ints[0],
                frame_index: ints[1],
                duration: ints[2],
            })
        })
        .collect()
}

pub fn encode_i32_frame(values: &[i32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

pub fn decode_i32_frame(bytes: &[u8]) -> Result<Vec<i32>, RawFrameError> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(RawFrameError::new("i32 frame length is not divisible by 4"));
    }
    Ok(chunks
        .iter()
        .map(|chunk| i32::from_le_bytes(*chunk))
        .collect())
}

pub fn encode_f32_frame(values: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(std::mem::size_of_val(values));
    for value in values {
        bytes.extend_from_slice(&value.to_le_bytes());
    }
    bytes
}

pub fn decode_f32_frame(bytes: &[u8]) -> Result<Vec<f32>, RawFrameError> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return Err(RawFrameError::new("f32 frame length is not divisible by 4"));
    }
    Ok(chunks
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn golden<T: Serialize + serde::de::DeserializeOwned + PartialEq + fmt::Debug>(
        value: &T,
        bytes: &[u8],
    ) {
        assert_eq!(serde_json::to_vec(value).unwrap(), bytes);
        assert_eq!(&serde_json::from_slice::<T>(bytes).unwrap(), value);
    }

    #[test]
    fn asr_load_manifest_and_ack_have_v5_golden_bytes() {
        use sha2::{Digest, Sha256};

        assert_eq!(WORKER_PROTOCOL_VERSION, 5);
        let artifact = |path: &str, digit: &str| AsrLoadArtifact {
            path: path.into(),
            digest: format!("sha256:{}", digit.repeat(64)),
        };
        let manifest_bytes = br#"{"q8_0":{"path":"weights.q8_0","digest":"sha256:1111111111111111111111111111111111111111111111111111111111111111"},"tensor_index":{"path":"lineage.json","digest":"sha256:2222222222222222222222222222222222222222222222222222222222222222"},"f16":{"path":"remaining.f16.safetensors","digest":"sha256:3333333333333333333333333333333333333333333333333333333333333333"}}"#;
        golden(
            &AsrLoadManifest {
                q8_0: artifact("weights.q8_0", "1"),
                tensor_index: artifact("lineage.json", "2"),
                f16: artifact("remaining.f16.safetensors", "3"),
            },
            manifest_bytes,
        );
        golden(
            &WorkerRequest::Load {
                req_id: "load-0".into(),
                artifact_path: "/models/asr/load.json".into(),
                artifact_digest: format!("sha256:{:x}", Sha256::digest(manifest_bytes)),
                format: QWEN3_ASR_FORMAT.into(),
                runtime_config: BTreeMap::from([
                    ("asr_revision".into(), "test-asr-v1".into()),
                    ("max_duration_ms".into(), "600000".into()),
                ]),
            },
            br#"{"type":"LOAD","req_id":"load-0","artifact_path":"/models/asr/load.json","artifact_digest":"sha256:164346708869611ca293b5fbea012fe476073f4505885ec2a8d243e72aeba582","format":"qwen3-asr","runtime_config":{"asr_revision":"test-asr-v1","max_duration_ms":"600000"}}"#,
        );
        golden(
            &WorkerResponse::Loaded {
                req_id: "load-0".into(),
                model_ref: "asr:0".into(),
                dims: 2048,
                cold_load_ms: 7,
                buckets: None,
                ane_cached_shapes: None,
                transcribe_revision: None,
                asr_revision: Some("test-asr-v1".into()),
                asr_residency: None,
            },
            br#"{"type":"LOADED","req_id":"load-0","model_ref":"asr:0","dims":2048,"cold_load_ms":7,"asr_revision":"test-asr-v1"}"#,
        );
    }

    fn asr_request(observe: bool, forced_ids: Option<Vec<u32>>) -> WorkerRequest {
        WorkerRequest::AsrTranscribe {
            req_id: "asr-1".into(),
            model_ref: "asr:0".into(),
            mel_frames: 2,
            valid_mel_frames: 1,
            observe,
            prompt_ids: vec![151644, 151676, 151645],
            span: AsrAudioSpan { start: 1, len: 1 },
            max_new_tokens: 8,
            forced_ids,
        }
    }

    #[test]
    fn asr_transcribe_and_encoder_output_pin_headers_and_record_widths() {
        let request = asr_request(true, Some(vec![]));
        golden(&request, br#"{"type":"ASR_TRANSCRIBE","req_id":"asr-1","model_ref":"asr:0","mel_frames":2,"valid_mel_frames":1,"observe":true,"prompt_ids":[151644,151676,151645],"span":{"start":1,"len":1},"max_new_tokens":8,"forced_ids":[]}"#);
        golden(&asr_request(false, None), br#"{"type":"ASR_TRANSCRIBE","req_id":"asr-1","model_ref":"asr:0","mel_frames":2,"valid_mel_frames":1,"observe":false,"prompt_ids":[151644,151676,151645],"span":{"start":1,"len":1},"max_new_tokens":8}"#);
        assert_eq!(request.req_id(), Some("asr-1"));
        assert_eq!(request.wire_type(), "ASR_TRANSCRIBE");
        assert!(request.carries_raw_frame());
        assert!(request.validate_raw_frame(&[0; 1024]).is_ok());
        assert!(request.validate_raw_frame(&[0; 1020]).is_err());
        assert!(asr_request(false, Some(vec![]))
            .validate_raw_frame(&[0; 1024])
            .is_err());

        let encoder = WorkerResponse::AsrEncoderOutput {
            req_id: "asr-1".into(),
            audio_tokens: 1,
        };
        golden(
            &encoder,
            br#"{"type":"ASR_ENCODER_OUTPUT","req_id":"asr-1","audio_tokens":1}"#,
        );
        assert_eq!(encoder.req_id(), Some("asr-1"));
        assert!(encoder.carries_raw_frame());
        let mut frame = [0; 8192];
        frame[8188..].copy_from_slice(&[0, 0, 128, 63]);
        assert!(encoder.validate_raw_frame(&frame).is_ok());
        assert_eq!(decode_f32_frame(&frame).unwrap()[2047], 1.0);
        assert!(encoder.validate_raw_frame(&frame[..4096]).is_err());
        assert!(WorkerResponse::AsrEncoderOutput {
            req_id: "asr-1".into(),
            audio_tokens: usize::MAX
        }
        .validate_raw_frame(&[])
        .is_err());
    }

    #[test]
    fn asr_tokens_pin_plain_and_observed_record_bytes() {
        for (observe, header, raw, observations) in [
            (
                false,
                &br#"{"type":"ASR_TOKENS","req_id":"asr-1","count":1,"observe":false}"#[..],
                &b"\x04\x03\x02\x01"[..],
                None,
            ),
            (
                true,
                &br#"{"type":"ASR_TOKENS","req_id":"asr-1","count":1,"observe":true}"#[..],
                &b"\x04\x03\x02\x01\x08\x07\x06\x05\x00\x00\xc0\x3f"[..],
                Some(vec![AsrTokenObservation {
                    top1_id: 0x0506_0708,
                    margin: 1.5,
                }]),
            ),
        ] {
            let response = WorkerResponse::AsrTokens {
                req_id: "asr-1".into(),
                count: 1,
                observe,
                peak_device_memory_bytes: None,
            };
            golden(&response, header);
            assert!(response.carries_raw_frame());
            assert_eq!(response.req_id(), Some("asr-1"));
            assert!(response.validate_raw_frame(raw).is_ok());
            assert!(response.validate_raw_frame(&raw[..raw.len() - 1]).is_err());
            let ids = vec![0x0102_0304];
            assert_eq!(
                encode_asr_tokens_frame(&ids, observations.as_deref()).unwrap(),
                raw
            );
            assert_eq!(
                decode_asr_tokens_frame(raw, 1, observe).unwrap(),
                AsrTokenFrame { ids, observations }
            );
        }
        assert!(encode_asr_tokens_frame(&[10], Some(&[])).is_err());
    }

    #[test]
    fn transcribe_messages_round_trip_with_little_endian_raw_frames() {
        let request = WorkerRequest::Transcribe {
            req_id: "speech-1".into(),
            model_ref: "speech:0".into(),
            mel_frames: 2,
            valid_mel_frames: 1,
            observe: true,
        };
        let json = serde_json::to_vec(&request).unwrap();
        assert_eq!(json, br#"{"type":"TRANSCRIBE","req_id":"speech-1","model_ref":"speech:0","mel_frames":2,"valid_mel_frames":1,"observe":true}"#);
        assert_eq!(
            serde_json::from_slice::<WorkerRequest>(&json).unwrap(),
            request
        );
        assert_eq!(request.wire_type(), "TRANSCRIBE");
        assert_eq!(request.req_id(), Some("speech-1"));
        assert!(request.carries_raw_frame());
        let mel = encode_f32_frame(&vec![1.0; 256]);
        assert_eq!(&mel[..4], &[0, 0, 128, 63]);
        assert_eq!(decode_f32_frame(&mel).unwrap(), vec![1.0; 256]);
        request.validate_raw_frame(&mel).unwrap();
        let unsupported = WorkerResponse::unsupported_request(&request);
        assert!(
            matches!(unsupported, WorkerResponse::Err { req_id: Some(id), code, msg, .. }
            if id == "speech-1" && code == ERR_UNSUPPORTED_REQUEST && msg.contains("TRANSCRIBE"))
        );

        let responses = [
            (
                WorkerResponse::EncoderOutput {
                    req_id: "speech-1".into(),
                    frames: 1,
                },
                r#"{"type":"ENCODER_OUTPUT","req_id":"speech-1","frames":1}"#,
                vec![0; 4096],
            ),
            (
                WorkerResponse::DecodeTrace {
                    req_id: "speech-1".into(),
                    steps: 1,
                },
                r#"{"type":"DECODE_TRACE","req_id":"speech-1","steps":1}"#,
                vec![0; 40],
            ),
            (
                WorkerResponse::Transcript {
                    req_id: "speech-1".into(),
                    valid_encoder_frames: 1,
                    count: 1,
                    peak_device_memory_bytes: None,
                    peak_storage_buffer_bytes: None,
                },
                r#"{"type":"TRANSCRIPT","req_id":"speech-1","valid_encoder_frames":1,"count":1}"#,
                vec![0; 12],
            ),
        ];
        for (response, expected, raw) in responses {
            let json = serde_json::to_vec(&response).unwrap();
            assert_eq!(json, expected.as_bytes());
            assert_eq!(
                serde_json::from_slice::<WorkerResponse>(&json).unwrap(),
                response
            );
            assert_eq!(response.req_id(), Some("speech-1"));
            assert!(response.carries_raw_frame());
            response.validate_raw_frame(&raw).unwrap();
            assert!(response.validate_raw_frame(&raw[..raw.len() - 1]).is_err());
            let mut extra = raw;
            extra.push(0);
            assert!(response.validate_raw_frame(&extra).is_err());
        }
        assert!(request.validate_raw_frame(&mel[..mel.len() - 4]).is_err());
        let mut extra = mel;
        extra.extend_from_slice(&[0; 4]);
        assert!(request.validate_raw_frame(&extra).is_err());
        let overflow = WorkerResponse::Transcript {
            req_id: "overflow".into(),
            valid_encoder_frames: 1,
            count: usize::MAX,
            peak_device_memory_bytes: None,
            peak_storage_buffer_bytes: None,
        };
        assert!(overflow.validate_raw_frame(&[]).is_err());
    }

    #[test]
    fn transcribe_memory_telemetry_is_optional_and_round_trips_in_v4() {
        let old = r#"{"type":"TRANSCRIPT","req_id":"speech","valid_encoder_frames":1,"count":0}"#;
        let mut reply: WorkerResponse = serde_json::from_str(old).unwrap();
        assert_eq!(serde_json::to_string(&reply).unwrap(), old);
        let WorkerResponse::Transcript {
            peak_device_memory_bytes,
            peak_storage_buffer_bytes,
            ..
        } = &mut reply
        else {
            panic!("expected transcript")
        };
        assert!(peak_device_memory_bytes.is_none() && peak_storage_buffer_bytes.is_none());
        *peak_device_memory_bytes = Some(123456);
        *peak_storage_buffer_bytes = Some(65432);
        let encoded = serde_json::to_value(&reply).unwrap();
        assert_eq!(encoded["peak_device_memory_bytes"], 123456);
        assert_eq!(encoded["peak_storage_buffer_bytes"], 65432);
        assert_eq!(
            serde_json::from_value::<WorkerResponse>(encoded).unwrap(),
            reply
        );
        assert_eq!(WORKER_PROTOCOL_VERSION, 5);
    }

    #[test]
    fn decode_trace_record_codec_pins_all_forty_bytes() {
        let record = DecodeTraceRecord {
            frame_index: -1,
            token_top1: 8192,
            token_top2: 5,
            duration_top1: 4,
            duration_top2: 0,
            token_logit1: 1.0,
            token_logit2: -2.0,
            duration_logit1: 0.5,
            duration_logit2: 4.0,
            flags: 3,
        };
        let expected = [
            255, 255, 255, 255, 0, 32, 0, 0, 5, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 128, 63, 0,
            0, 0, 192, 0, 0, 0, 63, 0, 0, 128, 64, 3, 0, 0, 0,
        ];
        assert_eq!(
            encode_decode_trace_frame(std::slice::from_ref(&record)),
            expected
        );
        assert_eq!(
            decode_decode_trace_frame(&expected, 1).unwrap(),
            vec![record.clone()]
        );
        let two = encode_decode_trace_frame(&[record.clone(), record.clone()]);
        assert_eq!(
            decode_decode_trace_frame(&two, 2).unwrap(),
            vec![record.clone(), record]
        );
        assert!(decode_decode_trace_frame(&expected[..39], 1).is_err());
        assert!(decode_decode_trace_frame(&expected, 0).is_err());
        assert!(decode_decode_trace_frame(&expected, 2).is_err());
        let mut reserved_flag = expected;
        reserved_flag[36] = 4;
        assert!(decode_decode_trace_frame(&reserved_flag, 1).is_err());
        assert!(decode_decode_trace_frame(&[], 0).unwrap().is_empty());
    }

    #[test]
    fn transcript_record_codec_pins_triple_order_and_little_endian_bytes() {
        let records = vec![TranscriptRecord {
            token_id: 258,
            frame_index: 3,
            duration: 4,
        }];
        let expected = [2, 1, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0];
        assert_eq!(encode_transcript_frame(&records), expected);
        assert_eq!(decode_transcript_frame(&expected, 1).unwrap(), records);
        assert!(decode_transcript_frame(&expected[..8], 1).is_err());
        assert!(decode_transcript_frame(&expected, 0).is_err());
        assert!(decode_transcript_frame(&[], usize::MAX).is_err());
        assert!(decode_transcript_frame(&[], 0).unwrap().is_empty());
    }

    #[test]
    fn loaded_transcribe_revision_round_trips_and_is_omitted_when_absent() {
        let mut loaded = WorkerResponse::loaded("load".into(), "speech:0".into(), 0, 1, None, None);
        let legacy = br#"{"type":"LOADED","req_id":"load","model_ref":"speech:0","dims":0,"cold_load_ms":1}"#;
        assert_eq!(serde_json::to_vec(&loaded).unwrap(), legacy);
        assert_eq!(
            serde_json::from_slice::<WorkerResponse>(legacy).unwrap(),
            loaded
        );
        let WorkerResponse::Loaded {
            transcribe_revision,
            ..
        } = &mut loaded
        else {
            unreachable!()
        };
        *transcribe_revision = Some(TranscribeRevision {
            kernel_revision: "transcribe-v1".into(),
            decode_rule: "tdt-v1".into(),
        });
        let expected = br#"{"type":"LOADED","req_id":"load","model_ref":"speech:0","dims":0,"cold_load_ms":1,"transcribe_revision":{"kernel_revision":"transcribe-v1","decode_rule":"tdt-v1"}}"#;
        assert_eq!(serde_json::to_vec(&loaded).unwrap(), expected);
        assert_eq!(
            serde_json::from_slice::<WorkerResponse>(expected).unwrap(),
            loaded
        );
    }

    #[test]
    fn packed_planner_boundaries_ties_occurrences_and_order_restoration() {
        let lengths = [1, 127, 128, 129, 255, 256, 257];
        let plan = plan_packed(&lengths).unwrap();
        assert_eq!(plan.passes, vec![vec![5], vec![4, 0], vec![3, 1]]);
        assert_eq!(plan.singles, vec![2, 6]);
        let mut occurrences = vec![0; lengths.len()];
        let mut restored = vec![0; lengths.len()];
        for &index in plan.passes.iter().flatten().chain(&plan.singles) {
            occurrences[index] += 1;
            restored[index] = lengths[index];
        }
        assert_eq!(occurrences, vec![1; lengths.len()]);
        assert_eq!(restored, lengths);
        assert_eq!(
            plan_packed(&[128, 128, 128, 128]).unwrap().passes,
            vec![vec![0, 1], vec![2, 3]]
        );
        assert_eq!(plan_packed(&[1]).unwrap().singles, vec![0]);
        assert!(plan_packed(&[0]).is_err());
    }

    #[test]
    fn packed_masks_match_independent_segment_oracle() {
        for lengths in [
            vec![1, 127, 128],
            vec![127, 129],
            vec![129, 126, 1],
            vec![255, 1],
            vec![256],
            vec![128, 1],
        ] {
            let owners: Vec<_> = lengths
                .iter()
                .enumerate()
                .flat_map(|(segment, &len)| (0..len).map(move |position| (segment, position)))
                .collect();
            let (mask, positions) = packed_mask_positions(&lengths, 256).unwrap();
            for q in 0..256 {
                assert_eq!(positions[q], owners.get(q).map_or(0, |&(_, pos)| pos));
                for k in 0..256 {
                    let allowed = match (owners.get(q), owners.get(k)) {
                        (Some(&(sq, pq)), Some(&(sk, pk))) => sq == sk && pk <= pq,
                        (None, _) => q == k,
                        _ => false,
                    };
                    assert_eq!(
                        mask[q * 256 + k],
                        if allowed { 0.0 } else { -10_000.0 },
                        "lengths={lengths:?} q={q} k={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn packed_plan_validation_rejects_whole_invalid_plan() {
        assert!(validate_packed_passes(&[127, 129], &[vec![1, 0]]).is_ok());
        for passes in [
            vec![vec![0]],
            vec![vec![0, 0, 1]],
            vec![vec![0, 2]],
            vec![vec![], vec![0, 1]],
        ] {
            assert!(validate_packed_passes(&[127, 129], &passes).is_err());
        }
        assert!(validate_packed_passes(&[257], &[vec![0]]).is_err());
    }

    #[test]
    fn packed_requests_have_distinct_wire_tags_and_raw_frame() {
        let request = WorkerRequest::EmbedPacked {
            req_id: "packed".into(),
            model_ref: "model".into(),
            program_revision: 1,
            items: vec![
                WorkerTokenItem {
                    id: "a".into(),
                    n_tokens: 127,
                },
                WorkerTokenItem {
                    id: "b".into(),
                    n_tokens: 129,
                },
            ],
            passes: vec![vec![1, 0]],
        };
        let bytes = serde_json::to_vec(&request).unwrap();
        assert_eq!(
            serde_json::from_slice::<WorkerRequest>(&bytes).unwrap(),
            request
        );
        assert_eq!(request.wire_type(), "EMBED_PACKED");
        assert!(request.carries_raw_frame());
        assert_eq!(request.req_id(), Some("packed"));
        for request in [
            WorkerRequest::AneAdmitPacked {
                req_id: "admit".into(),
                model_ref: "model".into(),
                program_revision: 1,
            },
            WorkerRequest::AneEvictPacked {
                req_id: "evict".into(),
                model_ref: "model".into(),
                program_revision: 1,
            },
        ] {
            assert!(!request.carries_raw_frame());
            assert_eq!(
                serde_json::from_slice::<WorkerRequest>(&serde_json::to_vec(&request).unwrap())
                    .unwrap(),
                request
            );
        }
    }

    #[test]
    fn v4_hello_without_packed_keeps_minimal_bytes_and_binding() {
        let bytes = br#"{"v":4,"nonce":"legacy","engine":{"engine":"ane-direct-worker","version":"0.1.0"},"pid":42,"max_frame":16777216,"manifest_digest":"manifest","kernel_revision":"ane-direct-graph-v1"}"#;
        let mut hello: WorkerHello = serde_json::from_slice(bytes).unwrap();
        assert!(hello.packed.is_none());
        assert_eq!(serde_json::to_vec(&hello).unwrap(), bytes);
        let expected = ExpectedHelloBinding {
            manifest_digest: "manifest".into(),
            kernel_revision: "ane-direct-graph-v1".into(),
        };
        check_hello_binding(&hello, Some(&expected)).unwrap();
        let refusal = check_hello_binding(&hello, Some(&binding())).unwrap_err();
        hello.packed = Some(PackedCapability::tight256());
        check_hello_binding(&hello, Some(&expected)).unwrap();
        assert_eq!(
            check_hello_binding(&hello, Some(&binding())).unwrap_err(),
            refusal
        );
        let original_engine = serde_json::to_vec(&hello.engine).unwrap();
        hello.packed = None;
        assert_eq!(serde_json::to_vec(&hello.engine).unwrap(), original_engine);
    }

    #[test]
    fn raw_i32_frames_round_trip() {
        let values = [-1, 0, 42, i32::MAX];
        assert_eq!(
            decode_i32_frame(&encode_i32_frame(&values)).unwrap(),
            values
        );
    }

    #[test]
    fn raw_f32_frames_round_trip() {
        let values = [-1.25, 0.0, 42.5, f32::INFINITY];
        assert_eq!(
            decode_f32_frame(&encode_f32_frame(&values)).unwrap(),
            values
        );
    }

    #[test]
    fn rerank_and_generate_messages_round_trip_with_raw_frames() {
        let rerank = WorkerRequest::Rerank {
            req_id: "rerank-1".to_string(),
            model_ref: "llama:0".to_string(),
            query_n_tokens: 2,
            candidates: vec![
                WorkerCandidate { n_tokens: 3 },
                WorkerCandidate { n_tokens: 4 },
            ],
        };
        let encoded = serde_json::to_vec(&rerank).unwrap();
        assert_eq!(
            serde_json::from_slice::<WorkerRequest>(&encoded).unwrap(),
            rerank
        );
        let ids = [101, 102, 201, 202, 203, 301, 302, 303, 304];
        assert_eq!(decode_i32_frame(&encode_i32_frame(&ids)).unwrap(), ids);

        let generate = WorkerRequest::Generate {
            req_id: "generate-1".to_string(),
            model_ref: "llama:0".to_string(),
            max_tokens: 8,
            grammar: Some("root ::= \"yes\" | \"no\"".to_string()),
        };
        let encoded = serde_json::to_vec(&generate).unwrap();
        assert_eq!(
            serde_json::from_slice::<WorkerRequest>(&encoded).unwrap(),
            generate
        );
        let generated = serde_json::to_value(WorkerResponse::Text {
            req_id: "generate-1".to_string(),
            text: "yes".to_string(),
            n_prompt: 4,
            n_gen: 1,
            finish_reason: "stop".to_string(),
            generated_token_ids: vec![9693],
        })
        .unwrap();
        assert_eq!(generated["type"], "TEXT");
        assert_eq!(generated["generated_token_ids"], serde_json::json!([9693]));
    }

    fn hello(engine: &str, manifest: Option<&str>, revision: Option<&str>) -> WorkerHello {
        WorkerHello {
            v: WORKER_PROTOCOL_VERSION,
            nonce: "0123456789abcdef".to_string(),
            engine: EngineIdentity {
                engine: engine.to_string(),
                version: "test".to_string(),
                build_flags: BTreeMap::new(),
            },
            pid: 1,
            max_frame: DEFAULT_MAX_FRAME_BYTES,
            manifest_digest: manifest.map(str::to_owned),
            kernel_revision: revision.map(str::to_owned),
            packed: None,
        }
    }

    fn binding() -> ExpectedHelloBinding {
        ExpectedHelloBinding {
            manifest_digest: "a".repeat(64),
            kernel_revision: "ane-direct-graph-v1".to_string(),
        }
    }

    #[test]
    fn worker_protocol_is_version_five() {
        assert_eq!(WORKER_PROTOCOL_VERSION, 5);
    }

    #[test]
    fn hello_binding_fields_are_optional_on_the_wire() {
        let legacy = serde_json::json!({
            "v": 4,
            "nonce": "0123456789abcdef",
            "engine": {
                "engine": "llama.cpp-worker",
                "version": "0",
                "build_flags": { "backend": "metal" },
            },
            "pid": 1,
            "max_frame": DEFAULT_MAX_FRAME_BYTES,
        });
        let decoded: WorkerHello = serde_json::from_value(legacy.clone()).unwrap();
        assert_eq!(decoded.manifest_digest, None);
        assert_eq!(decoded.kernel_revision, None);
        assert_eq!(serde_json::to_value(&decoded).unwrap(), legacy);

        let bound = hello("owned-cuda", Some("abc"), Some("rev"));
        let encoded = serde_json::to_value(&bound).unwrap();
        assert_eq!(encoded["manifest_digest"], "abc");
        assert_eq!(encoded["kernel_revision"], "rev");
        assert_eq!(
            serde_json::from_value::<WorkerHello>(encoded).unwrap(),
            bound
        );
    }

    #[test]
    fn owned_hello_must_match_the_expected_binding() {
        let expected = binding();
        let digest = expected.manifest_digest.as_str();
        for engine in OWNED_WORKER_HELLO_ENGINES {
            assert_eq!(
                check_hello_binding(
                    &hello(engine, Some(digest), Some("ane-direct-graph-v1")),
                    Some(&expected)
                ),
                Ok(())
            );
            let cases = [
                (None, Some("ane-direct-graph-v1"), ERR_MANIFEST_MISMATCH),
                (
                    Some("b".repeat(64)),
                    Some("ane-direct-graph-v1"),
                    ERR_MANIFEST_MISMATCH,
                ),
                (Some(digest.to_string()), None, ERR_KERNEL_REVISION_MISMATCH),
                (
                    Some(digest.to_string()),
                    Some("ane-direct-graph-v0"),
                    ERR_KERNEL_REVISION_MISMATCH,
                ),
            ];
            for (manifest, revision, code) in cases {
                let refusal = check_hello_binding(
                    &hello(engine, manifest.as_deref(), revision),
                    Some(&expected),
                )
                .expect_err("a missing or different binding field is refused");
                assert_eq!(refusal.code, code, "{engine} {manifest:?} {revision:?}");
                assert_eq!(refusal.engine, engine);
            }
        }
    }

    #[test]
    fn unbound_lanes_and_non_owned_workers_skip_the_binding_check() {
        for engine in OWNED_WORKER_HELLO_ENGINES {
            assert_eq!(
                check_hello_binding(&hello(engine, None, None), None),
                Ok(())
            );
        }
        for engine in ["owned-metal-decode", "llama.cpp-worker"] {
            assert_eq!(
                check_hello_binding(&hello(engine, None, None), Some(&binding())),
                Ok(())
            );
        }
    }

    #[test]
    fn rerank_sequences_round_trips_with_one_i32_frame() {
        let sequences = [vec![1, 10, 11, 2], vec![1, 20, 2], vec![1, 30, 31, 32, 2]];
        let request = WorkerRequest::RerankSequences {
            req_id: "rerank-7".to_string(),
            model_ref: "owned:0".to_string(),
            sequences: sequences
                .iter()
                .map(|sequence| WorkerSequence {
                    n_tokens: sequence.len(),
                })
                .collect(),
        };
        let encoded = serde_json::to_value(&request).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({
                "type": "RERANK_SEQUENCES",
                "req_id": "rerank-7",
                "model_ref": "owned:0",
                "sequences": [{ "n_tokens": 4 }, { "n_tokens": 3 }, { "n_tokens": 5 }],
            })
        );
        assert_eq!(request.wire_type(), "RERANK_SEQUENCES");
        assert!(request.carries_raw_frame());
        assert_eq!(
            serde_json::from_value::<WorkerRequest>(encoded).unwrap(),
            request
        );
        let flat: Vec<i32> = sequences.concat();
        assert_eq!(decode_i32_frame(&encode_i32_frame(&flat)).unwrap(), flat);
    }

    #[test]
    fn ane_shape_messages_round_trip_without_raw_frames() {
        let admit = WorkerRequest::AneAdmitShape {
            req_id: "admit-1".to_string(),
            model_ref: "ane:0".to_string(),
            shape: 512,
        };
        let evict = WorkerRequest::AneEvictShape {
            req_id: "evict-1".to_string(),
            model_ref: "ane:0".to_string(),
            shape: 512,
        };
        for (request, wire) in [(admit, "ANE_ADMIT_SHAPE"), (evict, "ANE_EVICT_SHAPE")] {
            let encoded = serde_json::to_value(&request).unwrap();
            assert_eq!(encoded["type"], wire);
            assert_eq!(encoded["shape"], 512);
            assert_eq!(request.wire_type(), wire);
            assert!(!request.carries_raw_frame());
            assert_eq!(
                serde_json::from_value::<WorkerRequest>(encoded).unwrap(),
                request
            );
        }

        let admitted = WorkerResponse::Admitted {
            req_id: "admit-1".to_string(),
            inventory: AnePlacementInventory {
                executables: vec![
                    AneExecutable {
                        id: "exe-0".to_string(),
                        layers: vec![0, 1, 2],
                    },
                    AneExecutable {
                        id: "exe-1".to_string(),
                        layers: vec![3],
                    },
                ],
                cpu_stages: vec!["token_embedding".to_string(), "pooling".to_string()],
            },
            cache_hit_layers: None,
            compiled_layers: None,
        };
        let encoded = serde_json::to_value(&admitted).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({
                "type": "ADMITTED",
                "req_id": "admit-1",
                "inventory": {
                    "executables": [
                        { "id": "exe-0", "layers": [0, 1, 2] },
                        { "id": "exe-1", "layers": [3] },
                    ],
                    "cpu_stages": ["token_embedding", "pooling"],
                },
            })
        );
        assert_eq!(
            serde_json::from_value::<WorkerResponse>(encoded).unwrap(),
            admitted
        );
        let evicted = WorkerResponse::Evicted {
            req_id: "evict-1".to_string(),
        };
        let encoded = serde_json::to_value(&evicted).unwrap();
        assert_eq!(
            encoded,
            serde_json::json!({ "type": "EVICTED", "req_id": "evict-1" })
        );
        assert_eq!(
            serde_json::from_value::<WorkerResponse>(encoded).unwrap(),
            evicted
        );
    }

    /// The cache fields on `LOADED` and `ADMITTED` are optional additions to
    /// protocol v3: a worker that sends them still talks to a module that
    /// predates them, and a module still accepts a worker that omits them.
    #[test]
    fn cache_fields_are_optional_in_both_directions() {
        // The replies as a module built before the fields existed decodes
        // them: the same tags and fields, minus the new ones.
        #[derive(Debug, Deserialize)]
        #[serde(tag = "type", rename_all = "SCREAMING_SNAKE_CASE")]
        enum OlderModuleResponse {
            Loaded {
                req_id: String,
                model_ref: String,
                dims: usize,
                cold_load_ms: u64,
                #[serde(default)]
                buckets: Option<Vec<usize>>,
            },
            Admitted {
                req_id: String,
                inventory: AnePlacementInventory,
            },
        }

        let loaded = WorkerResponse::Loaded {
            req_id: "load-1".into(),
            model_ref: "ane-direct:p:sha256:1".into(),
            dims: 1024,
            cold_load_ms: 5,
            buckets: Some(vec![128, 256]),
            ane_cached_shapes: Some(vec![128]),
            transcribe_revision: None,
            asr_revision: None,
            asr_residency: None,
        };
        let admitted = WorkerResponse::Admitted {
            req_id: "admit-1".into(),
            inventory: AnePlacementInventory::default(),
            cache_hit_layers: Some(27),
            compiled_layers: Some(1),
        };
        let loaded_wire = serde_json::to_value(&loaded).unwrap();
        let admitted_wire = serde_json::to_value(&admitted).unwrap();
        assert_eq!(loaded_wire["ane_cached_shapes"], serde_json::json!([128]));
        assert_eq!(admitted_wire["cache_hit_layers"], 27);
        assert_eq!(admitted_wire["compiled_layers"], 1);
        assert_eq!(
            serde_json::from_value::<WorkerResponse>(loaded_wire.clone()).unwrap(),
            loaded
        );
        assert_eq!(
            serde_json::from_value::<WorkerResponse>(admitted_wire.clone()).unwrap(),
            admitted
        );
        match serde_json::from_value::<OlderModuleResponse>(loaded_wire).unwrap() {
            OlderModuleResponse::Loaded {
                req_id,
                model_ref,
                dims,
                cold_load_ms,
                buckets,
            } => {
                assert_eq!(
                    (req_id.as_str(), model_ref.as_str(), dims, cold_load_ms),
                    ("load-1", "ane-direct:p:sha256:1", 1024, 5)
                );
                assert_eq!(buckets, Some(vec![128, 256]));
            }
            other => panic!("decoded as {other:?}"),
        }
        match serde_json::from_value::<OlderModuleResponse>(admitted_wire).unwrap() {
            OlderModuleResponse::Admitted { req_id, inventory } => {
                assert_eq!(req_id, "admit-1");
                assert_eq!(inventory, AnePlacementInventory::default());
            }
            other => panic!("decoded as {other:?}"),
        }

        // An older worker's replies, without the fields, decode with them
        // unset and encode back without them.
        let older_loaded = serde_json::json!({
            "type": "LOADED", "req_id": "load-1", "model_ref": "m", "dims": 8,
            "cold_load_ms": 1, "buckets": [128],
        });
        let older_admitted = serde_json::json!({
            "type": "ADMITTED", "req_id": "admit-1",
            "inventory": { "executables": [], "cpu_stages": [] },
        });
        let decoded = serde_json::from_value::<WorkerResponse>(older_loaded.clone()).unwrap();
        assert!(matches!(
            decoded,
            WorkerResponse::Loaded {
                ane_cached_shapes: None,
                transcribe_revision: None,
                asr_revision: None,
                asr_residency: None,
                ..
            }
        ));
        assert_eq!(serde_json::to_value(&decoded).unwrap(), older_loaded);
        let decoded = serde_json::from_value::<WorkerResponse>(older_admitted.clone()).unwrap();
        assert!(matches!(
            decoded,
            WorkerResponse::Admitted {
                cache_hit_layers: None,
                compiled_layers: None,
                ..
            }
        ));
        assert_eq!(serde_json::to_value(&decoded).unwrap(), older_admitted);
    }

    /// The module decodes worker replies with this crate's `WorkerResponse`,
    /// so a newer worker may add optional fields to `LOADED` and `ADMITTED`
    /// only while that type ignores fields it does not know.
    #[test]
    fn worker_response_ignores_unknown_extension_fields() {
        let loaded = serde_json::json!({
            "type": "LOADED", "req_id": "load-1", "model_ref": "m", "dims": 8,
            "cold_load_ms": 1, "buckets": [128], "ane_cached_shapes": [128],
            "added_later": {"nested": true},
        });
        assert_eq!(
            serde_json::from_value::<WorkerResponse>(loaded).unwrap(),
            WorkerResponse::Loaded {
                req_id: "load-1".into(),
                model_ref: "m".into(),
                dims: 8,
                cold_load_ms: 1,
                buckets: Some(vec![128]),
                ane_cached_shapes: Some(vec![128]),
                transcribe_revision: None,
                asr_revision: None,
                asr_residency: None,
            }
        );
        let admitted = serde_json::json!({
            "type": "ADMITTED", "req_id": "admit-1",
            "inventory": { "executables": [], "cpu_stages": [] },
            "cache_hit_layers": 28, "compiled_layers": 0, "added_later": 1,
        });
        assert_eq!(
            serde_json::from_value::<WorkerResponse>(admitted).unwrap(),
            WorkerResponse::Admitted {
                req_id: "admit-1".into(),
                inventory: AnePlacementInventory::default(),
                cache_hit_layers: Some(28),
                compiled_layers: Some(0),
            }
        );
    }

    /// A worker built from this crate must keep accepting requests from a
    /// newer module that adds optional fields the same way, so neither the
    /// requests nor HELLO's acknowledgement refuse fields they do not know.
    #[test]
    fn worker_side_decoding_ignores_unknown_fields() {
        let admit = serde_json::json!({
            "type": "ANE_ADMIT_SHAPE", "req_id": "a", "model_ref": "m", "shape": 128,
            "added_later": true,
        });
        assert_eq!(
            serde_json::from_value::<WorkerRequest>(admit).unwrap(),
            WorkerRequest::AneAdmitShape {
                req_id: "a".into(),
                model_ref: "m".into(),
                shape: 128,
            }
        );
        let load = serde_json::json!({
            "type": "LOAD", "req_id": "l", "artifact_path": "/p", "artifact_digest": "d",
            "format": "safetensors-package", "runtime_config": {}, "added_later": 1,
        });
        assert!(matches!(
            serde_json::from_value::<WorkerRequest>(load).unwrap(),
            WorkerRequest::Load { .. }
        ));
        let ack = serde_json::json!({
            "v": WORKER_PROTOCOL_VERSION, "accept": true, "max_frame": 4096, "added_later": 1,
        });
        assert!(
            serde_json::from_value::<WorkerHelloAck>(ack)
                .unwrap()
                .accept
        );
    }

    #[test]
    fn pong_serializes_ane_resident_shapes_only_when_set() {
        let llama_pong = serde_json::json!({
            "type": "PONG", "req_id": "ping-1", "rss_mb": 0, "models_loaded": 1,
        });
        let decoded: WorkerResponse = serde_json::from_value(llama_pong.clone()).unwrap();
        let WorkerResponse::Pong {
            ane_resident_shapes,
            ..
        } = &decoded
        else {
            panic!("fixture decodes as PONG");
        };
        assert_eq!(*ane_resident_shapes, None);
        assert_eq!(serde_json::to_value(&decoded).unwrap(), llama_pong);

        let direct = WorkerResponse::Pong {
            req_id: "ping-3".to_string(),
            rss_mb: 0,
            models_loaded: 2,
            placement_share: None,
            buckets: None,
            ane_resident_shapes: Some(BTreeMap::from([
                ("ane:0".to_string(), vec![128, 256]),
                ("ane:1".to_string(), vec![2048]),
            ])),
        };
        let encoded = serde_json::to_value(&direct).unwrap();
        assert_eq!(
            encoded["ane_resident_shapes"],
            serde_json::json!({ "ane:0": [128, 256], "ane:1": [2048] })
        );
        assert_eq!(
            serde_json::from_value::<WorkerResponse>(encoded).unwrap(),
            direct
        );
    }

    #[test]
    fn loaded_constructor_preserves_wire_bytes() {
        let minimal = WorkerResponse::loaded("load-1".into(), "m".into(), 8, 5, None, None);
        assert_eq!(
            serde_json::to_string(&minimal).unwrap(),
            r#"{"type":"LOADED","req_id":"load-1","model_ref":"m","dims":8,"cold_load_ms":5}"#
        );
        let with_shapes = WorkerResponse::loaded(
            "load-1".into(),
            "m".into(),
            8,
            5,
            Some(vec![128, 256]),
            Some(vec![128]),
        );
        assert_eq!(
            serde_json::to_string(&with_shapes).unwrap(),
            r#"{"type":"LOADED","req_id":"load-1","model_ref":"m","dims":8,"cold_load_ms":5,"buckets":[128,256],"ane_cached_shapes":[128]}"#
        );
    }

    #[test]
    fn unsupported_request_answer_names_the_request() {
        let request = WorkerRequest::RerankSequences {
            req_id: "rerank-9".to_string(),
            model_ref: "llama:0".to_string(),
            sequences: vec![WorkerSequence { n_tokens: 3 }],
        };
        let WorkerResponse::Err {
            req_id, code, msg, ..
        } = WorkerResponse::unsupported_request(&request)
        else {
            panic!("unsupported request answers ERR");
        };
        assert_eq!(req_id.as_deref(), Some("rerank-9"));
        assert_eq!(code, ERR_UNSUPPORTED_REQUEST);
        assert!(msg.contains("RERANK_SEQUENCES"));
    }
}
