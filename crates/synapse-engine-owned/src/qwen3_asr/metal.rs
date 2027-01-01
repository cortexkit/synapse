use std::{
    ffi::{c_char, c_void, CStr},
    path::Path,
    ptr::{self, NonNull},
};

use anyhow::{ensure, Context, Result};
use half::f16;
use synapse_quant::q8asr::VerifiedAsrArtifacts;

use super::{
    continuation,
    model::{self, Config, Dimensions},
    reusable_rows, rows_to_keep, token_blocks, top_two,
    weights::WeightHold,
    Chunk, DecodeInput, DecodePlan, DecodePosition, DecodeProgress, PREFILL_CHUNK,
};

static LIBRARY: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/qwen3_asr.metallib"));
/// Empty when it was built without a Metal 4 compiler.
static TENSOR_LIBRARY: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/qwen3_asr_tensor.metallib"));

/// Resident Metal decoder. The model keeps its private weights but no per-length
/// buffers, host embeddings, or host copy of any projection matrix.
pub struct MetalDecoder {
    gpu: Handle,
    _hold: WeightHold,
    config: Config,
    rope_frequencies: Vec<f32>,
    load_memory: LoadMemory,
    kept: Option<KeptPrompt>,
}

/// The start of a prompt, up to its audio, with the keys and values calculated for
/// it. A caller mostly sends the same list of names with the next recording.
struct KeptPrompt {
    ids: Vec<u32>,
    rows: Handle,
}

/// Before/after samples measure process-wide resident set size (RSS) and Metal's
/// device allocation counter; weight bytes count only this model's Metal tensors.
/// On unified memory the host and Metal metrics can overlap; do not add them.
#[derive(Clone, Copy, Debug)]
pub struct LoadMemory {
    pub host_rss_before_bytes: u64,
    pub host_rss_after_bytes: u64,
    pub device_allocated_before_bytes: u64,
    pub device_allocated_after_bytes: u64,
    pub device_weight_bytes: u64,
}

#[repr(C)]
struct RequestDimensions {
    capacity: u32,
    batch_capacity: u32,
    prompt_length: u32,
}

impl RequestDimensions {
    fn new(capacity: usize, prompt_length: usize) -> Result<Self> {
        Ok(Self {
            capacity: u32::try_from(capacity)?,
            // prefill_tensor.metal relies on the power of two.
            batch_capacity: prompt_length.min(PREFILL_CHUNK).next_power_of_two() as u32,
            prompt_length: u32::try_from(prompt_length)?,
        })
    }
}

impl MetalDecoder {
    /// Upload the decoder subset of the artifacts returned by the quantizer's
    /// verified ASR load boundary. `config_directory` holds the installed model's
    /// pinned `config.json` and `generation_config.json`.
    pub fn load(config_directory: &Path, artifacts: &VerifiedAsrArtifacts) -> Result<Self> {
        ensure!(
            !LIBRARY.is_empty(),
            "Qwen3-ASR was built without the Metal compiler"
        );
        let host_rss_before_bytes = rss()?;
        let config = Config::load(config_directory)?;
        let gpu = Handle::new(unsafe {
            synapse_qwen3_asr_load(
                &config.dims,
                LIBRARY.as_ptr(),
                LIBRARY.len(),
                TENSOR_LIBRARY.as_ptr(),
                TENSOR_LIBRARY.len(),
            )
        })?;
        let hold = model::load_decoder(&config, artifacts, |size| {
            let weight = unsafe { synapse_qwen3_asr_weight(gpu.ptr(), size) };
            NonNull::new(weight)
                .map(NonNull::as_ptr)
                .ok_or_else(last_error)
        })?;
        let mut load_memory = LoadMemory {
            host_rss_before_bytes,
            host_rss_after_bytes: rss()?,
            device_allocated_before_bytes: 0,
            device_allocated_after_bytes: 0,
            device_weight_bytes: 0,
        };
        unsafe {
            synapse_qwen3_asr_device_bytes(
                gpu.ptr(),
                &mut load_memory.device_allocated_before_bytes,
                &mut load_memory.device_allocated_after_bytes,
                &mut load_memory.device_weight_bytes,
            );
        }
        let head_dim = config.dims.head_dim as usize;
        let rope_frequencies = (0..head_dim)
            .step_by(2)
            .map(|dim| config.rope_theta.powf(-(dim as f32) / head_dim as f32))
            .collect();
        Ok(Self {
            gpu,
            _hold: hold,
            config,
            rope_frequencies,
            load_memory,
            kept: None,
        })
    }

    pub fn load_memory(&self) -> LoadMemory {
        self.load_memory
    }

    /// Run an unpadded prompt followed by greedy or teacher-forced continuation.
    /// The greedy result includes its stop id. A cap failure returns no trace.
    /// Request-owned Metal buffers drop on success and on any error.
    pub fn decode(
        &mut self,
        input: DecodeInput<'_>,
        mut progress: impl FnMut(DecodeProgress) -> Result<()>,
    ) -> Result<Vec<DecodePosition>> {
        let hidden = self.config.dims.hidden as usize;
        let plan = self.plan(input)?;
        let start = &plan.input.prompt_ids[..plan.input.audio_span.start];
        let mut request = Request::new(
            &self.gpu,
            &self.config.dims,
            &self.rope_frequencies,
            plan.capacity,
            plan.input.prompt_ids.len(),
        )?;
        let ready = request.reuse(self.kept.as_ref(), start)?;
        if ready > 0 {
            progress(DecodeProgress::Prefill { positions: ready })?;
        }
        let mut first = None;
        for (position, chunk, last) in plan.chunks(hidden, ready) {
            debug_assert_eq!(position, request.position);
            first = request.forward(chunk, last)?;
            if request.position == start.len() && ready < rows_to_keep(start.len()) {
                request.keep(&mut self.kept, start)?;
            }
            progress(DecodeProgress::Prefill {
                positions: request.position,
            })?;
        }
        continuation(
            first.context("ASR prompt produced no prediction")?,
            plan.input.forced_ids,
            plan.input.max_new_tokens,
            &self.config.stop_ids,
            |_, id| {
                request
                    .forward(Chunk::Tokens(&[id]), true)?
                    .context("ASR step produced no prediction")
            },
            &mut progress,
        )
    }

    /// Calculates the start of the next prompt, up to its audio, before the
    /// recording is there. Another prompt then only loses this work.
    pub fn read_ahead(&mut self, ids: &[u32]) -> Result<()> {
        let vocab = self.config.dims.vocab;
        ensure!(
            ids.len() < self.config.max_positions && ids.iter().all(|&id| id < vocab),
            "invalid start of an ASR prompt"
        );
        let rows = rows_to_keep(ids.len());
        let kept = |kept: &KeptPrompt| kept.ids == ids[..rows];
        if rows == 0 || self.kept.as_ref().is_some_and(kept) {
            return Ok(());
        }
        // `use_prefix` leaves at least the audio's first row to calculate.
        let positions = ids.len() + 1;
        let mut request = Request::new(
            &self.gpu,
            &self.config.dims,
            &self.rope_frequencies,
            positions,
            positions,
        )?;
        let ready = request.reuse(self.kept.as_ref(), ids)?;
        for (_, block) in token_blocks(ids, ready) {
            request.forward(Chunk::Tokens(block), false)?;
        }
        request.keep(&mut self.kept, ids)
    }

    fn plan<'a>(&self, input: DecodeInput<'a>) -> Result<DecodePlan<'a>> {
        DecodePlan::new(
            input,
            self.config.dims.hidden as usize,
            self.config.dims.vocab as usize,
            self.config.audio_id,
            self.config.max_positions,
        )
    }

    pub(super) fn request_bytes(
        &self,
        input: &synapse_core::AsrTranscribeRequest<'_>,
        span: std::ops::Range<usize>,
    ) -> Result<u64> {
        let capacity = super::validate_prompt(
            input.prompt_ids,
            span.clone(),
            input.max_new_tokens,
            input.forced_ids,
            self.config.dims.vocab as usize,
            self.config.audio_id,
            self.config.max_positions,
        )?;
        let dims = RequestDimensions::new(capacity, input.prompt_ids.len())?;
        // SAFETY: the inputs are initialized FFI structs with the same layout
        // as the native types. Sizing reads them without allocating buffers.
        let device = unsafe {
            synapse_qwen3_asr_request_bytes(&self.config.dims, &dims)
                + synapse_qwen3_asr_prefix_bytes(&self.config.dims, rows_to_keep(span.start) as u32)
        };
        let staging = u64::from(dims.batch_capacity)
            * (u64::from(self.config.dims.hidden) + 4 * self.rope_frequencies.len() as u64)
            * size_of::<u16>() as u64;
        Ok(device + staging)
    }
}

struct Request<'a> {
    gpu: Handle,
    hidden: usize,
    vocab: usize,
    rope_frequencies: &'a [f32],
    audio: Vec<u16>,
    cosines: Vec<u16>,
    sines: Vec<u16>,
    position: usize,
}

impl<'a> Request<'a> {
    fn new(
        model: &Handle,
        dims: &Dimensions,
        rope_frequencies: &'a [f32],
        capacity: usize,
        prompt_length: usize,
    ) -> Result<Self> {
        let (hidden, vocab) = (dims.hidden as usize, dims.vocab as usize);
        let dims = RequestDimensions::new(capacity, prompt_length)?;
        let batch_capacity = dims.batch_capacity as usize;
        let gpu = Handle::new(unsafe { synapse_qwen3_asr_create_request(model.ptr(), &dims) })?;
        Ok(Self {
            gpu,
            hidden,
            vocab,
            rope_frequencies,
            audio: vec![0; batch_capacity * hidden],
            cosines: vec![0; batch_capacity * rope_frequencies.len() * 2],
            sines: vec![0; batch_capacity * rope_frequencies.len() * 2],
            position: 0,
        })
    }

    /// Begins with the kept rows that fit a prompt with `ids` before its audio.
    fn reuse(&mut self, kept: Option<&KeptPrompt>, ids: &[u32]) -> Result<usize> {
        let Some(kept) = kept else { return Ok(0) };
        let rows = reusable_rows(&kept.ids, ids);
        if rows > 0 {
            check(unsafe {
                synapse_qwen3_asr_use_prefix(self.gpu.ptr(), kept.rows.ptr(), rows as u32)
            })?;
            self.position = rows;
        }
        Ok(rows)
    }

    /// Keeps the start of this prompt in place of the last one.
    fn keep(&self, kept: &mut Option<KeptPrompt>, ids: &[u32]) -> Result<()> {
        let rows = rows_to_keep(ids.len());
        // Frees the last one first, so that there are never two beside a request.
        *kept = None;
        *kept = Some(KeptPrompt {
            ids: ids[..rows].to_vec(),
            rows: Handle::new(unsafe {
                synapse_qwen3_asr_keep_prefix(self.gpu.ptr(), rows as u32)
            })?,
        });
        Ok(())
    }

    fn forward(&mut self, input: Chunk<'_>, read_logits: bool) -> Result<Option<DecodePosition>> {
        let (ids, audio_ptr, batch) = match input {
            Chunk::Tokens(ids) => (ids.as_ptr(), ptr::null(), ids.len()),
            Chunk::Audio(rows) => {
                for (dst, &value) in self.audio[..rows.len()].iter_mut().zip(rows) {
                    let encoded = f16::from_f32(value);
                    ensure!(
                        encoded.is_finite(),
                        "ASR encoder vector is not finite in f16"
                    );
                    *dst = encoded.to_bits();
                }
                (ptr::null(), self.audio.as_ptr(), rows.len() / self.hidden)
            }
        };
        // The ASR model repeats each unpadded token index on all three rotary
        // position axes, including audio slots, so one index supplies every angle.
        // Stride by a full head to preserve alignment between Metal rows.
        let half_head = self.rope_frequencies.len();
        for row in 0..batch {
            for (dim, &frequency) in self.rope_frequencies.iter().enumerate() {
                let (sin, cos) = (((self.position + row) as f32) * frequency).sin_cos();
                let i = row * half_head * 2 + dim;
                self.cosines[i] = f16::from_f32(cos).to_bits();
                self.sines[i] = f16::from_f32(sin).to_bits();
            }
        }
        check(unsafe {
            synapse_qwen3_asr_forward(
                self.gpu.ptr(),
                ids,
                audio_ptr,
                batch as u32,
                self.cosines.as_ptr(),
                self.sines.as_ptr(),
                i32::from(read_logits),
            )
        })?;
        self.position += batch;
        if !read_logits {
            return Ok(None);
        }
        // The native call awaited completion; this buffer has vocab f32s and
        // cannot be written again while we hold this synchronous borrow.
        let logits = unsafe {
            std::slice::from_raw_parts(synapse_qwen3_asr_logits(self.gpu.ptr()), self.vocab)
        };
        top_two(logits).map(Some)
    }
}

pub(super) struct Handle(NonNull<c_void>);

impl Handle {
    pub(super) fn new(raw: *mut c_void) -> Result<Self> {
        NonNull::new(raw).map(Self).ok_or_else(last_error)
    }

    pub(super) fn ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}

// Handles own retained Objective-C objects. Each call (including deallocation)
// can run on any thread, but Rust does not expose shared concurrent use.
unsafe impl Send for Handle {}

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { synapse_qwen3_asr_free(self.ptr()) };
    }
}

pub(super) fn rss() -> Result<u64> {
    let bytes = unsafe { synapse_qwen3_asr_rss() };
    ensure!(bytes != u64::MAX, "could not sample Qwen3-ASR host RSS");
    Ok(bytes)
}

fn check(status: i32) -> Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(last_error())
    }
}

fn last_error() -> anyhow::Error {
    let error = unsafe { CStr::from_ptr(synapse_qwen3_asr_error()) };
    anyhow::anyhow!("Qwen3-ASR Metal: {}", error.to_string_lossy())
}

unsafe extern "C" {
    fn synapse_qwen3_asr_load(
        d: *const Dimensions,
        library: *const u8,
        size: usize,
        tensor_library: *const u8,
        tensor_size: usize,
    ) -> *mut c_void;
    fn synapse_qwen3_asr_weight(raw: *mut c_void, size: usize) -> *mut c_void;
    fn synapse_qwen3_asr_create_request(
        raw: *mut c_void,
        dims: *const RequestDimensions,
    ) -> *mut c_void;
    fn synapse_qwen3_asr_request_bytes(d: *const Dimensions, dims: *const RequestDimensions)
        -> u64;
    fn synapse_qwen3_asr_forward(
        raw: *mut c_void,
        ids: *const u32,
        audio: *const u16,
        batch: u32,
        cosines: *const u16,
        sines: *const u16,
        read_logits: i32,
    ) -> i32;
    fn synapse_qwen3_asr_logits(raw: *mut c_void) -> *const f32;
    fn synapse_qwen3_asr_prefix_bytes(d: *const Dimensions, rows: u32) -> u64;
    fn synapse_qwen3_asr_keep_prefix(raw: *mut c_void, rows: u32) -> *mut c_void;
    fn synapse_qwen3_asr_use_prefix(raw: *mut c_void, prefix: *mut c_void, rows: u32) -> i32;
    fn synapse_qwen3_asr_device_bytes(
        raw: *mut c_void,
        before: *mut u64,
        after: *mut u64,
        weights: *mut u64,
    );
    fn synapse_qwen3_asr_rss() -> u64;
    fn synapse_qwen3_asr_error() -> *const c_char;
    fn synapse_qwen3_asr_free(raw: *mut c_void);
}

#[cfg(test)]
mod tests {
    use super::*;

    unsafe extern "C" {
        fn synapse_qwen3_asr_validate_request(dims: *const RequestDimensions) -> i32;
    }

    #[test]
    fn speech_memory_admission_qwen_decoder_accounts_for_cache_and_prefill_gate() -> Result<()> {
        let model: Dimensions = serde_json::from_value(serde_json::json!({
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "num_hidden_layers": 3,
            "vocab_size": 128,
            "rms_norm_eps": 1e-6,
        }))?;
        // Three layers of key/value caches alone cost 196608 bytes in both cases.
        // Only the larger prefill batch needs a separate f32 gate buffer.
        for (prompt, bytes) in [(9, 208_448), (17, 225_856)] {
            let request = RequestDimensions::new(1024, prompt)?;
            // SAFETY: the initialized native structs are borrowed for sizing.
            assert_eq!(
                unsafe { synapse_qwen3_asr_request_bytes(&model, &request) },
                bytes
            );
        }
        Ok(())
    }

    #[test]
    fn qwen3_asr_native_request_dimensions_accept_long_form_shapes() -> Result<()> {
        const AUDIO: u32 = 151_676;
        const HIDDEN: usize = 2048;
        // Use the fixture prompts for 120 s and 570 s and the 600 s prompt
        // from the memory test. No model or GPU is needed to validate the sizes.
        for (start, rows, cap, capacity) in [
            (9, 1560, 3064, 5120),
            (1000, 7410, 14314, 23552),
            (110, 7800, 15064, 23552),
        ] {
            let span = start..start + rows;
            let mut ids = vec![1; span.end + 6];
            ids[span.clone()].fill(AUDIO);
            let vectors = vec![0.0; rows * HIDDEN];
            let plan = DecodePlan::new(
                DecodeInput {
                    prompt_ids: &ids,
                    audio_span: span,
                    encoder_vectors: &vectors,
                    max_new_tokens: cap,
                    forced_ids: None,
                },
                HIDDEN,
                151_936,
                AUDIO,
                65_536,
            )?;
            let mut dims = RequestDimensions::new(plan.capacity, plan.input.prompt_ids.len())?;
            assert_eq!(dims.capacity, capacity);
            assert_eq!(dims.batch_capacity, 512);
            assert_eq!(dims.prompt_length as usize, ids.len());
            check(unsafe { synapse_qwen3_asr_validate_request(&dims) })?;
            dims.batch_capacity += 1;
            let error = check(unsafe { synapse_qwen3_asr_validate_request(&dims) }).unwrap_err();
            assert!(error.to_string().contains("batch_capacity=513"), "{error}");
        }
        Ok(())
    }
}
