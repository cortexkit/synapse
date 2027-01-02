use std::{
    ffi::{c_char, c_void, CStr},
    ptr::{null_mut, NonNull},
    sync::Mutex,
};

use anyhow::{anyhow, ensure, Context};
use synapse_speech::qwen::MEL_BINS;

use super::{artifacts, AsrArtifacts, AsrObservation, AsrOutput, AsrRequest, Result};
use super::{ENCODER_WIDTH, PREFILL_CHUNK};
use crate::speech_memory::{before_allocation, load_free_bytes};

const CONV_BATCH_FRAMES: usize = 800;

#[repr(C)]
struct HostTensor {
    data: *const u8,
    bytes: usize,
}

#[repr(C)]
#[derive(Default)]
struct Token {
    id: u32,
    margin: f32,
}

unsafe extern "C" {
    fn synapse_cuda_asr_error() -> *const c_char;
    fn synapse_cuda_asr_load(
        q8: *const HostTensor,
        q8_count: usize,
        f16: *const HostTensor,
        f16_count: usize,
        out: *mut *mut c_void,
    ) -> i32;
    fn synapse_cuda_asr_unload(model: *mut c_void);
    fn synapse_cuda_asr_resident(model: *const c_void) -> usize;
    fn synapse_cuda_asr_peak(job: *const c_void) -> usize;
    fn synapse_cuda_asr_workspace(
        tokens: i32,
        prompt: i32,
        capacity: i32,
        bytes: *mut usize,
    ) -> i32;
    fn synapse_cuda_asr_free_bytes(model: *const c_void, free: *mut usize) -> i32;
    fn synapse_cuda_asr_begin(
        model: *mut c_void,
        frames: i32,
        tokens: i32,
        prompt: i32,
        capacity: i32,
        out: *mut *mut c_void,
    ) -> i32;
    fn synapse_cuda_asr_conv(job: *mut c_void, mel: *const f32, start: i32, count: i32) -> i32;
    fn synapse_cuda_asr_encoder_layer(job: *mut c_void, layer: i32) -> i32;
    fn synapse_cuda_asr_encoder_finish(job: *mut c_void, observe: *mut f32) -> i32;
    fn synapse_cuda_asr_keep(job: *mut c_void) -> i32;
    fn synapse_cuda_asr_begin_with_kept(job: *mut c_void) -> i32;
    fn synapse_cuda_asr_forget(model: *mut c_void) -> i32;
    fn synapse_cuda_asr_step(
        job: *mut c_void,
        ids: *const u32,
        count: i32,
        span_start: i32,
        span_len: i32,
        out: *mut Token,
    ) -> i32;
    fn synapse_cuda_asr_end(job: *mut c_void);
}

fn checked(status: i32) -> Result<()> {
    if status == 0 {
        return Ok(());
    }
    // The native diagnostic is a thread-local NUL-terminated string.
    let message = unsafe { CStr::from_ptr(synapse_cuda_asr_error()) };
    Err(crate::CudaFailure::from_native(
        message.to_string_lossy().into_owned(),
    ))
}

struct Model {
    native: NonNull<c_void>,
    /// The tokens of the last list of names, while the card keeps their rows.
    kept: Option<Vec<u32>>,
}
// Every run binds the model's device and the mutex serializes access to its
// native cuBLAS handle and stream. The request owner stays on the calling thread.
unsafe impl Send for Model {}
impl Drop for Model {
    fn drop(&mut self) {
        unsafe { synapse_cuda_asr_unload(self.native.as_ptr()) }
    }
}

struct Job(NonNull<c_void>);
impl Drop for Job {
    fn drop(&mut self) {
        unsafe { synapse_cuda_asr_end(self.0.as_ptr()) }
    }
}

pub struct OwnedCudaQwen3AsrEngine {
    model: Mutex<Model>,
}

impl OwnedCudaQwen3AsrEngine {
    pub fn resident_device_memory_bytes(&self) -> Result<u64> {
        let model = self
            .model
            .lock()
            .map_err(|_| anyhow!("CUDA ASR lock poisoned"))?;
        Ok(unsafe { synapse_cuda_asr_resident(model.native.as_ptr()) } as u64)
    }

    pub fn load(paths: AsrArtifacts<'_>) -> Result<Self> {
        Self::load_with_resident_bound(paths, None)
    }

    pub fn load_with_resident_bound(
        paths: AsrArtifacts<'_>,
        resident_bound: Option<u64>,
    ) -> Result<Self> {
        artifacts::with_weights(paths, |q8, f16| {
            crate::cuda::ensure_available()?;
            fn descriptors(tensors: &[&[u8]]) -> Vec<HostTensor> {
                tensors
                    .iter()
                    .map(|t| HostTensor {
                        data: t.as_ptr(),
                        bytes: t.len(),
                    })
                    .collect()
            }
            // Standalone callers predating the catalog bound still check the
            // size of the pinned weight buffers they are about to upload.
            let needed = resident_bound
                .unwrap_or_else(|| q8.iter().chain(f16).map(|w| w.len() as u64).sum());
            before_allocation(needed, load_free_bytes, || {
                let (q8, f16) = (descriptors(q8), descriptors(f16));
                let mut out = null_mut();
                // Both mappings and the descriptors live through the synchronous upload.
                checked(unsafe {
                    synapse_cuda_asr_load(q8.as_ptr(), q8.len(), f16.as_ptr(), f16.len(), &mut out)
                })?;
                let model = Model {
                    native: NonNull::new(out).context("missing CUDA ASR model")?,
                    kept: None,
                };
                Ok(Self {
                    model: Mutex::new(model),
                })
            })
        })
    }

    pub fn transcribe_with_progress(
        &self,
        request: AsrRequest<'_>,
        progress: &mut dyn FnMut() -> Result<()>,
    ) -> Result<AsrOutput> {
        let (tokens, capacity) = request.validate()?;
        let mut model = self
            .model
            .lock()
            .map_err(|_| anyhow!("CUDA ASR lock poisoned"))?;
        let native = model.native.as_ptr();
        let mut job = null_mut();
        // Request validation bounds every native dimension and slice. All
        // functions return after work on the model's stream has completed.
        let (tokens, prompt, capacity) = (
            tokens as i32,
            request.prompt_ids.len() as i32,
            capacity as i32,
        );
        let mut needed = 0;
        checked(unsafe { synapse_cuda_asr_workspace(tokens, prompt, capacity, &mut needed) })?;
        let mut begin = || {
            before_allocation(
                needed as u64,
                || {
                    let mut free = 0;
                    checked(unsafe { synapse_cuda_asr_free_bytes(native, &mut free) })?;
                    Ok(free as u64)
                },
                || {
                    checked(unsafe {
                        synapse_cuda_asr_begin(
                            native,
                            request.valid_mel_frames as i32,
                            tokens,
                            prompt,
                            capacity,
                            &mut job,
                        )
                    })
                },
            )
        };
        match begin() {
            // The recording needs the memory more than the kept names do.
            Err(_) if model.kept.take().is_some() => {
                checked(unsafe { synapse_cuda_asr_forget(native) })?;
                begin()?;
            }
            begun => begun?,
        }
        let tokens = tokens as usize;
        let job = Job(NonNull::new(job).context("missing CUDA ASR request")?);
        let p = job.0.as_ptr();
        for start in (0..request.valid_mel_frames).step_by(CONV_BATCH_FRAMES) {
            let n = (request.valid_mel_frames - start).min(CONV_BATCH_FRAMES);
            checked(unsafe {
                synapse_cuda_asr_conv(
                    p,
                    request.mel[start * MEL_BINS..].as_ptr(),
                    start as i32,
                    n as i32,
                )
            })?;
            progress()?;
        }
        for layer in 0..artifacts::ENCODER_LAYERS {
            checked(unsafe { synapse_cuda_asr_encoder_layer(p, layer as i32) })?;
            progress()?;
        }
        let mut observation = request.observe.then(|| AsrObservation {
            encoder_output: vec![0.0; tokens * ENCODER_WIDTH],
            top_two_margins: Vec::new(),
        });
        let encoder = observation
            .as_mut()
            .map_or(null_mut(), |o| o.encoder_output.as_mut_ptr());
        checked(unsafe { synapse_cuda_asr_encoder_finish(p, encoder) })?;
        if let Some(obs) = &observation {
            ensure!(
                obs.encoder_output.iter().all(|v| v.is_finite()),
                "non-finite ASR encoder output"
            );
        }

        let mut step = |ids: &[u32], out: *mut Token| {
            checked(unsafe {
                synapse_cuda_asr_step(
                    p,
                    ids.as_ptr(),
                    ids.len() as i32,
                    request.span.start as i32,
                    tokens as i32,
                    out,
                )
            })?;
            progress()
        };
        // The list of names stands before the sound, and callers mostly send the same
        // one with the next recording. It is calculated in blocks of its own, because
        // rows come out slightly different beside others, and keeping them must not
        // change a result.
        let (names, rest) = request.prompt_ids.split_at(super::names(&request));
        if model.kept.as_deref() == Some(names) {
            checked(unsafe { synapse_cuda_asr_begin_with_kept(p) })?;
        } else if !names.is_empty() {
            for ids in names.chunks(PREFILL_CHUNK) {
                step(ids, null_mut())?;
            }
            model.kept = None;
            match checked(unsafe { synapse_cuda_asr_keep(p) }) {
                Ok(()) => model.kept = Some(names.to_vec()),
                // The next recording calculates its names again, as without this.
                Err(error) => eprintln!("qwen3-asr-cuda names not kept: {error:#}"),
            }
        }
        let mut top = Token::default();
        let chunks = rest.chunks(PREFILL_CHUNK);
        let count = chunks.len();
        for (i, ids) in chunks.enumerate() {
            step(ids, if i + 1 == count { &mut top } else { null_mut() })?;
        }
        let generated_ids = super::generate(
            &request,
            (top.id, top.margin),
            |id| {
                let mut next = Token::default();
                checked(unsafe { synapse_cuda_asr_step(p, &id, 1, 0, 0, &mut next) })?;
                Ok((next.id, next.margin))
            },
            observation.as_mut(),
            progress,
        )?;
        Ok(AsrOutput {
            peak_device_memory_bytes: request
                .observe
                .then(|| unsafe { synapse_cuda_asr_peak(p) } as u64),
            generated_ids,
            observation,
        })
    }
}
