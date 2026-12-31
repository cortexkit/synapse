use std::{
    ffi::{c_char, c_void, CStr, CString},
    path::Path,
    ptr::NonNull,
};

use anyhow::{ensure, Result};
use synapse_core::{AsrEngineError, AsrProgress, ASR_ENCODER_WIDTH, ASR_MEL_BINS};

use super::{
    encoder_group_complete,
    model::HalfPackage,
    weights::{copy_weights, WeightCopy, WeightHold},
    ENCODER_LAYERS,
};

/// The frames of one convolution window.
const CONVOLUTION_FRAMES: usize = 100;
/// Attention never leaves its window of 800 mel frames, so the encoder can take
/// a long recording in segments of whole windows. Eight of them (64 seconds)
/// keep the GPU busy and the memory the same for every longer recording.
pub(super) const SEGMENT_FRAMES: usize = 8 * 800;

pub(super) struct MetalEncoder {
    model: Handle,
    _hold: WeightHold,
}

impl MetalEncoder {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let model = Handle::new(unsafe { synapse_asr_encoder_new() })?;
        let package = HalfPackage::open(path)?;
        let mut copies = Vec::new();
        visit_weights(|name, dims| {
            let (start, size) = package.range(&format!("thinker.audio_tower.{name}"), dims)?;
            let name = CString::new(name)?;
            let target = unsafe {
                synapse_asr_encoder_weight(model.ptr(), name.as_ptr(), dims.as_ptr(), dims.len())
            };
            ensure!(!target.is_null(), "{}", error());
            copies.push(WeightCopy {
                file: package.file(),
                start,
                size,
                target,
            });
            Ok(())
        })?;
        let hold = copy_weights(&copies)?;
        Ok(Self { model, _hold: hold })
    }

    pub(super) fn weight_bytes(&self) -> u64 {
        unsafe { synapse_asr_encoder_weight_bytes(self.model.ptr()) }
    }

    pub(super) fn encode(
        &mut self,
        mel: &[f32],
        valid_frames: usize,
        rows: usize,
        progress: &mut dyn FnMut(AsrProgress) -> Result<(), AsrEngineError>,
    ) -> Result<Vec<f32>, AsrEngineError> {
        let extent = valid_frames.min(CONVOLUTION_FRAMES);
        let mut output = vec![0.0; rows * ASR_ENCODER_WIDTH];
        let mut free = output.as_mut_slice();
        let segments = mel[..valid_frames * ASR_MEL_BINS].chunks(SEGMENT_FRAMES * ASR_MEL_BINS);
        let last = segments.len() - 1;
        for (index, segment) in segments.enumerate() {
            let frames = segment.len() / ASR_MEL_BINS;
            let rows = synapse_speech::qwen::audio_tokens(frames as u64) as usize;
            let (part, rest) = free.split_at_mut(rows * ASR_ENCODER_WIDTH);
            free = rest;
            // The caller counts layers, and the last segment finishes them.
            self.encode_segment(segment, extent, part, &mut |layers| {
                if index == last {
                    progress(AsrProgress::Encoder { layers })?;
                }
                Ok(())
            })?;
        }
        ensure_finite_output(&output)?;
        Ok(output)
    }

    fn encode_segment(
        &mut self,
        mel: &[f32],
        extent: usize,
        output: &mut [f32],
        progress: &mut dyn FnMut(usize) -> Result<(), AsrEngineError>,
    ) -> Result<(), AsrEngineError> {
        let inference = |error: anyhow::Error| AsrEngineError::Inference(error.to_string());
        let request = Handle::new(unsafe {
            synapse_asr_encoder_begin(
                self.model.ptr(),
                mel.as_ptr(),
                mel.len() / ASR_MEL_BINS,
                extent,
            )
        })
        .map_err(inference)?;
        for layer in 0..ENCODER_LAYERS {
            check(unsafe { synapse_asr_encoder_layer(request.ptr(), layer) }).map_err(inference)?;
            if encoder_group_complete(layer + 1) {
                progress(layer + 1)?;
            }
        }
        let rows = output.len() / ASR_ENCODER_WIDTH;
        check(unsafe { synapse_asr_encoder_finish(request.ptr(), output.as_mut_ptr(), rows) })
            .map_err(inference)
    }
}

fn visit_weights(mut weight: impl FnMut(&str, &[u32]) -> Result<()>) -> Result<()> {
    for (stage, channels) in [(1, 1), (2, 480), (3, 480)] {
        weight(&format!("conv2d{stage}.weight"), &[480, channels, 3, 3])?;
        weight(&format!("conv2d{stage}.bias"), &[480])?;
    }
    weight("conv_out.weight", &[1024, 480 * 16])?;
    for layer in 0..ENCODER_LAYERS {
        for (name, output, input) in [
            ("self_attn.q_proj", 1024, 1024),
            ("self_attn.k_proj", 1024, 1024),
            ("self_attn.v_proj", 1024, 1024),
            ("self_attn.out_proj", 1024, 1024),
            ("fc1", 4096, 1024),
            ("fc2", 1024, 4096),
        ] {
            let name = format!("layers.{layer}.{name}");
            weight(&format!("{name}.weight"), &[output, input])?;
            weight(&format!("{name}.bias"), &[output])?;
        }
        for name in ["self_attn_layer_norm", "final_layer_norm"] {
            weight(&format!("layers.{layer}.{name}.weight"), &[1024])?;
            weight(&format!("layers.{layer}.{name}.bias"), &[1024])?;
        }
    }
    for (name, output, input) in [("proj1", 1024, 1024), ("proj2", 2048, 1024)] {
        weight(&format!("{name}.weight"), &[output, input])?;
        weight(&format!("{name}.bias"), &[output])?;
    }
    weight("ln_post.weight", &[1024])?;
    weight("ln_post.bias", &[1024])
}

fn ensure_finite_output(output: &[f32]) -> Result<(), AsrEngineError> {
    if output.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(AsrEngineError::Inference(
            "non-finite encoder output".into(),
        ))
    }
}

pub(super) fn device_allocated_bytes() -> u64 {
    unsafe { synapse_asr_encoder_device_bytes() }
}

struct Handle(NonNull<c_void>);

impl Handle {
    fn new(raw: *mut c_void) -> Result<Self> {
        NonNull::new(raw).map(Self).ok_or_else(error)
    }

    fn ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }
}

// The retained native handles are used synchronously with exclusive Rust access.
unsafe impl Send for Handle {}

impl Drop for Handle {
    fn drop(&mut self) {
        unsafe { synapse_qwen3_asr_free(self.ptr()) };
    }
}

fn check(status: i32) -> Result<()> {
    ensure!(status == 0, "{}", error());
    Ok(())
}

fn error() -> anyhow::Error {
    let message = unsafe { CStr::from_ptr(synapse_asr_encoder_error()) };
    anyhow::anyhow!("Qwen3-ASR Metal encoder: {}", message.to_string_lossy())
}

unsafe extern "C" {
    #[cfg(test)]
    fn synapse_asr_encoder_check_feeds(inventory: *const u8, len: usize) -> i32;
    fn synapse_asr_encoder_new() -> *mut c_void;
    fn synapse_asr_encoder_weight(
        raw: *mut c_void,
        name: *const c_char,
        dims: *const u32,
        rank: usize,
    ) -> *mut c_void;
    fn synapse_asr_encoder_weight_bytes(raw: *mut c_void) -> u64;
    fn synapse_asr_encoder_device_bytes() -> u64;
    fn synapse_asr_encoder_begin(
        raw: *mut c_void,
        mel: *const f32,
        frames: usize,
        extent: usize,
    ) -> *mut c_void;
    fn synapse_asr_encoder_layer(raw: *mut c_void, layer: usize) -> i32;
    fn synapse_asr_encoder_finish(raw: *mut c_void, output: *mut f32, rows: usize) -> i32;
    fn synapse_asr_encoder_error() -> *const c_char;
    fn synapse_qwen3_asr_free(raw: *mut c_void);
}

#[test]
fn qwen3_asr_encoder_graph_feeds_match_loaded_tensor_names_and_shapes() -> Result<()> {
    let mut inventory = std::collections::BTreeMap::new();
    visit_weights(|name, dims| {
        ensure!(
            inventory.insert(name.to_owned(), dims.to_vec()).is_none(),
            "duplicate encoder weight {name}"
        );
        Ok(())
    })?;
    let bytes = serde_json::to_vec(&inventory)?;
    check(unsafe { synapse_asr_encoder_check_feeds(bytes.as_ptr(), bytes.len()) })
}

#[test]
fn qwen3_asr_encoder_works_in_whole_attention_windows() {
    let rung = |frames| unsafe { super::engine::synapse_asr_encoder_rung(frames) };
    // Eight frames become a row, and 800 frames, one window, 104 rows.
    assert_eq!(
        [rung(8), rung(512), rung(520), rung(800)],
        [16, 104, 104, 104]
    );
    assert_eq!(
        [rung(801), rung(1600), rung(SEGMENT_FRAMES)],
        [208, 208, 832]
    );
}
