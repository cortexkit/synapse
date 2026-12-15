use std::{
    ffi::{c_char, c_void, CStr, CString},
    path::Path,
    ptr::NonNull,
};

use anyhow::{ensure, Result};
use synapse_core::{AsrEngineError, AsrProgress, ASR_ENCODER_WIDTH};

use super::{encoder_group_complete, model::HalfPackage, ENCODER_LAYERS};

pub(super) struct MetalEncoder(Handle);

impl MetalEncoder {
    pub(super) fn load(path: &Path) -> Result<Self> {
        let model = Handle::new(unsafe { synapse_asr_encoder_new() })?;
        let mut package = HalfPackage::open(path)?;
        let mut buffer = Vec::new();
        visit_weights(|name, dims| {
            package.read(&format!("thinker.audio_tower.{name}"), dims, &mut buffer)?;
            let name = CString::new(name)?;
            check(unsafe {
                synapse_asr_encoder_weight(
                    model.ptr(),
                    name.as_ptr(),
                    buffer.as_ptr(),
                    dims.as_ptr(),
                    dims.len(),
                )
            })
        })?;
        Ok(Self(model))
    }

    pub(super) fn weight_bytes(&self) -> u64 {
        unsafe { synapse_asr_encoder_weight_bytes(self.0.ptr()) }
    }

    pub(super) fn encode(
        &mut self,
        mel: &[f32],
        valid_frames: usize,
        rows: usize,
        progress: &mut dyn FnMut(AsrProgress) -> Result<(), AsrEngineError>,
    ) -> Result<Vec<f32>, AsrEngineError> {
        let inference = |error: anyhow::Error| AsrEngineError::Inference(error.to_string());
        let request = Handle::new(unsafe {
            synapse_asr_encoder_begin(self.0.ptr(), mel.as_ptr(), valid_frames)
        })
        .map_err(inference)?;
        for layer in 0..ENCODER_LAYERS {
            check(unsafe { synapse_asr_encoder_layer(request.ptr(), layer) }).map_err(inference)?;
            if encoder_group_complete(layer + 1) {
                progress(AsrProgress::Encoder { layers: layer + 1 })?;
            }
        }
        let mut output = vec![0.0; rows * ASR_ENCODER_WIDTH];
        check(unsafe { synapse_asr_encoder_finish(request.ptr(), output.as_mut_ptr(), rows) })
            .map_err(inference)?;
        ensure_finite_output(&output)?;
        Ok(output)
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
        bytes: *const u8,
        dims: *const u32,
        rank: usize,
    ) -> i32;
    fn synapse_asr_encoder_weight_bytes(raw: *mut c_void) -> u64;
    fn synapse_asr_encoder_device_bytes() -> u64;
    fn synapse_asr_encoder_begin(raw: *mut c_void, mel: *const f32, frames: usize) -> *mut c_void;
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
