//! Qwen3-ASR uses separate pipelines and request scratch from the legacy lanes.

mod compute;
mod decoder;
mod encoder;
mod inventory;
mod memory;
mod pace;

#[cfg(test)]
pub(crate) use inventory::validate as validate_inventory;

use std::sync::Arc;

use anyhow::{ensure, Result};

use super::{Device, Prepared};
use crate::{
    admission::Required,
    asr::{
        artifacts::Artifacts,
        request::{Position, Request},
    },
};
use compute::Compute;
use memory::{heap_size, upload, Memory, PendingMemory};

const WEIGHT_BYTES: u64 = 3_085_573_840;

pub(crate) struct Engine {
    device: Arc<Device>,
    half: Memory,
    q8: Memory,
    gpu: Compute,
    kept: Option<decoder::KeptPrompt>,
    pub max_duration_ms: usize,
    pub(crate) host_rss_after_load: Option<u64>,
}

pub(crate) struct Output {
    pub encoder: Option<Vec<f32>>,
    pub positions: Vec<Position>,
    pub peak_device_memory_bytes: u64,
}

pub(crate) fn requirements(max_duration_ms: usize) -> Required {
    use crate::asr::request::{kv_capacity, MAX_NON_AUDIO_PROMPT};
    let frames = max_duration_ms / 10;
    let rows = synapse_speech::qwen::audio_tokens(frames as u64) as u32;
    let capacity = kv_capacity(
        rows as usize + MAX_NON_AUDIO_PROMPT,
        64 + (frames + 1).div_ceil(4),
    ) as u32;
    let allocations = encoder::scratch(rows)
        .into_iter()
        .chain(decoder::scratch(capacity));
    let (largest, total) = allocations.fold((32 * 1024 * 1024, WEIGHT_BYTES), |(max, total), b| {
        (
            max.max(b.bytes),
            total + synapse_parity::vulkan::aligned_bytes(b.bytes),
        )
    });
    Required {
        min_storage_buffer_range: largest,
        min_device_local_bytes: total,
    }
}

/// The process's own share of its resident memory after a load.
///
/// Windows counts the buffers of a GPU without its own memory in the resident
/// size of the process that made them, so the weights would be reported twice:
/// as device memory and as host memory. A small part of them may lie in the
/// memory that the firmware sets aside for the GPU, outside the resident size,
/// so the difference can be negative. A copy of the weights kept in host memory
/// still shows, because it's as large as the weights.
fn host_bytes(rss: u64, device: u64, gpu_in_rss: bool) -> u64 {
    if gpu_in_rss {
        rss.saturating_sub(device).max(1)
    } else {
        rss
    }
}

impl Engine {
    pub(crate) fn load(
        prepared: Prepared,
        artifacts: Artifacts,
        max_duration_ms: usize,
        resident_bound: Option<u64>,
    ) -> Result<Self> {
        inventory::validate(&artifacts)?;
        let device = prepared.device;
        let (gpu, half, q8) =
            device.with_speech_budget(resident_bound.unwrap_or(WEIGHT_BYTES), || {
                let gpu = Compute::new(device.clone())?;
                let half = upload(&device, artifacts.half, decoder::EMBED, false)?;
                let q8 = upload(&device, artifacts.q8, decoder::LM_HEAD, true)?;
                Ok((gpu, half, q8))
            })?;
        let resident = q8.device_bytes() + half.device_bytes();
        let gpu_in_rss = cfg!(windows) && !device.adapter.discrete;
        let engine = Self {
            device,
            half,
            q8,
            gpu,
            kept: None,
            max_duration_ms,
            host_rss_after_load: synapse_core::worker_protocol::asr_host_rss_bytes()
                .map(|rss| host_bytes(rss, resident, gpu_in_rss)),
        };
        eprintln!(
            "qwen3-asr-vulkan loaded device_bytes={}",
            engine.resident_bytes()
        );
        Ok(engine)
    }

    pub(crate) fn resident_bytes(&self) -> u64 {
        self.q8.device_bytes() + self.half.device_bytes()
    }

    pub(crate) fn transcribe(
        &mut self,
        request: &Request<'_>,
        mel: &[f32],
        progress: &mut impl FnMut() -> Result<()>,
    ) -> Result<Output> {
        let result = self.run(request, mel, progress);
        // A failed request may leave unsubmitted descriptor views into scratch
        // that is about to drop. Never reuse them on the next request.
        self.gpu.clear_pending();
        result
    }

    fn run(
        &mut self,
        request: &Request<'_>,
        mel: &[f32],
        progress: &mut impl FnMut() -> Result<()>,
    ) -> Result<Output> {
        let rows = request.audio.len() as u32;
        let enc_plan = encoder::scratch(rows);
        let dec_plan = decoder::scratch(request.capacity as u32);
        let scratch: u64 = enc_plan
            .iter()
            .chain(&dec_plan)
            .map(|p| synapse_parity::vulkan::aligned_bytes(p.bytes))
            .sum();
        ensure!(
            scratch + self.resident_bytes() <= heap_size(&self.device),
            "vulkan_insufficient_memory"
        );
        let allocate = || {
            let enc_pending = PendingMemory::prepare(&self.device, enc_plan.clone())?;
            let dec_pending = PendingMemory::prepare(&self.device, dec_plan.clone())?;
            self.device.with_speech_budget(
                enc_pending.device_bytes() + dec_pending.device_bytes(),
                || Ok((enc_pending.allocate()?, dec_pending.allocate()?)),
            )
        };
        let (enc_mem, dec_mem) = match allocate() {
            // The recording needs the memory more than the kept names do.
            Err(_) if self.kept.take().is_some() => allocate()?,
            allocated => allocated?,
        };
        // The two request arenas coexist through the final readback. Their
        // allocation requirements include the driver's alignment padding.
        let names = self.kept.as_ref().map_or(0, |kept| kept.device_bytes());
        let peak_device_memory_bytes =
            self.resident_bytes() + names + enc_mem.device_bytes() + dec_mem.device_bytes();
        eprintln!(
            "qwen3-asr-vulkan request device_bytes={} kv_capacity={}",
            peak_device_memory_bytes, request.capacity
        );
        self.gpu.start_phase();
        encoder::Encoder {
            gpu: &mut self.gpu,
            weights: &self.half,
            mem: &enc_mem,
        }
        .run(mel, request.valid as u32, &mut *progress)?;
        self.gpu.finish_phase("encoder", request.audio.len());
        let positions = decoder::Decoder {
            gpu: &mut self.gpu,
            device: &self.device,
            kept: &mut self.kept,
            mem: &dec_mem,
            half: &self.half,
            q8: &self.q8,
            encoder: &enc_mem,
        }
        .run(request, progress)?;
        let encoder = if request.observe {
            let mut raw = vec![0; rows as usize * decoder::WIDTH as usize * 4];
            enc_mem.read("encoded", &mut raw)?;
            Some(synapse_core::decode_f32_frame(&raw)?)
        } else {
            None
        };
        Ok(Output {
            encoder,
            positions,
            peak_device_memory_bytes,
        })
    }
}

#[cfg(test)]
mod tests;
