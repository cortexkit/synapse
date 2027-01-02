//! Standalone CUDA engine for the pinned Qwen3-ASR 1.7B Q8_0/f16 package.

use std::{ops::Range, path::Path};

use anyhow::Result;

pub const ENCODER_WIDTH: usize = 2_048;
pub const PREFILL_CHUNK: usize = 512;
pub const STOP_IDS: [u32; 2] = [151_643, 151_645];
#[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
const VOCAB: usize = 151_936;

/// Direct engine input. Mel is row-major [mel_frames, 128], in f32.
pub struct AsrRequest<'a> {
    pub mel: &'a [f32],
    pub mel_frames: usize,
    pub valid_mel_frames: usize,
    pub prompt_ids: &'a [u32],
    pub span: Range<usize>,
    pub max_new_tokens: usize,
    pub observe: bool,
    /// `Some(&[])` scores one position (after prefill). Each additional ID scores
    /// another position, even when the predicted top token was a stop token.
    pub forced_ids: Option<&'a [u32]>,
}

#[derive(Debug)]
pub struct AsrOutput {
    pub peak_device_memory_bytes: Option<u64>,
    pub generated_ids: Vec<u32>,
    pub observation: Option<AsrObservation>,
}

#[derive(Debug)]
pub struct AsrObservation {
    /// Row-major [audio_tokens, 2048], after the encoder's second projection.
    pub encoder_output: Vec<f32>,
    /// One margin per `generated_ids` entry, in the same order.
    pub top_two_margins: Vec<f32>,
}

#[derive(Debug, thiserror::Error)]
pub enum AsrError {
    #[error("decode_limit_reached")]
    DecodeLimitReached,
    #[error("audio_too_long")]
    AudioTooLong,
    #[error("package_digest_mismatch: {0}")]
    PackageDigestMismatch(&'static str),
}

/// The paths in the worker's verified LOAD manifest (not the source checkpoint).
pub struct AsrArtifacts<'a> {
    pub q8_0: &'a Path,
    pub lineage: &'a Path,
    pub f16: &'a Path,
    /// A file that isn't among these is hashed before its upload.
    pub checked: &'a synapse_core::checked_files::CheckedFiles,
}

#[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
impl AsrRequest<'_> {
    fn validate(&self) -> Result<(usize, usize)> {
        use anyhow::ensure;
        use synapse_speech::qwen::{audio_tokens, MEL_BINS, NAME_LIST_TOKENS};
        const MAX_MEL_FRAMES: usize = 60_000;
        const MAX_CONTEXT_AND_TEMPLATE: usize = NAME_LIST_TOKENS + 128;
        const AUDIO_PAD: u32 = 151_676;

        if self.valid_mel_frames > MAX_MEL_FRAMES {
            return Err(AsrError::AudioTooLong.into());
        }
        ensure!(
            (1..=self.mel_frames).contains(&self.valid_mel_frames)
                && self.mel_frames <= MAX_MEL_FRAMES
                && self.mel.len() == self.mel_frames * MEL_BINS,
            "invalid ASR mel shape"
        );
        ensure!(
            self.mel[..self.valid_mel_frames * MEL_BINS]
                .iter()
                .all(|v| v.is_finite() && v.abs() <= 65_504.0),
            "ASR mel values must be finite and fit in f16"
        );
        let tokens = audio_tokens(self.valid_mel_frames as u64) as usize;
        ensure!(
            self.span.end <= self.prompt_ids.len()
                && self.span.end.checked_sub(self.span.start) == Some(tokens)
                && self.prompt_ids.len() - tokens <= MAX_CONTEXT_AND_TEMPLATE
                && self.prompt_ids.iter().enumerate().all(|(i, &id)| {
                    (id as usize) < VOCAB && (id == AUDIO_PAD) == self.span.contains(&i)
                }),
            "invalid ASR prompt or audio span"
        );
        // The mel count floors duration in 10 ms units. Use the upper edge of
        // that interval here; the caller sets the exact cap from audio samples.
        let cap = 64 + (self.valid_mel_frames + 1).div_ceil(4);
        ensure!(
            (1..=cap).contains(&self.max_new_tokens),
            "invalid ASR decode cap"
        );
        if let Some(forced) = self.forced_ids {
            ensure!(
                self.observe
                    && forced.len() < self.max_new_tokens
                    && forced.iter().all(|&id| (id as usize) < VOCAB),
                "invalid ASR forced trace"
            );
        }
        // Unlike the embedding lane, there is no fixed text-generation bucket.
        let capacity = (self.prompt_ids.len() + self.max_new_tokens).next_multiple_of(1024);
        Ok((tokens, capacity))
    }
}

/// How many tokens before the sound are worth keeping for the next recording. A
/// prompt without names has 9, and it must not take the place of a kept list.
#[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
fn names(request: &AsrRequest<'_>) -> usize {
    const WORTH_KEEPING: usize = 32;
    match request.span.start {
        before if before < WORTH_KEEPING => 0,
        before => before,
    }
}

#[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
fn generate(
    request: &AsrRequest<'_>,
    mut top: (u32, f32),
    mut step: impl FnMut(u32) -> Result<(u32, f32)>,
    mut observation: Option<&mut AsrObservation>,
    progress: &mut dyn FnMut() -> Result<()>,
) -> Result<Vec<u32>> {
    let limit = request
        .forced_ids
        .map_or(request.max_new_tokens, |ids| ids.len() + 1);
    let mut ids = Vec::with_capacity(limit);
    for i in 0..limit {
        let (id, margin) = top;
        anyhow::ensure!(
            (id as usize) < VOCAB && margin.is_finite() && margin >= 0.0,
            "invalid CUDA ASR logits"
        );
        ids.push(id);
        if let Some(obs) = observation.as_mut() {
            obs.top_two_margins.push(margin);
        }
        if ids.len() % 16 == 0 {
            progress()?;
        }
        if request.forced_ids.is_none() && STOP_IDS.contains(&id) {
            return Ok(ids);
        }
        if i + 1 < limit {
            top = step(request.forced_ids.map_or(id, |forced| forced[i]))?;
        }
    }
    if request.forced_ids.is_some() {
        Ok(ids)
    } else {
        Err(AsrError::DecodeLimitReached.into())
    }
}

#[cfg(any(test, all(feature = "cuda", not(target_os = "macos"))))]
mod artifacts;
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
mod native;
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
pub use native::OwnedCudaQwen3AsrEngine;

#[cfg(test)]
mod tests;

#[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
pub struct OwnedCudaQwen3AsrEngine;

#[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
impl OwnedCudaQwen3AsrEngine {
    pub fn load(_artifacts: AsrArtifacts<'_>) -> Result<Self> {
        anyhow::bail!("model_unsupported: CUDA support was not built")
    }

    pub fn transcribe_with_progress(
        &self,
        _request: AsrRequest<'_>,
        _progress: &mut dyn FnMut() -> Result<()>,
    ) -> Result<AsrOutput> {
        anyhow::bail!("model_unsupported: CUDA support was not built")
    }
}
