//! Qwen3-ASR over prepared mel features and rendered token ids.

use std::ops::Range;

use anyhow::{ensure, Context, Result};
use synapse_core::{AsrEngineError, AsrProgress, AsrTranscribeRequest, ASR_MEL_BINS};

#[cfg(target_os = "macos")]
mod encoder;
#[cfg(target_os = "macos")]
mod engine;

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
mod model;
#[cfg(target_os = "macos")]
mod weights;

#[cfg(target_os = "macos")]
pub use engine::{MetalAsrEngine, MetalAsrStageTiming};
#[cfg(target_os = "macos")]
pub use metal::{LoadMemory, MetalDecoder};

// Match ASR_BATCH in the native driver.
const PREFILL_CHUNK: usize = 512;
/// A block of at most this many rows runs on other kernels, whose results differ in
/// the last digits. Match ASR_MATVEC_BATCH in the native driver.
const SMALL_BLOCK: usize = 16;
const KV_ALIGNMENT: usize = 1024;
const MAX_MEL_FRAMES: usize = 60_000;
const ENCODER_GROUP_LAYERS: usize = 4;
const ENCODER_LAYERS: usize = 24;
const DECODE_GROUP_TOKENS: usize = 16;

/// A rendered prompt and the row-major output of the encoder's final projection
/// (`proj2`) for its audio span.
pub struct DecodeInput<'a> {
    pub prompt_ids: &'a [u32],
    pub audio_span: Range<usize>,
    pub encoder_vectors: &'a [f32],
    pub max_new_tokens: usize,
    /// `Some(&[])` observes the first position without feeding a teacher token.
    pub forced_ids: Option<&'a [u32]>,
}

/// One prediction, whether or not its id was fed back into the decoder.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DecodePosition {
    pub top_id: u32,
    pub margin: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecodeProgress {
    Prefill { positions: usize },
    Decode { positions: usize },
}

/// The request exhausted its generation budget before emitting a stop id.
#[derive(Debug, thiserror::Error)]
#[error("decode_limit_reached")]
pub struct DecodeLimitReached;

fn validate_mel(request: &AsrTranscribeRequest<'_>) -> Result<Range<usize>, AsrEngineError> {
    let invalid = |message: &str| AsrEngineError::InvalidInput(message.into());
    if !(1..=MAX_MEL_FRAMES).contains(&request.valid_mel_frames)
        || request.valid_mel_frames > request.mel_frames
        || request.mel_frames.checked_mul(ASR_MEL_BINS) != Some(request.mel.len())
    {
        return Err(invalid("invalid mel frame envelope"));
    }
    if request.forced_ids.is_some() && !request.observe {
        return Err(invalid("teacher forcing requires observation"));
    }
    let expected = synapse_speech::qwen::audio_tokens(request.valid_mel_frames as u64) as usize;
    let end = request
        .span
        .start
        .checked_add(request.span.len)
        .filter(|&end| end <= request.prompt_ids.len() && request.span.len == expected)
        .ok_or_else(|| invalid("audio span differs from valid mel frame count"))?;
    if !request.mel[..request.valid_mel_frames * ASR_MEL_BINS]
        .iter()
        .all(|value| value.is_finite() && value.abs() <= 65504.0)
    {
        return Err(invalid("non-finite mel in f16"));
    }
    Ok(request.span.start..end)
}

fn report_decode_progress(
    event: DecodeProgress,
    progress: &mut dyn FnMut(AsrProgress) -> Result<(), AsrEngineError>,
) -> Result<()> {
    match event {
        DecodeProgress::Prefill { positions } => progress(AsrProgress::Prefill { positions })?,
        DecodeProgress::Decode { positions } if positions.is_multiple_of(DECODE_GROUP_TOKENS) => {
            progress(AsrProgress::Decode { positions })?;
        }
        DecodeProgress::Decode { .. } => {}
    }
    Ok(())
}

fn encoder_group_complete(layers: usize) -> bool {
    layers.is_multiple_of(ENCODER_GROUP_LAYERS)
}

struct DecodePlan<'a> {
    input: DecodeInput<'a>,
    capacity: usize,
}

enum Chunk<'a> {
    Tokens(&'a [u32]),
    Audio(&'a [f32]),
}

impl<'a> DecodePlan<'a> {
    fn new(
        input: DecodeInput<'a>,
        hidden: usize,
        vocab: usize,
        audio_id: u32,
        max_positions: usize,
    ) -> Result<Self> {
        let span = &input.audio_span;
        ensure!(
            span.start < span.end && span.end <= input.prompt_ids.len(),
            "invalid ASR audio span"
        );
        ensure!(
            span.len().checked_mul(hidden) == Some(input.encoder_vectors.len()),
            "ASR encoder output does not match the audio span"
        );
        let capacity = validate_prompt(
            input.prompt_ids,
            span.clone(),
            input.max_new_tokens,
            input.forced_ids,
            vocab,
            audio_id,
            max_positions,
        )?;
        Ok(Self { input, capacity })
    }

    /// What is left to calculate once the first `ready` rows are there. They end
    /// at the audio at the latest.
    fn chunks(
        &self,
        hidden: usize,
        ready: usize,
    ) -> impl Iterator<Item = (usize, Chunk<'a>, bool)> + '_ {
        let span = &self.input.audio_span;
        let prompt = self.input.prompt_ids;
        let audio = self.input.encoder_vectors;
        token_blocks(&prompt[..span.start], ready)
            .map(|(pos, ids)| (pos, ids.len(), Chunk::Tokens(ids)))
            .chain(
                audio
                    .chunks(PREFILL_CHUNK * hidden)
                    .enumerate()
                    .map(move |(i, rows)| {
                        (
                            span.start + i * PREFILL_CHUNK,
                            rows.len() / hidden,
                            Chunk::Audio(rows),
                        )
                    }),
            )
            .chain(
                token_blocks(&prompt[span.end..], 0)
                    .map(|(pos, ids)| (span.end + pos, ids.len(), Chunk::Tokens(ids))),
            )
            .map(|(pos, size, chunk)| (pos, chunk, pos + size == prompt.len()))
    }
}

/// The blocks of `ids` without the first `ready` of them.
fn token_blocks(ids: &[u32], ready: usize) -> impl Iterator<Item = (usize, &[u32])> {
    ids.chunks(PREFILL_CHUNK)
        .enumerate()
        .filter_map(move |(i, block)| {
            let start = i * PREFILL_CHUNK;
            let skip = ready.saturating_sub(start);
            (skip < block.len()).then(|| (start + skip, &block[skip..]))
        })
}

/// How many of the `start` rows before the audio are worth keeping for the next
/// prompt. A small last block stays out, because in a longer prompt the same rows
/// would belong to a larger one.
fn rows_to_keep(start: usize) -> usize {
    let last = start % PREFILL_CHUNK;
    if last <= SMALL_BLOCK {
        start - last
    } else {
        start
    }
}

/// How many kept rows a prompt with `ids` before its audio takes over. Enough of a
/// block is left for the kernels that the whole block would run on, so the kept
/// rows never change a result.
fn reusable_rows(kept: &[u32], ids: &[u32]) -> usize {
    let same = kept.iter().zip(ids).take_while(|(a, b)| a == b).count();
    if same == ids.len() {
        return same;
    }
    let block = same - same % PREFILL_CHUNK;
    let end = ids.len().min(block + PREFILL_CHUNK);
    block.max(same.min(end.saturating_sub(SMALL_BLOCK + 1)))
}

fn validate_prompt(
    prompt: &[u32],
    span: Range<usize>,
    cap: usize,
    forced_ids: Option<&[u32]>,
    vocab: usize,
    audio_id: u32,
    max_positions: usize,
) -> Result<usize> {
    ensure!(
        prompt
            .iter()
            .enumerate()
            .all(|(i, &id)| (id as usize) < vocab && (id == audio_id) == span.contains(&i)),
        "ASR prompt has an invalid token or audio placeholder"
    );
    ensure!(cap > 0, "ASR token budget is empty");
    if let Some(forced) = forced_ids {
        ensure!(
            forced.len() < cap && forced.iter().all(|&id| (id as usize) < vocab),
            "ASR teacher ids exceed the vocabulary or generation budget"
        );
    }
    // The rendered prompt includes the template, audio slots and retained hints.
    let total = prompt
        .len()
        .checked_add(cap)
        .context("ASR KV length overflow")?;
    ensure!(
        total <= max_positions,
        "ASR KV length exceeds model context"
    );
    total
        .checked_next_multiple_of(KV_ALIGNMENT)
        .context("ASR KV capacity overflow")
}

fn continuation(
    first: DecodePosition,
    forced_ids: Option<&[u32]>,
    max_new_tokens: usize,
    stop_ids: &[u32],
    mut step: impl FnMut(usize, u32) -> Result<DecodePosition>,
    progress: &mut impl FnMut(DecodeProgress) -> Result<()>,
) -> Result<Vec<DecodePosition>> {
    let mut trace = Vec::with_capacity(forced_ids.map_or(max_new_tokens, |ids| ids.len() + 1));
    trace.push(first);
    progress(DecodeProgress::Decode { positions: 1 })?;
    if let Some(ids) = forced_ids {
        for (i, &id) in ids.iter().enumerate() {
            trace.push(step(i, id)?);
            progress(DecodeProgress::Decode {
                positions: trace.len(),
            })?;
        }
        return Ok(trace);
    }
    let mut prediction = first;
    while !stop_ids.contains(&prediction.top_id) {
        if trace.len() == max_new_tokens {
            return Err(DecodeLimitReached.into());
        }
        prediction = step(trace.len() - 1, prediction.top_id)?;
        trace.push(prediction);
        progress(DecodeProgress::Decode {
            positions: trace.len(),
        })?;
    }
    Ok(trace)
}

fn top_two(logits: &[f32]) -> Result<DecodePosition> {
    let (mut best, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut top_id = 0;
    for (id, &logit) in logits.iter().enumerate() {
        ensure!(logit.is_finite(), "non-finite ASR decoder logit");
        // Ascending ids and strict comparisons keep the lowest id on a tie.
        if logit > best {
            second = best;
            best = logit;
            top_id = id as u32;
        } else if logit > second {
            second = logit;
        }
    }
    let margin = best - second;
    ensure!(margin.is_finite(), "invalid ASR decoder margin");
    Ok(DecodePosition { top_id, margin })
}

#[cfg(test)]
mod tests;
