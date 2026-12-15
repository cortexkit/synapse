//! Qwen3-ASR causal decoder. The speech host supplies rendered ids and the
//! encoder's output; neither text nor audio containers reach the decoder.

use std::ops::Range;

use anyhow::{ensure, Context, Result};

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
mod model;

#[cfg(target_os = "macos")]
pub use metal::{LoadMemory, MetalDecoder};

// Match ASR_BATCH in the native driver. The existing projection kernels share
// weight reads across at most 16 positions, below the 512-position prefill limit.
const PREFILL_CHUNK: usize = 16;
const KV_ALIGNMENT: usize = 1024;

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
        ensure!(
            input
                .prompt_ids
                .iter()
                .enumerate()
                .all(|(i, &id)| { (id as usize) < vocab && (id == audio_id) == span.contains(&i) }),
            "ASR prompt has an invalid token or audio placeholder"
        );
        ensure!(input.max_new_tokens > 0, "ASR token budget is empty");
        if let Some(forced) = input.forced_ids {
            ensure!(
                forced.len() < input.max_new_tokens
                    && forced.iter().all(|&id| (id as usize) < vocab),
                "ASR teacher ids exceed the vocabulary or generation budget"
            );
        }
        // The rendered prompt already contains one placeholder per audio row,
        // the template tokens, and the name hints that survived prompt trimming.
        let total = input
            .prompt_ids
            .len()
            .checked_add(input.max_new_tokens)
            .context("ASR KV length overflow")?;
        ensure!(
            total <= max_positions,
            "ASR KV length exceeds model context"
        );
        let capacity = total
            .checked_next_multiple_of(KV_ALIGNMENT)
            .context("ASR KV capacity overflow")?;
        Ok(Self { input, capacity })
    }

    fn chunks(&self, hidden: usize) -> impl Iterator<Item = (usize, Chunk<'a>, bool)> + '_ {
        let span = &self.input.audio_span;
        let prompt = self.input.prompt_ids;
        let audio = self.input.encoder_vectors;
        prompt[..span.start]
            .chunks(PREFILL_CHUNK)
            .enumerate()
            .map(|(i, ids)| (i * PREFILL_CHUNK, ids.len(), Chunk::Tokens(ids)))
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
                prompt[span.end..]
                    .chunks(PREFILL_CHUNK)
                    .enumerate()
                    .map(|(i, ids)| (span.end + i * PREFILL_CHUNK, ids.len(), Chunk::Tokens(ids))),
            )
            .map(|(pos, size, chunk)| (pos, chunk, pos + size == prompt.len()))
    }
}

fn continuation(
    first: DecodePosition,
    forced_ids: Option<&[u32]>,
    max_new_tokens: usize,
    stop_ids: &[u32],
    mut step: impl FnMut(usize, u32) -> Result<DecodePosition>,
    progress: &mut impl FnMut(DecodeProgress),
) -> Result<Vec<DecodePosition>> {
    let mut trace = vec![first];
    progress(DecodeProgress::Decode { positions: 1 });
    if let Some(ids) = forced_ids {
        for (i, &id) in ids.iter().enumerate() {
            trace.push(step(i, id)?);
            progress(DecodeProgress::Decode {
                positions: trace.len(),
            });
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
        });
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
