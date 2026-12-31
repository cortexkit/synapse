//! ModernBERT: every token looks at the tokens around it, in some layers at all of
//! them, and the text's vector is the mean over its tokens.

use std::path::Path;

use anyhow::{ensure, Result};

use crate::gguf::{Gguf, Tensor};
use crate::matrix::{gelu, multiply, normalize, softmax, Packed, COLUMNS};

/// So many tokens are calculated at a time, which keeps the numbers of one step in
/// the processor's cache and the memory for a long text small.
const BLOCK: usize = 48;

/// A model with its weights ready for calculation. The table of its word pieces,
/// most of the file, stays there and is read where a text needs it.
#[derive(Debug)]
pub struct Encoder {
    file: Gguf,
    words: Tensor,
    word_norm: Vec<f32>,
    layers: Vec<Layer>,
    last_norm: Vec<f32>,
    width: usize,
    heads: usize,
    inner: usize,
    max_tokens: usize,
    epsilon: f32,
    rope_base: f32,
    /// How far a token looks to each side in the layers that don't see everything.
    reach: usize,
    level: Level,
}

#[derive(Debug)]
struct Layer {
    /// The first layer has none: its input was normalized just before.
    attention_norm: Option<Vec<f32>>,
    queries_keys_values: Packed,
    attention_out: Packed,
    feed_norm: Vec<f32>,
    feed_in: Packed,
    feed_out: Packed,
    sees_everything: bool,
}

/// Which instructions the calculation uses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Level {
    /// What every processor of this kind has.
    Base,
    /// AVX2 and FMA, in x86-64 processors since about 2013. AVX-512 brought nothing more.
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

impl Level {
    fn of_this_computer() -> Self {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return Self::Avx2;
        }
        Self::Base
    }
}

impl Encoder {
    /// Loads a GGUF file with 32-bit or 8-bit (Q8_0) weights.
    pub fn load(path: &Path) -> Result<Self> {
        let file = Gguf::open(path)?;
        let number = |name: &str| file.number(&format!("modern-bert.{name}"));
        let count = |name: &str| number(name).map(|value| value as usize);
        let width = count("embedding_length")?;
        let heads = count("attention.head_count")?;
        let inner = count("feed_forward_length")?;
        let all_see_every = count("attention.sliding_window_pattern")?;
        let rope_base = number("rope.freq_base")?;
        ensure!(
            heads > 0 && width.is_multiple_of(heads) && (width / heads).is_multiple_of(2 * COLUMNS),
            "{heads} attention heads for {width} numbers"
        );
        ensure!(
            width.is_multiple_of(COLUMNS) && inner > 0 && all_see_every > 0,
            "a model of this shape isn't supported"
        );
        ensure!(
            rope_base == number("rope.freq_base_swa")?,
            "two different bases for the positions aren't supported"
        );
        ensure!(
            number("pooling_type")? == 1.0,
            "only the mean over all tokens is supported"
        );

        let read = |name: &str, rows: usize, width: usize| {
            file.tensor(name, rows, width)
                .map(|tensor| file.read(tensor))
        };
        let pack = |name: &str, outputs: usize, inputs: usize| {
            read(name, outputs, inputs).map(|weights| Packed::new(&weights, outputs, inputs))
        };
        let layers = (0..count("block_count")?)
            .map(|index| {
                let name = |part: &str| format!("blk.{index}.{part}.weight");
                Ok(Layer {
                    attention_norm: (index > 0)
                        .then(|| read(&name("attn_norm"), 1, width))
                        .transpose()?,
                    queries_keys_values: pack(&name("attn_qkv"), 3 * width, width)?,
                    attention_out: pack(&name("attn_output"), width, width)?,
                    feed_norm: read(&name("ffn_norm"), 1, width)?,
                    feed_in: pack(&name("ffn_up"), 2 * inner, width)?,
                    feed_out: pack(&name("ffn_down"), width, inner)?,
                    sees_everything: index % all_see_every == 0,
                })
            })
            .collect::<Result<_>>()?;

        Ok(Self {
            words: file.tensor("token_embd.weight", count("vocab_size")?, width)?,
            word_norm: read("token_embd_norm.weight", 1, width)?,
            last_norm: read("output_norm.weight", 1, width)?,
            layers,
            width,
            heads,
            inner,
            max_tokens: count("context_length")?,
            epsilon: number("attention.layer_norm_epsilon")? as f32,
            rope_base: rope_base as f32,
            reach: count("attention.sliding_window")? / 2,
            level: Level::of_this_computer(),
            file,
        })
    }

    /// How many numbers a text gets.
    pub fn dimensions(&self) -> usize {
        self.width
    }

    /// The vector of a text, of length 1. `go_on` is asked before each layer; when it
    /// says no, the calculation ends without a result. A layer takes a few
    /// milliseconds for a short text and about a second for the longest.
    pub fn embed(
        &self,
        tokens: &[u32],
        go_on: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        self.embed_at(self.level, tokens, go_on)
    }

    pub(crate) fn embed_at(
        &self,
        level: Level,
        tokens: &[u32],
        go_on: &mut dyn FnMut() -> bool,
    ) -> Result<Option<Vec<f32>>> {
        ensure!(!tokens.is_empty(), "a text without tokens");
        ensure!(
            tokens.len() <= self.max_tokens,
            "a text of {} tokens, the model takes {}",
            tokens.len(),
            self.max_tokens
        );
        ensure!(
            tokens
                .iter()
                .all(|&token| (token as usize) < self.words.rows),
            "a token that the model doesn't know"
        );
        Ok(match level {
            // SAFETY: this level is only chosen after the processor was asked for both.
            #[cfg(target_arch = "x86_64")]
            Level::Avx2 => unsafe { self.calculate_avx2(tokens, go_on) },
            // Every arm64 processor multiplies and adds in one instruction.
            Level::Base if cfg!(target_arch = "aarch64") => {
                self.calculate::<6, true>(tokens, go_on)
            }
            Level::Base => self.calculate::<3, false>(tokens, go_on),
        })
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn calculate_avx2(&self, tokens: &[u32], go_on: &mut dyn FnMut() -> bool) -> Option<Vec<f32>> {
        self.calculate::<6, true>(tokens, go_on)
    }

    #[inline(always)]
    fn calculate<const ROWS: usize, const FMA: bool>(
        &self,
        tokens: &[u32],
        go_on: &mut dyn FnMut() -> bool,
    ) -> Option<Vec<f32>> {
        let width = self.width;
        let mut room = Room::new(self, tokens.len());
        for (row, &token) in room.input.chunks_exact_mut(width).zip(tokens) {
            self.file.read_row(self.words, token as usize, row);
        }
        let mut state = vec![0.0; tokens.len() * width];
        normalize::<FMA>(&room.input, &self.word_norm, self.epsilon, &mut state);

        for layer in &self.layers {
            if !go_on() {
                return None;
            }
            self.attend::<ROWS, FMA>(layer, &mut state, &mut room);
            self.feed_forward::<ROWS, FMA>(layer, &mut state, &mut room);
        }

        normalize::<FMA>(&state, &self.last_norm, self.epsilon, &mut room.input);
        let mut vector = vec![0.0; width];
        for row in room.input.chunks_exact(width) {
            add(&mut vector, row);
        }
        let length = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        for value in &mut vector {
            *value /= length;
        }
        Some(vector)
    }

    #[inline(always)]
    fn attend<const ROWS: usize, const FMA: bool>(
        &self,
        layer: &Layer,
        state: &mut [f32],
        room: &mut Room,
    ) {
        let width = self.width;
        let tokens = state.len() / width;
        let input = match &layer.attention_norm {
            Some(weights) => {
                normalize::<FMA>(state, weights, self.epsilon, &mut room.input);
                &room.input
            }
            None => &*state,
        };
        multiply::<ROWS, FMA>(
            input,
            width,
            tokens,
            &layer.queries_keys_values,
            &mut room.projected,
            3 * width,
        );
        for head in 0..self.heads {
            self.attend_with_head::<ROWS, FMA>(layer, head, tokens, room);
        }
        multiply::<ROWS, FMA>(
            &room.gathered,
            width,
            tokens,
            &layer.attention_out,
            &mut room.input,
            width,
        );
        add(state, &room.input);
    }

    #[inline(always)]
    fn attend_with_head<const ROWS: usize, const FMA: bool>(
        &self,
        layer: &Layer,
        head: usize,
        tokens: usize,
        room: &mut Room,
    ) {
        let width = self.width;
        let size = width / self.heads;
        // One token's queries, keys and values for all heads lie side by side.
        let stride = 3 * width;
        let query = head * size;
        let key = width + head * size;
        let value = 2 * width + head * size;
        for (row, position) in room
            .projected
            .chunks_exact_mut(stride)
            .zip(room.positions.chunks_exact(size))
        {
            turn(&mut row[query..query + size], position);
            turn(&mut row[key..key + size], position);
        }

        let scale = 1.0 / (size as f32).sqrt();
        for first in (0..tokens).step_by(BLOCK) {
            let rows = BLOCK.min(tokens - first);
            // The tokens that at least one token of this block looks at.
            let (from, to) = if layer.sees_everything {
                (0, tokens)
            } else {
                (
                    first.saturating_sub(self.reach),
                    (first + rows + self.reach).min(tokens),
                )
            };
            let seen = to - from;
            if !layer.sees_everything || first == 0 {
                let projected = &room.projected;
                room.keys.fill(seen, size, |token, column| {
                    projected[(from + token) * stride + key + column]
                });
                room.values.fill(size, seen, |column, token| {
                    projected[(from + token) * stride + value + column]
                });
            }
            multiply::<ROWS, FMA>(
                &room.projected[first * stride + query..],
                stride,
                rows,
                &room.keys,
                &mut room.shares,
                seen,
            );
            for (row, shares) in room.shares[..rows * seen]
                .chunks_exact_mut(seen)
                .enumerate()
            {
                let (start, end) = if layer.sees_everything {
                    (0, seen)
                } else {
                    let token = first + row;
                    (
                        token.saturating_sub(self.reach) - from,
                        (token + self.reach + 1).min(to) - from,
                    )
                };
                shares[..start].fill(0.0);
                shares[end..].fill(0.0);
                let shares = &mut shares[start..end];
                for share in shares.iter_mut() {
                    *share *= scale;
                }
                softmax::<FMA>(shares);
            }
            multiply::<ROWS, FMA>(
                &room.shares,
                seen,
                rows,
                &room.values,
                &mut room.gathered[first * width + query..],
                width,
            );
        }
    }

    #[inline(always)]
    fn feed_forward<const ROWS: usize, const FMA: bool>(
        &self,
        layer: &Layer,
        state: &mut [f32],
        room: &mut Room,
    ) {
        let (width, inner) = (self.width, self.inner);
        for state in state.chunks_mut(BLOCK * width) {
            let rows = state.len() / width;
            let input = &mut room.input[..state.len()];
            normalize::<FMA>(state, &layer.feed_norm, self.epsilon, input);
            multiply::<ROWS, FMA>(
                input,
                width,
                rows,
                &layer.feed_in,
                &mut room.wide,
                2 * inner,
            );
            for (row, out) in room
                .wide
                .chunks_exact(2 * inner)
                .zip(room.gated.chunks_exact_mut(inner))
                .take(rows)
            {
                let (values, gates) = row.split_at(inner);
                for ((out, &value), gate) in out.iter_mut().zip(values).zip(gates) {
                    *out = gelu::<FMA>(value) * gate;
                }
            }
            multiply::<ROWS, FMA>(&room.gated, inner, rows, &layer.feed_out, input, width);
            add(state, input);
        }
    }
}

#[inline(always)]
fn add(to: &mut [f32], from: &[f32]) {
    for (to, from) in to.iter_mut().zip(from) {
        *to += from;
    }
}

/// Turns each pair of numbers, one from each half, by the angle that belongs to the
/// token's position. This is how a query and a key know how far apart they are.
#[inline(always)]
fn turn(values: &mut [f32], position: &[f32]) {
    let half = values.len() / 2;
    let (left, right) = values.split_at_mut(half);
    let (cosines, sines) = position.split_at(half);
    for (((left, right), cosine), sine) in left.iter_mut().zip(right).zip(cosines).zip(sines) {
        let (a, b) = (*left, *right);
        *left = a * cosine - b * sine;
        *right = b * cosine + a * sine;
    }
}

/// Memory for the numbers in between, taken once per text.
struct Room {
    /// For each position, the cosines of its angles and then their sines.
    positions: Vec<f32>,
    /// The normalized input of a step, and afterwards the step's result.
    input: Vec<f32>,
    /// Queries, keys and values of all heads.
    projected: Vec<f32>,
    keys: Packed,
    values: Packed,
    /// How much each token of a block takes from each token that it sees.
    shares: Vec<f32>,
    gathered: Vec<f32>,
    wide: Vec<f32>,
    gated: Vec<f32>,
}

impl Room {
    fn new(model: &Encoder, tokens: usize) -> Self {
        let width = model.width;
        let half = width / model.heads / 2;
        let frequencies: Vec<f32> = (0..half)
            .map(|index| 1.0 / model.rope_base.powf(index as f32 / half as f32))
            .collect();
        let positions = (0..tokens)
            .flat_map(|token| {
                let angles = || frequencies.iter().map(move |f| token as f32 * f);
                angles().map(f32::cos).chain(angles().map(f32::sin))
            })
            .collect();
        Self {
            positions,
            input: vec![0.0; tokens * width],
            projected: vec![0.0; tokens * 3 * width],
            keys: Packed::default(),
            values: Packed::default(),
            shares: vec![0.0; BLOCK * tokens],
            gathered: vec![0.0; tokens * width],
            wide: vec![0.0; BLOCK * 2 * model.inner],
            gated: vec![0.0; BLOCK * model.inner],
        }
    }
}
