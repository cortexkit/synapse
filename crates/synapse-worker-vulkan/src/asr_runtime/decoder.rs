use anyhow::{ensure, Result};
use synapse_parity::vulkan::Buffer;

use super::{
    compute::{Compute, Params, TOP_TWO_GROUP},
    encoder::shape,
    memory::{buffer, f32_buffer, half_buffer, part, Memory, TABLE_ROWS},
};
use crate::asr::request::{Position, Request, PREFILL_CHUNK, VOCAB};

pub(super) const PREFIX: &str = "thinker.model";
pub(super) const EMBED: &str = "thinker.model.embed_tokens.weight";
pub(super) const LM_HEAD: &str = "thinker.lm_head.weight";
pub(super) const LAYERS: u32 = 28;
pub(super) const WIDTH: u32 = 2048;
pub(super) const FF: u32 = 6144;
pub(super) const HEAD: u32 = 128;
pub(super) const HEADS: u32 = 16;
pub(super) const KV_HEADS: u32 = 8;
pub(super) const KV_WIDTH: u32 = KV_HEADS * HEAD;
const EPS: f32 = 1e-6;
const STEP_ROWS: u32 = PREFILL_CHUNK as u32;
/// Keep both in sync with asr_attention.glsl.
pub(super) const SPLIT_KEYS: u32 = 128;
const PARTIAL_VEC4S: u32 = HEAD / 4 + 1;
/// Query rows that share the buffer of partial attention results. At the longest
/// prompt that buffer is the largest of the decoder after the KV cache.
const ATTENTION_ROWS: u32 = 32;

/// Bytes for the partial attention results of `rows` queries over `keys` keys.
pub(super) fn partials_bytes(rows: u32, keys: u32) -> u64 {
    u64::from(rows * HEADS * keys.div_ceil(SPLIT_KEYS) * PARTIAL_VEC4S) * 16
}

/// Bytes for the best two logits of every group that asr_top_two.comp reduces.
pub(super) fn candidates_bytes(vocab: u32) -> u64 {
    u64::from(vocab.div_ceil(TOP_TWO_GROUP)) * 16
}

pub(super) fn scratch(capacity: u32) -> Vec<Buffer> {
    let mut plan = vec![
        buffer("ids", u64::from(STEP_ROWS) * 4),
        f32_buffer("logits", VOCAB),
        buffer("candidates", candidates_bytes(VOCAB)),
        buffer("top", 16),
        half_buffer("x", STEP_ROWS * WIDTH),
        half_buffer("n", STEP_ROWS * WIDTH),
        half_buffer("q", STEP_ROWS * WIDTH),
        f32_buffer("qr", STEP_ROWS * WIDTH),
        half_buffer("k", STEP_ROWS * KV_WIDTH),
        f32_buffer("mix", STEP_ROWS * WIDTH),
        half_buffer("y", STEP_ROWS * WIDTH),
        half_buffer("gate", STEP_ROWS * FF),
        half_buffer("up", STEP_ROWS * FF),
        f32_buffer("act", STEP_ROWS * FF),
        buffer("partials", partials_bytes(ATTENTION_ROWS, capacity)),
    ];
    for layer in 0..LAYERS {
        plan.push(half_buffer(part("cache_k", layer), capacity * KV_WIDTH));
        plan.push(half_buffer(part("cache_v", layer), capacity * KV_WIDTH));
    }
    plan
}

pub(super) struct Decoder<'a> {
    pub gpu: &'a mut Compute,
    pub mem: &'a Memory,
    pub half: &'a Memory,
    pub q8: &'a Memory,
    pub encoder: &'a Memory,
}

impl Decoder<'_> {
    pub fn run(
        &mut self,
        request: &Request<'_>,
        progress: &mut impl FnMut() -> Result<()>,
    ) -> Result<Vec<Position>> {
        for (positions, is_audio) in request.chunks() {
            let rows = positions.len() as u32;
            let start = positions.start as u32;
            if is_audio {
                self.gpu.insert_encoder_span(
                    Params {
                        src: (start - request.audio.start as u32) * WIDTH,
                        ..shape(rows, WIDTH, 0)
                    },
                    (self.encoder, "encoded"),
                    (self.mem, "x"),
                )?;
            } else {
                self.gather(&request.prompt[positions])?;
            }
            self.forward(start, rows)?;
            self.gpu.flush()?;
            progress()?;
        }
        let last_chunk_rows = request
            .chunks()
            .last()
            .expect("validated prompt is nonempty")
            .0
            .len() as u32;
        let first = self.prediction(last_chunk_rows - 1)?;
        self.gpu.finish_phase("prefill", request.prompt.len());
        let positions = crate::asr::request::continuation(
            first,
            request,
            |position, id| {
                self.gather(&[id])?;
                self.forward(position as u32, 1)?;
                self.prediction(0)
            },
            progress,
        )?;
        self.gpu.finish_phase("decode", positions.len() - 1);
        Ok(positions)
    }

    fn gather(&mut self, ids: &[u32]) -> Result<()> {
        let m = self.mem;
        // A single id travels in the push constants, which saves every decoded
        // token an upload that the CPU would have to wait for.
        if ids.len() > 1 {
            let mut bytes: Vec<_> = ids.iter().flat_map(|&id| id.to_le_bytes()).collect();
            m.write("ids", 0, &mut bytes)?;
        }
        let mut shards = 0u32;
        for &id in ids {
            shards |= 1 << (id / TABLE_ROWS);
        }
        while shards != 0 {
            let shard = shards.trailing_zeros();
            shards &= shards - 1;
            let start = shard * TABLE_ROWS;
            let rows = TABLE_ROWS.min(VOCAB - start);
            self.gpu.ops(
                Params {
                    op: 7,
                    a: start,
                    b: rows,
                    c: ids[0],
                    ..shape(ids.len() as u32, WIDTH, 0)
                }
                .alongside(),
                (self.half, &part(EMBED, shard)),
                (m, "x"),
                (m, "x"),
                (m, "ids"),
            )?;
        }
        Ok(())
    }

    fn forward(&mut self, start: u32, rows: u32) -> Result<()> {
        let m = self.mem;
        for layer in 0..LAYERS {
            let root = format!("{PREFIX}.layers.{layer}");
            let key = part("cache_k", layer);
            let value = part("cache_v", layer);
            self.norm(&format!("{root}.input_layernorm"), rows, 0, "x", "n")?;
            let kv_shape = shape(rows, KV_WIDTH, WIDTH).alongside();
            for (name, output, p) in [
                ("q_proj", "q", shape(rows, WIDTH, WIDTH)),
                ("k_proj", "k", kv_shape),
                (
                    "v_proj",
                    value.as_str(),
                    Params {
                        dst: start * KV_WIDTH,
                        ..kv_shape
                    },
                ),
            ] {
                self.linear(&format!("{root}.self_attn.{name}"), p, "n", output)?;
            }
            for (name, source, target, dst, p) in [
                (
                    "q_norm",
                    "q",
                    "qr",
                    0,
                    Params {
                        op: 3,
                        ..shape(rows * HEADS, HEAD, HEADS)
                    },
                ),
                (
                    "k_norm",
                    "k",
                    key.as_str(),
                    start * KV_WIDTH,
                    Params {
                        op: 2,
                        ..shape(rows * KV_HEADS, HEAD, KV_HEADS)
                    }
                    .alongside(),
                ),
            ] {
                self.gpu.norm(
                    Params {
                        dst,
                        a: EPS.to_bits(),
                        b: start,
                        ..p
                    },
                    (m, source),
                    (self.half, &format!("{root}.self_attn.{name}.weight")),
                    (m, target),
                    (m, "n"),
                )?;
            }
            for first in (0..rows).step_by(ATTENTION_ROWS as usize) {
                self.gpu.decoder_attention(
                    [first, ATTENTION_ROWS.min(rows - first), start + first],
                    (m, "qr"),
                    [(m, &key), (m, &value)],
                    (m, "partials"),
                    (m, "mix"),
                )?;
            }
            self.linear(
                &format!("{root}.self_attn.o_proj"),
                shape(rows, WIDTH, WIDTH).f32_input(),
                "mix",
                "y",
            )?;
            self.element(1, shape(rows, WIDTH, 0), "x", "y", "x")?;
            self.norm(
                &format!("{root}.post_attention_layernorm"),
                rows,
                0,
                "x",
                "n",
            )?;
            self.linear(
                &format!("{root}.mlp.gate_proj"),
                shape(rows, FF, WIDTH),
                "n",
                "gate",
            )?;
            self.linear(
                &format!("{root}.mlp.up_proj"),
                shape(rows, FF, WIDTH).alongside(),
                "n",
                "up",
            )?;
            self.element(3, shape(rows, FF, 0), "gate", "up", "act")?;
            self.linear(
                &format!("{root}.mlp.down_proj"),
                shape(rows, WIDTH, FF).f32_input(),
                "act",
                "y",
            )?;
            self.element(1, shape(rows, WIDTH, 0), "x", "y", "x")?;
        }
        Ok(())
    }

    fn prediction(&mut self, last_row: u32) -> Result<Position> {
        let m = self.mem;
        self.norm(&format!("{PREFIX}.norm"), 1, last_row * WIDTH, "x", "n")?;
        for start in (0..VOCAB).step_by(TABLE_ROWS as usize) {
            let p = Params {
                dst: start,
                ..shape(1, TABLE_ROWS.min(VOCAB - start), WIDTH)
            };
            self.gpu.q8_linear(
                // The parts write separate ranges of the logits.
                if start == 0 { p } else { p.alongside() },
                (m, "n"),
                (self.q8, &part(LM_HEAD, start / TABLE_ROWS)),
                (m, "logits"),
                true,
            )?;
        }
        self.gpu
            .top_two(VOCAB, (m, "logits"), (m, "candidates"), (m, "top"))?;
        self.gpu.flush()?;
        let mut top = [0; 16];
        m.read("top", &mut top)?;
        position(top)
    }

    fn linear(&mut self, name: &str, p: Params, input: &str, output: &str) -> Result<()> {
        self.gpu.q8_linear(
            p,
            (self.mem, input),
            (self.q8, &format!("{name}.weight")),
            (self.mem, output),
            false,
        )
    }

    fn norm(&mut self, name: &str, rows: u32, src: u32, input: &str, output: &str) -> Result<()> {
        self.gpu.norm(
            Params {
                op: 1,
                src,
                a: EPS.to_bits(),
                ..shape(rows, WIDTH, 0)
            },
            (self.mem, input),
            (self.half, &format!("{name}.weight")),
            (self.mem, output),
            (self.mem, input),
        )
    }

    fn element(
        &mut self,
        op: u32,
        mut p: Params,
        input: &str,
        other: &str,
        output: &str,
    ) -> Result<()> {
        p.op = op;
        self.gpu.ops(
            p,
            (self.mem, input),
            (self.mem, other),
            (self.mem, output),
            (self.mem, "ids"),
        )
    }
}

/// Decodes the result of asr_top_two.comp.
pub(super) fn position(top: [u8; 16]) -> Result<Position> {
    let [id, best, second, non_finite] =
        std::array::from_fn(|i| u32::from_le_bytes(top.as_chunks::<4>().0[i]));
    ensure!(non_finite == 0, "non-finite ASR decoder logit");
    let margin = f32::from_bits(best) - f32::from_bits(second);
    ensure!(margin.is_finite(), "invalid ASR decoder margin");
    Ok(Position { id, margin })
}
