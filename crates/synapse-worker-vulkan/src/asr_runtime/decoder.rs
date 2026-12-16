use anyhow::{ensure, Result};
use synapse_parity::vulkan::Buffer;

use super::{
    compute::{Compute, Params},
    encoder::shape,
    memory::{buffer, half_buffer, part, Memory, TABLE_ROWS},
};
use crate::asr::request::{Position, Request, PREFILL_CHUNK, VOCAB};

pub(super) const PREFIX: &str = "thinker.model";
pub(super) const EMBED: &str = "thinker.model.embed_tokens.weight";
pub(super) const LM_HEAD: &str = "thinker.lm_head.weight";
pub(super) const LAYERS: u32 = 28;
pub(super) const WIDTH: u32 = 2048;
pub(super) const FF: u32 = 6144;
pub(super) const HEAD: u32 = 128;
const HEADS: u32 = 16;
const KV_HEADS: u32 = 8;
pub(super) const KV_WIDTH: u32 = KV_HEADS * HEAD;
const EPS: f32 = 1e-6;
const STEP_ROWS: u32 = PREFILL_CHUNK as u32;

pub(super) fn scratch(capacity: u32) -> Vec<Buffer> {
    let mut plan = vec![
        buffer("ids", u64::from(STEP_ROWS) * 4),
        buffer("logits", u64::from(VOCAB) * 4),
        half_buffer("x", STEP_ROWS * WIDTH),
        half_buffer("n", STEP_ROWS * WIDTH),
        half_buffer("q", STEP_ROWS * WIDTH),
        buffer("qr", u64::from(STEP_ROWS * WIDTH) * 4),
        half_buffer("k", STEP_ROWS * KV_WIDTH),
        half_buffer("v", STEP_ROWS * KV_WIDTH),
        buffer("mix", u64::from(STEP_ROWS * WIDTH) * 4),
        half_buffer("y", STEP_ROWS * WIDTH),
        half_buffer("gate", STEP_ROWS * FF),
        half_buffer("up", STEP_ROWS * FF),
        buffer("act", u64::from(STEP_ROWS * FF) * 4),
        buffer("scores", u64::from(STEP_ROWS * HEADS * capacity) * 4),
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
        crate::asr::request::continuation(
            first,
            request,
            |position, id| {
                self.gather(&[id])?;
                self.forward(position as u32, 1)?;
                self.prediction(0)
            },
            progress,
        )
    }

    fn gather(&mut self, ids: &[u32]) -> Result<()> {
        let m = self.mem;
        let mut bytes: Vec<_> = ids.iter().flat_map(|&id| id.to_le_bytes()).collect();
        m.write("ids", 0, &mut bytes)?;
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
                    ..shape(ids.len() as u32, WIDTH, 0)
                },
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
            for (name, output, width) in [
                ("q_proj", "q", WIDTH),
                ("k_proj", "k", KV_WIDTH),
                ("v_proj", "v", KV_WIDTH),
            ] {
                self.linear(
                    &format!("{root}.self_attn.{name}"),
                    shape(rows, width, WIDTH),
                    "n",
                    output,
                )?;
            }
            for (name, source, target, heads, dst, op) in [
                ("q_norm", "q", "qr", HEADS, 0, 3),
                ("k_norm", "k", key.as_str(), KV_HEADS, start * KV_WIDTH, 2),
            ] {
                self.gpu.norm(
                    Params {
                        op,
                        dst,
                        a: EPS.to_bits(),
                        b: start,
                        ..shape(rows * heads, HEAD, heads)
                    },
                    (m, source),
                    (self.half, &format!("{root}.self_attn.{name}.weight")),
                    (m, target),
                    (m, "n"),
                )?;
            }
            self.gpu.ops(
                Params {
                    dst: start * KV_WIDTH,
                    ..shape(rows, KV_WIDTH, 0)
                },
                (m, "v"),
                (m, "v"),
                (m, &value),
                (m, "ids"),
            )?;
            self.gpu.attention(
                Params {
                    op: 3,
                    a: HEADS,
                    b: KV_HEADS,
                    c: start,
                    ..shape(rows, start + rows, HEAD)
                },
                (m, "qr"),
                (m, &key),
                (m, &value),
                (m, "scores"),
                (m, "mix"),
            )?;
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
                shape(rows, FF, WIDTH),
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
            self.gpu.q8_linear(
                Params {
                    dst: start,
                    ..shape(1, TABLE_ROWS.min(VOCAB - start), WIDTH)
                },
                (m, "n"),
                (self.q8, &part(LM_HEAD, start / TABLE_ROWS)),
                (m, "logits"),
                true,
            )?;
        }
        self.gpu.flush()?;
        let mut bytes = vec![0; VOCAB as usize * 4];
        m.read("logits", &mut bytes)?;
        top_two(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes),
        )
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

fn top_two(logits: impl Iterator<Item = f32>) -> Result<Position> {
    let (mut best, mut second) = (f32::NEG_INFINITY, f32::NEG_INFINITY);
    let mut top = 0;
    for (id, value) in logits.enumerate() {
        ensure!(value.is_finite(), "non-finite ASR decoder logit");
        // Strict comparison gives ties to the lowest token id.
        if value > best {
            second = best;
            best = value;
            top = id as u32;
        } else if value > second {
            second = value;
        }
    }
    let margin = best - second;
    ensure!(margin.is_finite(), "invalid ASR decoder margin");
    Ok(Position { id: top, margin })
}
