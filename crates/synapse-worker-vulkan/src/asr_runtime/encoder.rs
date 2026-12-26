use anyhow::Result;
use synapse_parity::vulkan::Buffer;

use super::{
    compute::{Compute, Params},
    memory::{buffer, Memory},
};

pub(super) const TOWER: &str = "thinker.audio_tower";
pub(super) const LAYERS: u32 = 24;
pub(super) const WIDTH: u32 = 1024;
pub(super) const FF: u32 = 4096;
const HEADS: u32 = 16;
const HEAD: u32 = 64;
pub(super) const CHANNELS: u32 = 480;
pub(super) const BINS: u32 = 128;
const CNN_FRAMES: u32 = 100;
const CNN_TOKENS: u32 = 13;
const CHUNKS_PER_WINDOW: usize = 8;
/// The model was trained with attention inside windows of eight seconds. The
/// `qwen-asr` package passes them only to flash attention; its other paths drop
/// them, and then long recordings lose text or repeat themselves.
const ATTENTION_WINDOW: u32 = CNN_TOKENS * CHUNKS_PER_WINDOW as u32;
const NORM_EPS: f32 = 1e-5;

pub(super) fn scratch(output_rows: u32) -> Vec<Buffer> {
    let f32s = |name, count| buffer(name, u64::from(count) * 4);
    vec![
        f32s("mel", CNN_FRAMES * BINS),
        f32s("conv_columns", 25 * 32 * CHANNELS * 9),
        f32s("conv_a", 50 * 64 * CHANNELS),
        f32s("conv_b", 25 * 32 * CHANNELS),
        f32s("conv_flat", CNN_TOKENS * 16 * CHANNELS),
        f32s("conv_hidden", CNN_TOKENS * WIDTH),
        f32s("x", output_rows * WIDTH),
        f32s("n", ATTENTION_WINDOW * WIDTH),
        f32s("q", output_rows * WIDTH),
        f32s("k", output_rows * WIDTH),
        f32s("v", output_rows * WIDTH),
        f32s("mix", ATTENTION_WINDOW * WIDTH),
        f32s("y", ATTENTION_WINDOW * WIDTH),
        f32s("ff1", ATTENTION_WINDOW * FF),
        f32s("act", ATTENTION_WINDOW * FF),
        f32s("scores", ATTENTION_WINDOW * ATTENTION_WINDOW * HEADS),
        f32s("encoded", output_rows * super::decoder::WIDTH),
    ]
}

pub(super) struct Encoder<'a> {
    pub gpu: &'a mut Compute,
    pub weights: &'a Memory,
    pub mem: &'a Memory,
}

impl Encoder<'_> {
    pub fn run(
        &mut self,
        mel: &[f32],
        valid: u32,
        mut progress: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        let padded = valid.min(CNN_FRAMES);
        let mut total = 0;
        for (index, start) in (0..valid).step_by(CNN_FRAMES as usize).enumerate() {
            let frames = (valid - start).min(CNN_FRAMES);
            let lo = (start * BINS) as usize;
            let hi = ((start + frames) * BINS) as usize;
            let mut bytes = vec![0; (BINS * padded * 4) as usize];
            for (value, dst) in mel[lo..hi].iter().zip(bytes.as_chunks_mut::<4>().0) {
                *dst = value.to_le_bytes();
            }
            self.mem.write("mel", 0, &mut bytes)?;
            self.convolution(padded, frames.div_ceil(8), total)?;
            // Retire one convolution chunk before reusing its mel upload
            // and before the next long device dispatch on Windows.
            self.gpu.flush()?;
            total += frames.div_ceil(8);
            if (index + 1).is_multiple_of(CHUNKS_PER_WINDOW) || start + frames == valid {
                progress()?;
            }
        }
        for layer in 0..LAYERS {
            self.layer(layer, total)?;
            progress()?;
        }
        for start in (0..total).step_by(ATTENTION_WINDOW as usize) {
            let rows = ATTENTION_WINDOW.min(total - start);
            self.layer_norm(&format!("{TOWER}.ln_post"), rows, start * WIDTH, "x", "n")?;
            self.linear(
                &format!("{TOWER}.proj1"),
                shape(rows, WIDTH, WIDTH),
                "n",
                "y",
                true,
                false,
            )?;
            self.element(
                Params {
                    op: 2,
                    rows,
                    cols: WIDTH,
                    ..Params::default()
                },
                "y",
                "y",
                "act",
            )?;
            self.linear(
                &format!("{TOWER}.proj2"),
                Params {
                    dst: start * super::decoder::WIDTH,
                    ..shape(rows, super::decoder::WIDTH, WIDTH)
                },
                "act",
                "encoded",
                true,
                false,
            )?;
            self.gpu.flush()?;
        }
        progress()?;
        Ok(())
    }

    fn convolution(&mut self, padded: u32, valid_rows: u32, offset: u32) -> Result<()> {
        let mut time = padded;
        let mut freq = BINS;
        let mut channels = 1;
        let mut from = "mel";
        for (stage, to) in ["conv_a", "conv_b", "conv_a"].into_iter().enumerate() {
            let t_out = time.div_ceil(2);
            let f_out = freq.div_ceil(2);
            let rows = t_out * f_out;
            let inner = channels * 9;
            self.element(
                Params {
                    op: 5,
                    a: f_out,
                    b: freq,
                    c: time,
                    inner: channels,
                    ..shape(rows, inner, 0)
                },
                from,
                from,
                "conv_columns",
            )?;
            self.linear(
                &format!("{TOWER}.conv2d{}", stage + 1),
                shape(rows, CHANNELS, inner),
                "conv_columns",
                to,
                true,
                true,
            )?;
            (from, time, freq, channels) = (to, t_out, f_out, CHANNELS);
        }
        let conv_width = channels * freq;
        self.element(
            Params {
                op: 6,
                a: freq,
                b: channels,
                ..shape(valid_rows, conv_width, 0)
            },
            from,
            from,
            "conv_flat",
        )?;
        self.linear(
            &format!("{TOWER}.conv_out"),
            shape(valid_rows, WIDTH, conv_width),
            "conv_flat",
            "conv_hidden",
            false,
            false,
        )?;
        self.element(
            Params {
                op: 4,
                dst: offset * WIDTH,
                ..shape(valid_rows, WIDTH, 0)
            },
            "conv_hidden",
            "conv_hidden",
            "x",
        )
    }

    fn layer(&mut self, layer: u32, total: u32) -> Result<()> {
        let root = format!("{TOWER}.layers.{layer}");
        for start in (0..total).step_by(ATTENTION_WINDOW as usize) {
            let rows = ATTENTION_WINDOW.min(total - start);
            self.layer_norm(
                &format!("{root}.self_attn_layer_norm"),
                rows,
                start * WIDTH,
                "x",
                "n",
            )?;
            for (name, output) in [("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")] {
                self.linear(
                    &format!("{root}.self_attn.{name}"),
                    Params {
                        dst: start * WIDTH,
                        ..shape(rows, WIDTH, WIDTH)
                    },
                    "n",
                    output,
                    true,
                    false,
                )?;
            }
            self.gpu.flush()?;
        }
        let m = self.mem;
        // Every row in a window sees the whole window, and nothing outside it.
        for start in (0..total).step_by(ATTENTION_WINDOW as usize) {
            let rows = ATTENTION_WINDOW.min(total - start);
            let offset = start * WIDTH;
            self.gpu.encoder_attention(
                Params {
                    a: HEADS,
                    b: HEADS,
                    src: offset,
                    ..shape(rows, rows, HEAD)
                }
                .encoder_f32(),
                (m, "q"),
                (m, "k"),
                (m, "v"),
                (m, "scores"),
                (m, "mix"),
            )?;
            self.linear(
                &format!("{root}.self_attn.out_proj"),
                shape(rows, WIDTH, WIDTH),
                "mix",
                "y",
                true,
                false,
            )?;
            self.element(
                Params {
                    op: 1,
                    src: offset,
                    dst: offset,
                    ..shape(rows, WIDTH, 0)
                },
                "x",
                "y",
                "x",
            )?;
            self.layer_norm(&format!("{root}.final_layer_norm"), rows, offset, "x", "n")?;
            self.linear(
                &format!("{root}.fc1"),
                shape(rows, FF, WIDTH),
                "n",
                "ff1",
                true,
                false,
            )?;
            self.element(
                Params {
                    op: 2,
                    ..shape(rows, FF, 0)
                },
                "ff1",
                "ff1",
                "act",
            )?;
            self.linear(
                &format!("{root}.fc2"),
                shape(rows, WIDTH, FF),
                "act",
                "y",
                true,
                false,
            )?;
            self.element(
                Params {
                    op: 1,
                    src: offset,
                    dst: offset,
                    ..shape(rows, WIDTH, 0)
                },
                "x",
                "y",
                "x",
            )?;
            self.gpu.flush()?;
        }
        Ok(())
    }

    fn layer_norm(
        &mut self,
        name: &str,
        rows: u32,
        src: u32,
        input: &str,
        output: &str,
    ) -> Result<()> {
        self.gpu.norm(
            Params {
                src,
                a: NORM_EPS.to_bits(),
                ..shape(rows, WIDTH, 0)
            }
            .encoder_f32(),
            (self.mem, input),
            (self.weights, &format!("{name}.weight")),
            (self.mem, output),
            (self.weights, &format!("{name}.bias")),
        )
    }

    fn linear(
        &mut self,
        name: &str,
        p: Params,
        input: &str,
        output: &str,
        bias: bool,
        gelu: bool,
    ) -> Result<()> {
        self.gpu.half_linear(
            p.encoder_f32(),
            (self.mem, input),
            (self.weights, &format!("{name}.weight")),
            (self.mem, output),
            bias.then_some((self.weights, format!("{name}.bias").as_str())),
            gelu,
        )
    }

    fn element(&mut self, p: Params, input: &str, other: &str, output: &str) -> Result<()> {
        self.gpu.ops(
            p.encoder_f32(),
            (self.mem, input),
            (self.mem, other),
            (self.mem, output),
            (self.mem, input),
        )
    }
}

pub(super) fn shape(rows: u32, cols: u32, inner: u32) -> Params {
    Params {
        rows,
        cols,
        inner,
        ..Params::default()
    }
}

#[cfg(test)]
#[path = "encoder_tests.rs"]
mod tests;
