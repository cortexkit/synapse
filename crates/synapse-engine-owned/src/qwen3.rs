//! Qwen3-Embedding-0.6B model graph for the owned runtime.
//!
//! The CPU path intentionally keeps pointwise operations in Rust and delegates
//! every dense/attention product to `KernelProvider`. Metal providers may take
//! the whole decoder stack through the Qwen3-specific block hook.

use std::any::Any;
use std::ffi::c_void;
use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use serde::Deserialize;

use super::{
    normalize_l2, resolve_model_root, safetensor_files, BLayout, BatchShape, BlockBackend,
    BlockForwardRequest, Checkpoint, KernelProvider, MappedTensor, MetalExecutionConfig,
    ModelFamily, Precision, Tensor, TokenStates,
};

/// One padded forward pass: hidden states, attention mask, padded batch and
/// sequence length, and the number of real (unpadded) rows.
type ForwardIds = (TokenStates, Vec<u8>, usize, usize, usize);

#[derive(Debug, Deserialize)]
struct Config {
    hidden_size: usize,
    intermediate_size: usize,
    num_attention_heads: usize,
    num_hidden_layers: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rms_norm_eps: f32,
    rope_theta: f32,
    vocab_size: usize,
    eos_token_id: Option<u32>,
}

pub(crate) struct Model {
    config: Config,
    eos_token_id: u32,
    /// The token table. The CPU looks up a few rows per request, so it stays in
    /// the mapped file: at f32 it would take hundreds of megabytes of memory.
    embeddings: MappedTensor,
    pub(crate) layers: Vec<Layer>,
    final_norm: RmsNorm,
    readout: Option<(Vec<f32>, Vec<f32>)>,
    pad_token_id: u32,
}

pub(crate) struct Layer {
    pub(crate) input_norm: RmsNorm,
    pub(crate) post_attention_norm: RmsNorm,
    pub(crate) q_proj: Weight,
    pub(crate) q_norm: RmsNorm,
    pub(crate) k_proj: Weight,
    pub(crate) k_norm: RmsNorm,
    pub(crate) v_proj: Weight,
    pub(crate) o_proj: Weight,
    pub(crate) gate_proj: Weight,
    pub(crate) up_proj: Weight,
    pub(crate) down_proj: Weight,
}

pub(crate) struct Weight {
    pub(crate) tensor: Tensor,
}

pub(crate) struct RmsNorm {
    pub(crate) weight: Tensor,
    pub(crate) eps: f32,
}

impl Layer {
    fn weights_mut(&mut self) -> [&mut Tensor; 11] {
        [
            &mut self.input_norm.weight,
            &mut self.post_attention_norm.weight,
            &mut self.q_proj.tensor,
            &mut self.q_norm.weight,
            &mut self.k_proj.tensor,
            &mut self.k_norm.weight,
            &mut self.v_proj.tensor,
            &mut self.o_proj.tensor,
            &mut self.gate_proj.tensor,
            &mut self.up_proj.tensor,
            &mut self.down_proj.tensor,
        ]
    }
}

/// The weights of one layer as the MPSGraph bridge reads them: addresses in
/// host memory, or the handles that the bridge returned for its own copies.
#[repr(C)]
struct LayerParams {
    input_norm: *const c_void,
    post_attention_norm: *const c_void,
    q_weight: *const c_void,
    q_norm: *const c_void,
    k_weight: *const c_void,
    k_norm: *const c_void,
    v_weight: *const c_void,
    o_weight: *const c_void,
    gate_weight: *const c_void,
    up_weight: *const c_void,
    down_weight: *const c_void,
}

impl LayerParams {
    fn from_layer(
        layer: &Layer,
        pointer: impl Fn(&Tensor) -> Result<*const c_void>,
    ) -> Result<Self> {
        Ok(Self {
            input_norm: pointer(&layer.input_norm.weight)?,
            post_attention_norm: pointer(&layer.post_attention_norm.weight)?,
            q_weight: pointer(&layer.q_proj.tensor)?,
            q_norm: pointer(&layer.q_norm.weight)?,
            k_weight: pointer(&layer.k_proj.tensor)?,
            k_norm: pointer(&layer.k_norm.weight)?,
            v_weight: pointer(&layer.v_proj.tensor)?,
            o_weight: pointer(&layer.o_proj.tensor)?,
            gate_weight: pointer(&layer.gate_proj.tensor)?,
            up_weight: pointer(&layer.up_proj.tensor)?,
            down_weight: pointer(&layer.down_proj.tensor)?,
        })
    }
}

struct ResidentWeights {
    layers: Vec<LayerParams>,
    final_norm: *const c_void,
}

/// Hand every weight to `upload`, which copies it, and return the handles.
/// Each converted weight is dropped before the next one is read.
fn upload_weights(
    layers: &[Layer],
    final_norm: &RmsNorm,
    upload: impl Fn(&[u16]) -> Result<*const c_void>,
) -> Result<ResidentWeights> {
    let upload = |weight: &Tensor| upload(&weight.source()?.f16_bits());
    Ok(ResidentWeights {
        layers: layers
            .iter()
            .map(|layer| LayerParams::from_layer(layer, upload))
            .collect::<Result<_>>()?,
        final_norm: upload(&final_norm.weight)?,
    })
}

impl Model {
    pub(crate) fn load(path: &Path) -> Result<Self> {
        let root = resolve_model_root(path)?;
        let config_path = root.join("config.json");
        let config: Config = serde_json::from_str(
            &std::fs::read_to_string(&config_path)
                .with_context(|| format!("read config {}", config_path.display()))?,
        )
        .with_context(|| format!("parse config {}", config_path.display()))?;
        Self::load_with_config(path, config, None)
    }

    fn load_with_config(
        path: &Path,
        config: Config,
        model: Option<&serde_json::Value>,
    ) -> Result<Self> {
        let root = resolve_model_root(path)?;
        ensure!(config.num_hidden_layers > 0, "Qwen3 config has no layers");
        ensure!(
            config.num_attention_heads > 0,
            "Qwen3 config has no query heads"
        );
        ensure!(
            config.num_key_value_heads > 0,
            "Qwen3 config has no KV heads"
        );
        ensure!(
            config
                .num_attention_heads
                .is_multiple_of(config.num_key_value_heads),
            "Qwen3 query heads must divide evenly across KV heads"
        );
        let checkpoint = Checkpoint::open(&safetensor_files(&root, path)?)?;
        let embeddings = checkpoint.get("embed_tokens.weight")?.clone();
        ensure!(
            embeddings.shape() == [config.vocab_size, config.hidden_size],
            "Qwen3 embedding shape {:?} does not match config",
            embeddings.shape()
        );

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let prefix = format!("layers.{index}");
            layers.push(Layer {
                input_norm: load_norm(
                    &checkpoint,
                    &format!("{prefix}.input_layernorm"),
                    config.rms_norm_eps,
                )?,
                post_attention_norm: load_norm(
                    &checkpoint,
                    &format!("{prefix}.post_attention_layernorm"),
                    config.rms_norm_eps,
                )?,
                q_proj: load_weight(&checkpoint, &format!("{prefix}.self_attn.q_proj"))?,
                q_norm: load_norm(
                    &checkpoint,
                    &format!("{prefix}.self_attn.q_norm"),
                    config.rms_norm_eps,
                )?,
                k_proj: load_weight(&checkpoint, &format!("{prefix}.self_attn.k_proj"))?,
                k_norm: load_norm(
                    &checkpoint,
                    &format!("{prefix}.self_attn.k_norm"),
                    config.rms_norm_eps,
                )?,
                v_proj: load_weight(&checkpoint, &format!("{prefix}.self_attn.v_proj"))?,
                o_proj: load_weight(&checkpoint, &format!("{prefix}.self_attn.o_proj"))?,
                gate_proj: load_weight(&checkpoint, &format!("{prefix}.mlp.gate_proj"))?,
                up_proj: load_weight(&checkpoint, &format!("{prefix}.mlp.up_proj"))?,
                down_proj: load_weight(&checkpoint, &format!("{prefix}.mlp.down_proj"))?,
            });
        }
        validate_layers(&config, &layers)?;

        let eos_token_id = config
            .eos_token_id
            .context("Qwen3 embedding config is missing eos_token_id")?;
        let final_norm = load_norm(&checkpoint, "norm", config.rms_norm_eps)?;
        let readout = model
            .filter(|m| m["operation"] == "rerank")
            .map(|model| -> Result<_> {
                let spec = &model["grammar"]["readout"];
                let key = spec["weight"].as_str().context("missing readout weight")?;
                let weight = checkpoint
                    .exact(key)
                    .context("head_tensor_missing: manifest readout key")?;
                ensure!(
                    weight.shape() == [config.vocab_size, config.hidden_size],
                    "readout shape mismatch"
                );
                let row = |name: &str| -> Result<Vec<f32>> {
                    let id = spec[name]["id"].as_u64().context("missing readout id")? as usize;
                    ensure!(id < config.vocab_size, "readout id outside vocabulary");
                    let mut row = vec![0.0; config.hidden_size];
                    weight.row(id, &mut row);
                    Ok(row)
                };
                Ok((row("yes")?, row("no")?))
            })
            .transpose()?;
        let pad_token_id = model
            .map(|m| m["grammar"]["pad"]["id"].as_u64().context("missing pad id"))
            .transpose()?
            .unwrap_or(0) as u32;
        Ok(Self {
            config,
            eos_token_id,
            embeddings,
            layers,
            final_norm,
            readout,
            pad_token_id,
        })
    }

    fn forward_ids(
        &self,
        provider: &mut dyn KernelProvider,
        sequences: &[Vec<u32>],
        shape: Option<BatchShape>,
    ) -> Result<ForwardIds> {
        let real_batch = sequences.len();
        ensure!(real_batch > 0, "Qwen3 batch must not be empty");
        let real_seq = sequences.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let target = shape.unwrap_or(BatchShape {
            batch: real_batch,
            seq: real_seq,
        });
        ensure!(
            target.batch >= real_batch && target.seq >= real_seq,
            "Qwen3 target shape {}x{} does not cover input {}x{}",
            target.batch,
            target.seq,
            real_batch,
            real_seq
        );
        let (batch, seq) = (target.batch, target.seq);
        let embed_started = Instant::now();
        let hidden = self.config.hidden_size;
        let mut hidden_states = vec![0.0f32; batch * seq * hidden];
        let (input_ids, attention_mask) =
            super::pad_sequences(sequences, target, self.pad_token_id)?;
        let rows: Vec<&[u32]> = if self.pad_token_id == 0 {
            sequences.iter().map(Vec::as_slice).collect()
        } else {
            input_ids.chunks(seq).collect()
        };
        for (row, ids) in rows.iter().enumerate() {
            for (col, &id) in ids.iter().enumerate() {
                let id = id as usize;
                ensure!(
                    id < self.config.vocab_size,
                    "token id {id} outside Qwen3 vocab"
                );

                let target = (row * seq + col) * hidden;
                self.embeddings
                    .row(id, &mut hidden_states[target..target + hidden]);
            }
        }
        if crate::embed_profile_enabled() {
            eprintln!(
                "[synapse-embed-profile] pass_embed_in family=qwen3 batch={batch} seq={seq} embed_in_ms={:.3}",
                embed_started.elapsed().as_secs_f64() * 1_000.0
            );
        }

        let mut metal_states = None;
        let mut run = |context: &mut dyn Any| {
            let context = context
                .downcast_mut::<MetalContext>()
                .context("Qwen3 provider returned the wrong block context type")?;
            metal_states = Some(context.forward(
                &hidden_states,
                &attention_mask,
                batch,
                seq,
                hidden,
                self.config.num_attention_heads,
                self.config.num_key_value_heads,
                self.config.head_dim,
                self.config.intermediate_size,
                self.config.rms_norm_eps,
                self.config.rope_theta,
                &self.layers,
                &self.final_norm,
            )?);
            Ok(())
        };
        let states = if provider.block_forward(BlockForwardRequest {
            family: self.family_name(),
            create_context: new_block_context,
            run: &mut run,
        })? {
            metal_states.context("Qwen3 Metal forward did not return states")?
        } else {
            scalar_forward(
                provider,
                &mut hidden_states,
                &attention_mask,
                batch,
                seq,
                &self.config,
                &self.layers,
                &self.final_norm,
            )?;
            TokenStates::F32(hidden_states)
        };
        Ok((states, attention_mask, batch, seq, real_batch))
    }

    pub(crate) fn default_label(&self, precision: super::Precision) -> String {
        format!("Qwen3-Embedding-0.6B@owned-rt-{}", precision.as_str())
    }

    pub(crate) fn notes(&self) -> String {
        format!(
            "direct Qwen3 decoder encoder, {} layers, causal GQA {}/{}, q_norm+k_norm, RoPE theta={}, pre-RMSNorm, SwiGLU, manual EOS, last-token pool+l2",
            self.config.num_hidden_layers,
            self.config.num_attention_heads,
            self.config.num_key_value_heads,
            self.config.rope_theta
        )
    }
}

impl ModelFamily for Model {
    /// From 512 tokens on, a full graph of eight sequences takes at least as long
    /// as eight runs of one, a partly filled one takes much longer, because its
    /// empty rows are calculated too, and it needs several times the memory. A
    /// sequence gets the same bits either way at the same padded length. Alone, it
    /// is never padded to the length of a longer neighbour, which moves a vector
    /// by about a millionth.
    fn longest_grouped_sequence(&self) -> usize {
        448
    }

    #[cfg(target_os = "macos")]
    fn prepare_resident_weights(&mut self, provider: &mut super::MetalProvider) -> Result<bool> {
        if self.readout.is_some() || !matches!(provider.dtype, super::Precision::F16) {
            return Ok(false);
        }
        provider.block_forward(BlockForwardRequest {
            family: self.family_name(),
            create_context: new_block_context,
            run: &mut |context| {
                context
                    .downcast_mut::<MetalContext>()
                    .context("Qwen3 provider returned the wrong block context type")?
                    .prepare_resident_weights(&self.layers, &self.final_norm)
            },
        })
    }

    fn load_host_weights(&mut self, form: Precision) {
        for layer in &mut self.layers {
            for weight in layer.weights_mut() {
                weight.load_host(form);
            }
        }
        self.final_norm.weight.load_host(form);
    }

    fn supports_rerank(&self) -> bool {
        self.readout.is_some()
    }

    fn rerank_batch(
        &self,
        provider: &mut dyn KernelProvider,
        sequences: &[Vec<u32>],
        shape: Option<BatchShape>,
    ) -> Result<Vec<f32>> {
        let (yes, no) = self
            .readout
            .as_ref()
            .context("Qwen3 model has no rerank readout")?;
        let (states, mask, _, seq, real_batch) = self.forward_ids(provider, sequences, shape)?;
        yes_no_scores(&states.into_values(), &mask, real_batch, seq, yes, no)
    }
    fn family_name(&self) -> &'static str {
        "qwen3-0.6b"
    }

    fn output_dim(&self) -> usize {
        self.config.hidden_size
    }

    fn tokenizer_policy(&self) -> super::FamilyTokenizerPolicy {
        super::FamilyTokenizerPolicy {
            pad_token_id: self.pad_token_id,
            terminal_token_id: self.readout.is_none().then_some(self.eos_token_id),
        }
    }

    fn embed_batch(
        &self,
        provider: &mut dyn KernelProvider,
        sequences: &[Vec<u32>],
        shape: Option<BatchShape>,
    ) -> Result<Vec<Vec<f32>>> {
        let started = Instant::now();
        let (states, mask, batch, seq, real_batch) =
            self.forward_ids(provider, sequences, shape)?;
        let forward_ms = started.elapsed().as_secs_f64() * 1_000.0;
        let pool_started = Instant::now();
        let pooled = last_token_pool_l2(&states, &mask, real_batch, seq, self.config.hidden_size);
        if crate::embed_profile_enabled() {
            eprintln!(
                "[synapse-embed-profile] pass_host family=qwen3 batch={} seq={} rows={} tokens={} pad_ms=0.000 forward_ms={:.3} pool_ms={:.3} total_ms={:.3}",
                batch,
                seq,
                real_batch,
                sequences.iter().map(Vec::len).sum::<usize>(),
                forward_ms,
                pool_started.elapsed().as_secs_f64() * 1_000.0,
                started.elapsed().as_secs_f64() * 1_000.0
            );
        }
        Ok(pooled)
    }
}

pub(super) fn detect_config(config: &serde_json::Value) -> bool {
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or_default();
    model_type.starts_with("qwen3")
        || config
            .get("architectures")
            .and_then(serde_json::Value::as_array)
            .is_some_and(|architectures| {
                architectures.iter().any(|name| {
                    name.as_str()
                        .is_some_and(|name| name.to_ascii_lowercase().contains("qwen3"))
                })
            })
}

pub(super) fn load_family(path: &Path) -> Result<Box<dyn ModelFamily>> {
    Ok(Box::new(Model::load(path)?))
}

fn new_block_context(
    precision: Precision,
    execution: MetalExecutionConfig,
    _backend: BlockBackend,
) -> Result<Box<dyn Any + Send>> {
    Ok(Box::new(MetalContext::new(precision, execution)?))
}

fn load_weight(checkpoint: &Checkpoint, prefix: &str) -> Result<Weight> {
    Ok(Weight {
        tensor: Tensor::mapped(checkpoint.get(&format!("{prefix}.weight"))?),
    })
}

fn load_norm(checkpoint: &Checkpoint, prefix: &str, eps: f32) -> Result<RmsNorm> {
    Ok(RmsNorm {
        weight: Tensor::mapped(checkpoint.get(&format!("{prefix}.weight"))?),
        eps,
    })
}

fn validate_layers(config: &Config, layers: &[Layer]) -> Result<()> {
    let q = config.num_attention_heads * config.head_dim;
    let kv = config.num_key_value_heads * config.head_dim;
    for (index, layer) in layers.iter().enumerate() {
        let expected = [
            (&layer.q_proj, vec![q, config.hidden_size], "q_proj"),
            (&layer.k_proj, vec![kv, config.hidden_size], "k_proj"),
            (&layer.v_proj, vec![kv, config.hidden_size], "v_proj"),
            (&layer.o_proj, vec![config.hidden_size, q], "o_proj"),
            (
                &layer.gate_proj,
                vec![config.intermediate_size, config.hidden_size],
                "gate_proj",
            ),
            (
                &layer.up_proj,
                vec![config.intermediate_size, config.hidden_size],
                "up_proj",
            ),
            (
                &layer.down_proj,
                vec![config.hidden_size, config.intermediate_size],
                "down_proj",
            ),
        ];
        for (weight, shape, name) in expected {
            ensure!(
                weight.tensor.shape == shape,
                "Qwen3 layer {index} {name} shape {:?}, expected {shape:?}",
                weight.tensor.shape
            );
        }
        for (norm, width, name) in [
            (&layer.input_norm, config.hidden_size, "input norm"),
            (
                &layer.post_attention_norm,
                config.hidden_size,
                "post-attention norm",
            ),
            (&layer.q_norm, config.head_dim, "query norm"),
            (&layer.k_norm, config.head_dim, "key norm"),
        ] {
            ensure!(
                norm.weight.shape == vec![width],
                "Qwen3 layer {index} {name} shape mismatch"
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn scalar_forward(
    provider: &mut dyn KernelProvider,
    hidden_states: &mut [f32],
    attention_mask: &[u8],
    batch: usize,
    seq: usize,
    config: &Config,
    layers: &[Layer],
    final_norm: &RmsNorm,
) -> Result<()> {
    let rows = batch * seq;
    let hidden = config.hidden_size;
    let mut current = hidden_states.to_vec();
    for layer in layers {
        let residual = current.clone();
        rms_norm_rows(&mut current, rows, hidden, &layer.input_norm)?;
        let mut q = linear(provider, &current, rows, hidden, &layer.q_proj)?;
        let mut k = linear(provider, &current, rows, hidden, &layer.k_proj)?;
        let v = linear(provider, &current, rows, hidden, &layer.v_proj)?;
        rms_norm_heads(
            &mut q,
            rows,
            config.num_attention_heads,
            config.head_dim,
            &layer.q_norm,
        )?;
        rms_norm_heads(
            &mut k,
            rows,
            config.num_key_value_heads,
            config.head_dim,
            &layer.k_norm,
        )?;
        apply_rope(
            &mut q,
            batch,
            seq,
            config.num_attention_heads,
            config.head_dim,
            config.rope_theta,
        );
        apply_rope(
            &mut k,
            batch,
            seq,
            config.num_key_value_heads,
            config.head_dim,
            config.rope_theta,
        );
        let context = causal_gqa(
            provider,
            &q,
            &k,
            &v,
            attention_mask,
            batch,
            seq,
            config.num_attention_heads,
            config.num_key_value_heads,
            config.head_dim,
        )?;
        current = linear(
            provider,
            &context,
            rows,
            config.num_attention_heads * config.head_dim,
            &layer.o_proj,
        )?;
        for (value, residual) in current.iter_mut().zip(residual) {
            *value += residual;
        }

        let residual = current.clone();
        rms_norm_rows(&mut current, rows, hidden, &layer.post_attention_norm)?;
        let mut gate = linear(provider, &current, rows, hidden, &layer.gate_proj)?;
        let up = linear(provider, &current, rows, hidden, &layer.up_proj)?;
        for (gate, up) in gate.iter_mut().zip(up) {
            *gate = silu(*gate) * up;
        }
        current = linear(
            provider,
            &gate,
            rows,
            config.intermediate_size,
            &layer.down_proj,
        )?;
        for (value, residual) in current.iter_mut().zip(residual) {
            *value += residual;
        }
    }
    rms_norm_rows(&mut current, rows, hidden, final_norm)?;
    hidden_states.copy_from_slice(&current);
    Ok(())
}

fn linear(
    provider: &mut dyn KernelProvider,
    values: &[f32],
    rows: usize,
    input: usize,
    weight: &Weight,
) -> Result<Vec<f32>> {
    let (output, weight_input) = weight.tensor.matrix_shape()?;
    ensure!(weight_input == input, "Qwen3 linear input shape mismatch");
    ensure!(
        values.len() == rows * input,
        "Qwen3 linear value shape mismatch"
    );
    let mut output_values = vec![0.0; rows * output];
    provider.matmul(
        rows,
        output,
        input,
        values,
        weight.tensor.values()?,
        BLayout::RowMajorNkTransposed,
        &mut output_values,
    )?;
    Ok(output_values)
}

fn rms_norm_rows(data: &mut [f32], rows: usize, width: usize, norm: &RmsNorm) -> Result<()> {
    ensure!(
        norm.weight.shape == vec![width],
        "RMSNorm weight shape mismatch"
    );
    ensure!(data.len() == rows * width, "RMSNorm data shape mismatch");
    let weights = norm.weight.values()?;
    for row in data.chunks_exact_mut(width) {
        let mean_square = row.iter().map(|value| value * value).sum::<f32>() / width as f32;
        let inv = 1.0 / (mean_square + norm.eps).sqrt();
        for (value, weight) in row.iter_mut().zip(weights) {
            *value *= inv * weight;
        }
    }
    Ok(())
}

fn rms_norm_heads(
    data: &mut [f32],
    rows: usize,
    heads: usize,
    head_dim: usize,
    norm: &RmsNorm,
) -> Result<()> {
    rms_norm_rows(data, rows * heads, head_dim, norm)
}

fn apply_rope(
    data: &mut [f32],
    batch: usize,
    seq: usize,
    heads: usize,
    head_dim: usize,
    theta: f32,
) {
    let half = head_dim / 2;
    debug_assert_eq!(head_dim % 2, 0);
    for b in 0..batch {
        for position in 0..seq {
            for head in 0..heads {
                let start = ((b * seq + position) * heads + head) * head_dim;
                for index in 0..half {
                    let frequency = 1.0 / theta.powf((2 * index) as f32 / head_dim as f32);
                    let angle = position as f32 * frequency;
                    let (sin, cos) = angle.sin_cos();
                    let first = data[start + index];
                    let second = data[start + half + index];
                    data[start + index] = first * cos - second * sin;
                    data[start + half + index] = second * cos + first * sin;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn causal_gqa(
    provider: &mut dyn KernelProvider,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attention_mask: &[u8],
    batch: usize,
    seq: usize,
    query_heads: usize,
    kv_heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    let query_width = query_heads * head_dim;
    let kv_width = kv_heads * head_dim;
    let groups = query_heads / kv_heads;
    let mut output = vec![0.0; batch * seq * query_width];
    let mut q_head = vec![0.0; seq * head_dim];
    let mut k_head = vec![0.0; seq * head_dim];
    let mut v_head = vec![0.0; seq * head_dim];
    let mut scores = vec![0.0; seq * seq];
    let mut context = vec![0.0; seq * head_dim];
    let scale = 1.0 / (head_dim as f32).sqrt();

    for b in 0..batch {
        for query_head in 0..query_heads {
            let kv_head = query_head / groups;
            for position in 0..seq {
                let q_source = (b * seq + position) * query_width + query_head * head_dim;
                let kv_source = (b * seq + position) * kv_width + kv_head * head_dim;
                let target = position * head_dim;
                q_head[target..target + head_dim]
                    .copy_from_slice(&q[q_source..q_source + head_dim]);
                k_head[target..target + head_dim]
                    .copy_from_slice(&k[kv_source..kv_source + head_dim]);
                v_head[target..target + head_dim]
                    .copy_from_slice(&v[kv_source..kv_source + head_dim]);
            }
            provider.matmul(
                seq,
                seq,
                head_dim,
                &q_head,
                &k_head,
                BLayout::RowMajorNkTransposed,
                &mut scores,
            )?;
            for query_position in 0..seq {
                let row = &mut scores[query_position * seq..(query_position + 1) * seq];
                for (key_position, score) in row.iter_mut().enumerate() {
                    *score = if key_position > query_position
                        || attention_mask[b * seq + key_position] == 0
                    {
                        -10_000.0
                    } else {
                        *score * scale
                    };
                }
                softmax(row);
            }
            provider.matmul(
                seq,
                head_dim,
                seq,
                &scores,
                &v_head,
                BLayout::RowMajorKn,
                &mut context,
            )?;
            for position in 0..seq {
                let source = position * head_dim;
                let target = (b * seq + position) * query_width + query_head * head_dim;
                output[target..target + head_dim]
                    .copy_from_slice(&context[source..source + head_dim]);
            }
        }
    }
    Ok(output)
}

fn softmax(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.0f32;
    for value in row.iter_mut() {
        *value = (*value - max).exp();
        sum += *value;
    }
    let inv_sum = 1.0 / sum.max(1e-20);
    for value in row {
        *value *= inv_sum;
    }
}

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

fn last_token_pool_l2(
    states: &TokenStates,
    attention_mask: &[u8],
    batch: usize,
    seq: usize,
    hidden_size: usize,
) -> Vec<Vec<f32>> {
    let mut vectors = Vec::with_capacity(batch);
    for row in 0..batch {
        let last = (0..seq)
            .rev()
            .find(|&position| attention_mask[row * seq + position] != 0)
            .unwrap_or(0);
        let start = (row * seq + last) * hidden_size;
        let mut vector = states.decode(start..start + hidden_size);
        normalize_l2(&mut vector);
        vectors.push(vector);
    }
    vectors
}

#[cfg(target_os = "macos")]
mod metal {
    use std::ffi::{c_char, c_void, CStr};
    use std::ptr::NonNull;

    use anyhow::{bail, ensure, Result};

    use super::super::{encode_f16_bits, Execution, MetalExecutionConfig, Precision, TokenStates};
    use super::{upload_weights, Layer, LayerParams, ResidentWeights, RmsNorm, Tensor};

    pub(crate) struct Context {
        raw: NonNull<c_void>,
        precision: Precision,
        execution: MetalExecutionConfig,
        resident: Option<ResidentWeights>,
    }

    // The engine serializes all access to this context with its model mutex.
    unsafe impl Send for Context {}

    impl Context {
        pub(crate) fn new(precision: Precision, execution: MetalExecutionConfig) -> Result<Self> {
            let raw = unsafe { synapse_qwen3_context_new() };
            Ok(Self {
                raw: NonNull::new(raw).ok_or_else(last_error)?,
                precision,
                execution,
                resident: None,
            })
        }

        pub(crate) fn sweep_idle_plans(&mut self, idle_ms: f64) -> u64 {
            unsafe {
                synapse_qwen3_sweep(
                    self.raw.as_ptr(),
                    super::super::BUCKET_EAGER_SEQUENCE_LIMIT as u64,
                    idle_ms,
                )
            }
        }

        pub(super) fn prepare_resident_weights(
            &mut self,
            layers: &[Layer],
            final_norm: &RmsNorm,
        ) -> Result<()> {
            let context = self.raw.as_ptr();
            self.resident = Some(upload_weights(layers, final_norm, |bits: &[u16]| {
                crate::metal_residency::upload(context, synapse_qwen3_upload_weight, bits)
            })?);
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub(crate) fn forward(
            &mut self,
            hidden_states: &[f32],
            attention_mask: &[u8],
            batch: usize,
            seq: usize,
            hidden: usize,
            query_heads: usize,
            kv_heads: usize,
            head_dim: usize,
            intermediate: usize,
            epsilon: f32,
            rope_theta: f32,
            layers: &[Layer],
            final_norm: &RmsNorm,
        ) -> Result<TokenStates> {
            ensure!(
                hidden_states.len() == batch * seq * hidden,
                "Qwen3 Metal hidden shape mismatch"
            );
            ensure!(
                attention_mask.len() == batch * seq,
                "Qwen3 Metal mask shape mismatch"
            );
            ensure!(
                final_norm.weight.dim(0) == hidden,
                "Qwen3 final norm shape mismatch"
            );
            let prep_started = std::time::Instant::now();
            let mut rope_cos = vec![0.0f32; seq * head_dim];
            let mut rope_sin = vec![0.0f32; seq * head_dim];
            for position in 0..seq {
                for index in 0..head_dim / 2 {
                    let frequency = 1.0 / rope_theta.powf((2 * index) as f32 / head_dim as f32);
                    let (sin, cos) = (position as f32 * frequency).sin_cos();
                    for offset in [index, index + head_dim / 2] {
                        rope_cos[position * head_dim + offset] = cos;
                        rope_sin[position * head_dim + offset] = sin;
                    }
                }
            }
            let f16 = matches!(self.precision, Precision::F16);
            let host_params;
            let (params, final_norm) = match &self.resident {
                Some(weights) => (weights.layers.as_ptr(), weights.final_norm),
                None => {
                    let ptr = |tensor: &Tensor| -> Result<*const c_void> {
                        Ok(if f16 {
                            tensor.metal_f16_bits()?.as_ptr().cast()
                        } else {
                            tensor.values()?.as_ptr().cast()
                        })
                    };
                    host_params = layers
                        .iter()
                        .map(|layer| LayerParams::from_layer(layer, ptr))
                        .collect::<Result<Vec<_>>>()?;
                    (host_params.as_ptr(), ptr(&final_norm.weight)?)
                }
            };
            let input_f16 = f16.then(|| encode_f16_bits(hidden_states));
            let cos_f16 = f16.then(|| encode_f16_bits(&rope_cos));
            let sin_f16 = f16.then(|| encode_f16_bits(&rope_sin));
            let package = self.execution.package_path(batch, seq);
            let package_c = package
                .as_ref()
                .map(|path| std::ffi::CString::new(path.to_string_lossy().as_bytes()))
                .transpose()?;
            let mut states = TokenStates::zeros(self.precision, hidden_states.len());
            let prep_ms = prep_started.elapsed().as_secs_f64() * 1_000.0;
            let native_started = std::time::Instant::now();
            let status = unsafe {
                synapse_qwen3_forward(
                    self.raw.as_ptr(),
                    batch as u64,
                    seq as u64,
                    hidden as u64,
                    query_heads as u64,
                    kv_heads as u64,
                    head_dim as u64,
                    intermediate as u64,
                    layers.len() as u64,
                    epsilon,
                    i32::from(f16),
                    i32::from(matches!(self.execution.execution, Execution::Explicit)),
                    package_c
                        .as_ref()
                        .map_or(std::ptr::null(), |path| path.as_ptr()),
                    input_f16
                        .as_ref()
                        .map_or(hidden_states.as_ptr().cast(), |values| {
                            values.as_ptr().cast()
                        }),
                    attention_mask.as_ptr(),
                    cos_f16
                        .as_ref()
                        .map_or(rope_cos.as_ptr().cast(), |values| values.as_ptr().cast()),
                    sin_f16
                        .as_ref()
                        .map_or(rope_sin.as_ptr().cast(), |values| values.as_ptr().cast()),
                    params,
                    final_norm,
                    states.as_mut_ptr(),
                )
            };
            if status != 0 {
                bail!(
                    "Qwen3 MPSGraph forward failed with status {status}: {}",
                    last_error()
                );
            }
            let native_ms = native_started.elapsed().as_secs_f64() * 1_000.0;
            if crate::embed_profile_enabled() {
                eprintln!(
                    "[synapse-embed-profile] pass_metal family=qwen3 batch={batch} seq={seq} prep_ms={prep_ms:.3} native_ms={native_ms:.3}"
                );
            }
            Ok(states)
        }
    }

    impl Drop for Context {
        fn drop(&mut self) {
            unsafe { synapse_qwen3_context_free(self.raw.as_ptr()) }
        }
    }

    fn last_error() -> anyhow::Error {
        unsafe {
            let raw = synapse_qwen3_last_error();
            if raw.is_null() {
                anyhow::anyhow!("unknown Qwen3 MPSGraph error")
            } else {
                anyhow::anyhow!(CStr::from_ptr(raw).to_string_lossy().into_owned())
            }
        }
    }

    unsafe extern "C" {
        fn synapse_qwen3_context_new() -> *mut c_void;
        fn synapse_qwen3_context_free(context: *mut c_void);
        fn synapse_qwen3_upload_weight(
            context: *mut c_void,
            values: *const c_void,
            bytes: usize,
        ) -> *const c_void;
        fn synapse_qwen3_sweep(context: *mut c_void, eager_limit: u64, idle_ms: f64) -> u64;
        fn synapse_qwen3_forward(
            context: *mut c_void,
            batch: u64,
            seq: u64,
            hidden: u64,
            query_heads: u64,
            kv_heads: u64,
            head_dim: u64,
            intermediate: u64,
            layer_count: u64,
            epsilon: f32,
            dtype: i32,
            explicit_execution: i32,
            package_path: *const c_char,
            input: *const c_void,
            attention_mask: *const u8,
            rope_cos: *const c_void,
            rope_sin: *const c_void,
            layers: *const LayerParams,
            final_norm: *const c_void,
            output: *mut c_void,
        ) -> i32;
        fn synapse_qwen3_last_error() -> *const c_char;
    }
}

#[cfg(target_os = "macos")]
pub(crate) use metal::Context as MetalContext;

#[cfg(not(target_os = "macos"))]
pub(crate) struct MetalContext;

#[cfg(not(target_os = "macos"))]
impl MetalContext {
    pub(crate) fn new(
        _precision: super::Precision,
        _execution: super::MetalExecutionConfig,
    ) -> Result<Self> {
        anyhow::bail!("Qwen3 Metal MPSGraph is only available on macOS")
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward(
        &mut self,
        _hidden_states: &[f32],
        _attention_mask: &[u8],
        _batch: usize,
        _seq: usize,
        _hidden: usize,
        _query_heads: usize,
        _kv_heads: usize,
        _head_dim: usize,
        _intermediate: usize,
        _epsilon: f32,
        _rope_theta: f32,
        _layers: &[Layer],
        _final_norm: &RmsNorm,
    ) -> Result<TokenStates> {
        anyhow::bail!("Qwen3 Metal MPSGraph is only available on macOS")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(shape: Vec<usize>, values: Vec<f32>) -> Tensor {
        Tensor::new(shape, values).expect("test tensor")
    }

    #[test]
    fn rope_rotates_both_halves_with_qwen_layout() {
        let mut values = vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        apply_rope(&mut values, 1, 2, 1, 4, 10_000.0);
        assert_eq!(&values[..4], &[1.0, 2.0, 3.0, 4.0]);
        let (sin, cos) = 1.0f32.sin_cos();
        assert!((values[4] - (1.0 * cos - 3.0 * sin)).abs() < 1e-6);
        assert!((values[6] - (3.0 * cos + 1.0 * sin)).abs() < 1e-6);
    }

    #[test]
    fn per_head_rms_norm_uses_head_dim_weights() {
        let norm = RmsNorm {
            weight: tensor(vec![2], vec![1.0, 2.0]),
            eps: 0.0,
        };
        let mut values = vec![3.0, 4.0, 0.0, 5.0];
        rms_norm_heads(&mut values, 1, 2, 2, &norm).expect("normalize heads");
        let first_inv = 1.0 / 12.5f32.sqrt();
        let second_inv = 1.0 / 12.5f32.sqrt();
        assert!((values[0] - 3.0 * first_inv).abs() < 1e-6);
        assert!((values[1] - 8.0 * first_inv).abs() < 1e-6);
        assert!((values[3] - 10.0 * second_inv).abs() < 1e-6);
    }

    #[test]
    fn last_pool_ignores_padding_and_normalizes() {
        let hidden = TokenStates::F32(vec![1.0, 0.0, 3.0, 4.0, 9.0, 9.0]);
        let pooled = last_token_pool_l2(&hidden, &[1, 1, 0], 1, 3, 2);
        assert!((pooled[0][0] - 0.6).abs() < 1e-6);
        assert!((pooled[0][1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn pooling_half_precision_states_gives_the_bits_of_the_decoded_output() {
        let bits: Vec<u16> = (0..24).map(|index| 0x3a00 + 37 * index).collect();
        let mask = [1_u8, 1, 0, 0, 1, 1, 1, 0];
        let whole = TokenStates::F32(TokenStates::F16(bits.clone()).into_values());
        let pooled = |states: &TokenStates| -> Vec<u32> {
            last_token_pool_l2(states, &mask, 2, 4, 3)
                .into_iter()
                .flatten()
                .map(f32::to_bits)
                .collect()
        };
        assert_eq!(pooled(&TokenStates::F16(bits)), pooled(&whole));
    }
}

pub(super) fn load_catalog(path: &Path, model: &serde_json::Value) -> Result<Box<dyn ModelFamily>> {
    let config = serde_json::from_value(crate::catalog::config(model))?;
    Ok(Box::new(Model::load_with_config(
        path,
        config,
        Some(model),
    )?))
}

fn yes_no_scores(
    states: &[f32],
    mask: &[u8],
    batch: usize,
    seq: usize,
    yes: &[f32],
    no: &[f32],
) -> Result<Vec<f32>> {
    ensure!(yes.len() == no.len(), "readout row widths disagree");
    let hidden = yes.len();
    (0..batch)
        .map(|row| {
            let last = (0..seq)
                .rfind(|&col| mask[row * seq + col] != 0)
                .context("empty rerank sequence")?;
            let state = &states[(row * seq + last) * hidden..(row * seq + last + 1) * hidden];
            let logit =
                |weights: &[f32]| state.iter().zip(weights).map(|(x, w)| x * w).sum::<f32>();
            // Subtracting the larger logit avoids overflow without involving any other vocabulary row.
            let ly = logit(yes);
            let ln = logit(no);
            let max = ly.max(ln);
            let y = (ly - max).exp();
            let n = (ln - max).exp();
            Ok(y / (y + n))
        })
        .collect()
}

#[cfg(test)]
mod rerank_tests {
    use super::*;
    #[test]
    fn catalog_qwen_loads_named_rows_without_config() {
        use safetensors::tensor::{serialize_to_file, Dtype, TensorView};
        use serde_json::json;
        let path =
            std::env::temp_dir().join(format!("synapse-qwen-catalog-{}", std::process::id()));
        std::fs::create_dir_all(&path).unwrap();
        let mut tensors: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::new();
        let mut push = |name: &str, shape: &[usize], values: &[f32]| {
            tensors.push((
                name.into(),
                shape.to_vec(),
                values.iter().flat_map(|x| x.to_le_bytes()).collect(),
            ));
        };
        push(
            "model.embed_tokens.weight",
            &[3, 2],
            &[1., 0., 0., 1., 1., 1.],
        );
        push("lm_head.weight", &[3, 2], &[0., 1., 1., 0., 20., 20.]);
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ] {
            push(&format!("model.layers.0.{name}.weight"), &[2], &[1., 1.]);
        }
        for name in [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ] {
            push(&format!("model.layers.0.{name}.weight"), &[2, 2], &[0.; 4]);
        }
        push("model.norm.weight", &[2], &[1., 1.]);
        let views = tensors
            .iter()
            .map(|(n, s, b)| {
                (
                    n.as_str(),
                    TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
                )
            })
            .collect::<Vec<_>>();
        serialize_to_file(views, None, &path.join("model.safetensors")).unwrap();
        let mut model = json!({"operation":"rerank", "architecture":{"family":"qwen3", "params":{
            "hidden_size":2,"intermediate_size":2,"num_attention_heads":1,"num_key_value_heads":1,
            "num_hidden_layers":1,"head_dim":2,"norm_eps":0.000001,"rope_theta":10000.,"vocab_size":3,"eos_token_id":2
        }}, "grammar":{"pad":{"id":2},"readout":{"weight":"model.embed_tokens.weight","yes":{"id":0},"no":{"id":1}}}});
        let score = |m: &serde_json::Value| {
            let mut model = load_catalog(&path, m).unwrap();
            model.load_host_weights(Precision::F32);
            model
                .rerank_batch(
                    &mut super::super::CpuProvider,
                    &[vec![1, 0]],
                    Some(BatchShape { batch: 1, seq: 4 }),
                )
                .unwrap()[0]
        };
        let tied = score(&model);
        assert!((tied - 0.8044295).abs() < 1e-5);
        std::fs::write(path.join("config.json"), b"tampered config").unwrap();
        assert_eq!(score(&model), tied);
        assert!(Model::load(&path).is_err());
        model["grammar"]["readout"]["weight"] = json!("lm_head.weight");
        assert!((score(&model) - (1. - tied)).abs() < 1e-6);
        std::fs::remove_dir_all(path).unwrap();
    }

    #[test]
    fn qwen_readout_is_two_way_at_last_non_pad() {
        let scores = yes_no_scores(
            &[100., -100., 2., 1., 999., 999.],
            &[1, 1, 0],
            1,
            3,
            &[1., 0.],
            &[0., 1.],
        )
        .unwrap();
        assert!((scores[0] - 0.7310586).abs() < 1e-6);
        let full_vocab_yes = 2f32.exp() / (2f32.exp() + 1f32.exp() + 20f32.exp());
        assert!((scores[0] - full_vocab_yes).abs() > 0.7);
    }
}

#[cfg(test)]
mod upload_tests {
    use std::cell::RefCell;

    use safetensors::tensor::Dtype;
    use serde_json::json;

    use super::super::{held, mapped_weights::tests::Fixture};
    use super::*;

    const WIDTH: usize = 32;
    const VOCABULARY: usize = 1024;
    const LAYERS: usize = 6;
    /// In the order in which the GPU gets them.
    const LAYER_WEIGHTS: [&str; 11] = [
        "input_layernorm",
        "post_attention_layernorm",
        "self_attn.q_proj",
        "self_attn.q_norm",
        "self_attn.k_proj",
        "self_attn.k_norm",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ];

    fn uploaded_names() -> Vec<String> {
        (0..LAYERS)
            .flat_map(|layer| {
                LAYER_WEIGHTS.map(|weight| format!("model.layers.{layer}.{weight}.weight"))
            })
            .chain(["model.norm.weight".to_owned()])
            .collect()
    }

    fn fixture(dtype: Dtype) -> Fixture {
        let names = uploaded_names();
        let mut shapes: Vec<(&str, &[usize])> = names
            .iter()
            .map(|name| -> (&str, &[usize]) {
                if name.contains("norm") {
                    (name, &[WIDTH])
                } else {
                    (name, &[WIDTH, WIDTH])
                }
            })
            .collect();
        shapes.push(("model.embed_tokens.weight", &[VOCABULARY, WIDTH]));
        Fixture::filled(dtype, &shapes)
    }

    fn catalog() -> serde_json::Value {
        json!({"operation": "embed", "grammar": {"pad": {"id": 0}}, "architecture": {
            "family": "qwen3", "params": {"hidden_size": WIDTH, "intermediate_size": WIDTH,
                "num_attention_heads": 1, "num_key_value_heads": 1, "num_hidden_layers": LAYERS,
                "head_dim": WIDTH, "norm_eps": 0.000001, "rope_theta": 10000.0,
                "vocab_size": VOCABULARY, "eos_token_id": 2}}})
    }

    fn load(fixture: &Fixture) -> Model {
        let config = serde_json::from_value(crate::catalog::config(&catalog())).unwrap();
        Model::load_with_config(fixture.path(), config, Some(&catalog())).unwrap()
    }

    #[test]
    fn loading_holds_one_converted_weight_at_a_time() {
        for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let fixture = fixture(dtype);
            let uploads = RefCell::new(Vec::new());
            let (model, peak) = held::peak(|| {
                let model = load(&fixture);
                let resident = upload_weights(&model.layers, &model.final_norm, |bits| {
                    uploads.borrow_mut().push(bits.to_vec());
                    Ok(std::ptr::without_provenance(uploads.borrow().len()))
                })
                .unwrap();
                assert_eq!(resident.layers.len(), LAYERS);
                assert_eq!(resident.final_norm.addr(), uploads.borrow().len());
                model
            });
            let one_weight = WIDTH * WIDTH * size_of::<u16>();
            assert!(
                (one_weight..=2 * one_weight).contains(&peak),
                "{dtype:?}: held {peak} bytes at once, one weight has {one_weight}"
            );
            // Converting every weight before the first upload must be over that
            // limit, or the check above could not fail.
            let ((), all_first) = held::peak(|| {
                let converted: Vec<_> = model
                    .layers
                    .iter()
                    .map(|layer| layer.q_proj.tensor.source().unwrap().f16_bits())
                    .collect();
                assert_eq!(converted.len(), LAYERS);
            });
            assert_eq!(all_first, LAYERS * one_weight);

            let names = uploaded_names();
            let uploads = uploads.into_inner();
            assert_eq!(uploads.len(), names.len());
            for (name, uploaded) in names.iter().zip(&uploads) {
                assert_eq!(
                    *uploaded,
                    fixture.expected_f16_bits(name),
                    "{dtype:?} {name}"
                );
            }
        }
    }

    #[test]
    fn host_weights_have_the_form_their_provider_reads() {
        for dtype in [Dtype::F32, Dtype::F16, Dtype::BF16] {
            let fixture = fixture(dtype);
            let name = "model.layers.3.mlp.up_proj.weight";
            let mut model = load(&fixture);
            let weight = |model: &Model| model.layers[3].up_proj.tensor.clone();
            assert!(weight(&model).values().is_err() && weight(&model).metal_f16_bits().is_err());
            model.load_host_weights(Precision::F32);
            assert_eq!(
                weight(&model).values().unwrap(),
                fixture.expected_values(name)
            );
            assert!(weight(&model).metal_f16_bits().is_err());

            let mut model = load(&fixture);
            model.load_host_weights(Precision::F16);
            assert!(weight(&model).values().is_err());
            assert_eq!(
                weight(&model).metal_f16_bits().unwrap(),
                fixture.expected_f16_bits(name)
            );
        }
    }
}
