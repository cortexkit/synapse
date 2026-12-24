#![allow(dead_code, private_interfaces)]

use std::any::Any;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use safetensors::tensor::{Dtype as SafeDtype, SafeTensors};
use serde::{Deserialize, Serialize};

#[path = "mapped_weights.rs"]
mod mapped_weights;
#[path = "modernbert.rs"]
mod modernbert;
#[path = "qwen3.rs"]
mod qwen3;

#[cfg(test)]
use mapped_weights::held;
#[cfg(target_os = "macos")]
pub(crate) use mapped_weights::MappedFile;
use mapped_weights::{Checkpoint, MappedTensor, Stored, Upload};

pub(crate) const GRAPH_REVISION: u32 = 4;
pub(crate) const BUCKET_POLICY_VERSION: u32 = 2;
const BUCKET_MAX_BATCH_ROWS: usize = 8;
pub(crate) const BUCKET_EAGER_SEQUENCE_LIMIT: usize = 512;
// Above the smallest bucket, adjacent steps are at most 1.5x apart. This keeps
// sequence padding bounded without multiplying every sequence by every row count.
const BUCKET_SEQUENCE_LADDER: &[usize] = &[
    64, 96, 128, 160, 192, 256, 320, 384, 448, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
];

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub enum Precision {
    F32,
    F16,
}

impl Precision {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
        }
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Execution {
    Explicit,
    Lazy,
}

#[derive(Copy, Clone, Debug, Eq, Hash, PartialEq, Serialize)]
pub(crate) struct BatchShape {
    pub(crate) batch: usize,
    pub(crate) seq: usize,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub(crate) struct BatchPlan {
    pub(crate) indices: Vec<usize>,
    pub(crate) shape: BatchShape,
    pub(crate) max_tokens: usize,
}

#[derive(Clone, Debug)]
pub(crate) struct MetalExecutionConfig {
    execution: Execution,
    package_root: Option<PathBuf>,
    // Multiply ModernBERT's f16 weight projections in f16 instead of widening them
    // to f32. Off unless the lane opted in; see `ProjectionDtype`.
    f16_projections: bool,
}

impl MetalExecutionConfig {
    pub(crate) fn new(execution: Execution, package_root: Option<PathBuf>) -> Result<Self> {
        if let Some(root) = &package_root {
            fs::create_dir_all(root)
                .with_context(|| format!("create package cache {}", root.display()))?;
        }
        Ok(Self {
            execution,
            package_root,
            f16_projections: false,
        })
    }

    pub(crate) fn with_f16_projections(mut self, f16_projections: bool) -> Self {
        self.f16_projections = f16_projections;
        self
    }

    pub(crate) fn f16_projections(&self) -> bool {
        self.f16_projections
    }

    #[allow(dead_code)]
    fn optimization_level(&self) -> i32 {
        if std::env::var_os("SYNAPSE_MPS_COMPILE_O1").is_some_and(|v| v == "1") {
            1
        } else {
            0
        }
    }

    fn package_path(&self, batch: usize, seq: usize) -> Option<PathBuf> {
        self.package_root
            .as_ref()
            .map(|root| root.join(format!("{batch}x{seq}.mpsgraphpackage")))
    }
}

pub(crate) trait ModelFamily: Send {
    fn family_name(&self) -> &'static str;
    fn output_dim(&self) -> usize;
    fn tokenizer_policy(&self) -> FamilyTokenizerPolicy;
    fn encode_hidden(
        &self,
        _provider: &mut dyn KernelProvider,
        _sequences: &[Vec<u32>],
        _shape: BatchShape,
    ) -> Result<crate::HiddenStates> {
        bail!("{} does not expose token hidden states", self.family_name())
    }
    fn supports_rerank(&self) -> bool {
        false
    }
    /// The longest sequence length whose sequences run several to a graph.
    /// Longer ones run one at a time.
    fn longest_grouped_sequence(&self) -> usize {
        usize::MAX
    }
    /// Give the GPU its own copy of the weights, one at a time, straight from
    /// the mapped file. `false` means that this model has no resident copy and
    /// needs `load_host_weights` before its first forward pass.
    #[cfg(target_os = "macos")]
    fn prepare_resident_weights(&mut self, _provider: &mut MetalProvider) -> Result<bool> {
        Ok(false)
    }
    /// Convert the weights that a provider reads from host memory. Loading a
    /// model leaves them in the mapped file, because a model with a resident
    /// copy never needs them here. `form` is what the provider multiplies in:
    /// the CPU provider needs f32 whatever the model's precision is, and the
    /// Metal provider needs that precision and nothing else.
    fn load_host_weights(&mut self, _form: Precision) {}
    fn embed_batch(
        &self,
        provider: &mut dyn KernelProvider,
        sequences: &[Vec<u32>],
        shape: Option<BatchShape>,
    ) -> Result<Vec<Vec<f32>>>;
    fn rerank_batch(
        &self,
        _provider: &mut dyn KernelProvider,
        _sequences: &[Vec<u32>],
        _shape: Option<BatchShape>,
    ) -> Result<Vec<f32>> {
        bail!("{} does not support reranking", self.family_name())
    }
}

#[derive(Copy, Clone, Debug, Eq, PartialEq)]
pub(crate) struct FamilyTokenizerPolicy {
    pub(crate) pad_token_id: u32,
    pub(crate) terminal_token_id: Option<u32>,
}

struct FamilyRegistration {
    detect: fn(&serde_json::Value) -> bool,
    load: fn(&Path, Precision) -> Result<Box<dyn ModelFamily>>,
}

pub(crate) fn load_model_family(path: &Path, precision: Precision) -> Result<Box<dyn ModelFamily>> {
    let root = resolve_model_root(path)?;
    let config_path = root.join("config.json");
    let config: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(&config_path)
            .with_context(|| format!("read config {}", config_path.display()))?,
    )
    .with_context(|| format!("parse config {}", config_path.display()))?;
    let registry = [
        FamilyRegistration {
            detect: modernbert::detect_config,
            load: |path, _| modernbert::load_family(path),
        },
        FamilyRegistration {
            detect: qwen3::detect_config,
            load: |path, _| qwen3::load_family(path),
        },
        FamilyRegistration {
            detect: detect_minilm_config,
            load: |path, precision| Ok(Box::new(BertModel::load(path, precision)?)),
        },
    ];
    let registration = registry
        .iter()
        .find(|registration| (registration.detect)(&config))
        .context("config.json does not describe a supported embedding model family")?;
    (registration.load)(path, precision)
}

fn detect_minilm_config(config: &serde_json::Value) -> bool {
    config.get("model_type").and_then(serde_json::Value::as_str) == Some("bert")
}

/// The graph shapes of an engine, one per sequence length. Only the lengths are
/// part of `BUCKET_POLICY_VERSION`, because padding changes a result; how many
/// sequences share a graph does not.
pub(crate) fn bucket_shapes(
    max_length: usize,
    attention_units: usize,
    longest_grouped: usize,
) -> Vec<BatchShape> {
    let mut sequence_lengths = BUCKET_SEQUENCE_LADDER
        .iter()
        .copied()
        .take_while(|&seq| seq < max_length)
        .collect::<Vec<_>>();
    sequence_lengths.push(max_length);
    sequence_lengths.sort_unstable();
    sequence_lengths.dedup();
    sequence_lengths
        .into_iter()
        .filter_map(|seq| {
            let attention_per_row = seq.checked_mul(seq)?;
            let rows = if seq > longest_grouped {
                1
            } else {
                BUCKET_MAX_BATCH_ROWS
            };
            let batch = rows.min(attention_units / attention_per_row);
            (batch > 0).then_some(BatchShape { batch, seq })
        })
        .collect()
}

pub(crate) fn covering_bucket(length: usize, buckets: &[BatchShape]) -> Option<BatchShape> {
    buckets.iter().copied().find(|shape| shape.seq >= length)
}

pub(crate) fn eager_shapes(buckets: &[BatchShape]) -> &[BatchShape] {
    let count = buckets
        .iter()
        .take_while(|shape| shape.seq <= BUCKET_EAGER_SEQUENCE_LIMIT)
        .count();
    &buckets[..count]
}

pub(crate) fn cache_shapes(buckets: &[BatchShape]) -> Vec<BatchShape> {
    let mut shapes = Vec::with_capacity(buckets.len().saturating_mul(2));
    for &bucket in buckets {
        shapes.push(BatchShape {
            batch: 1,
            seq: bucket.seq,
        });
        if bucket.batch > 1 {
            shapes.push(bucket);
        }
    }
    shapes
}

fn execution_shape(bucket: BatchShape, item_count: usize) -> BatchShape {
    BatchShape {
        // Singleton calls are common enough to deserve their own graph. Multi-row
        // calls retain the capacity graph so filled batches keep their throughput.
        batch: if item_count == 1 { 1 } else { bucket.batch },
        seq: bucket.seq,
    }
}

pub(crate) fn plan_batches(
    lengths: &[usize],
    buckets: &[BatchShape],
) -> Result<Vec<BatchPlan>, usize> {
    let mut order = (0..lengths.len()).collect::<Vec<_>>();
    order.sort_by_key(|&index| (lengths[index], index));
    let mut plans = Vec::new();
    let mut start = 0;
    while start < order.len() {
        let mut end = start;
        while end < order.len() {
            let length = lengths[order[end]];
            let bucket = covering_bucket(length, buckets).ok_or(length)?;
            if end - start + 1 > bucket.batch {
                break;
            }
            end += 1;
        }
        let max_tokens = lengths[order[end - 1]];
        let bucket = covering_bucket(max_tokens, buckets).expect("bucket checked above");
        plans.push(BatchPlan {
            indices: order[start..end].to_vec(),
            shape: execution_shape(bucket, end - start),
            max_tokens,
        });
        start = end;
    }
    Ok(plans)
}

#[derive(Copy, Clone)]
enum BlockBackend {
    Metal,
}

type BlockContextFactory =
    fn(Precision, MetalExecutionConfig, BlockBackend) -> Result<Box<dyn Any + Send>>;

/// A block request keeps family-specific graph inputs inside the family while the
/// provider owns context lifetime and reuse. Because embedding graphs have different
/// typed parameters, erasing those parameters into a universal tensor schema would
/// invent unsupported generality; a family key plus a typed context callback gives all
/// providers one block-level dispatch surface without central family matches.
struct BlockForwardRequest<'a> {
    family: &'static str,
    create_context: BlockContextFactory,
    run: &'a mut dyn FnMut(&mut dyn Any) -> Result<()>,
}

#[allow(clippy::too_many_arguments)]
pub(crate) trait KernelProvider {
    fn name(&self) -> &'static str;

    fn matmul(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        b_layout: BLayout,
        c: &mut [f32],
    ) -> Result<()>;

    fn matmul_static_rhs(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        b_layout: BLayout,
        c: &mut [f32],
    ) -> Result<()> {
        self.matmul(m, n, k, a, b, b_layout, c)
    }

    fn block_forward(&mut self, _request: BlockForwardRequest<'_>) -> Result<bool> {
        Ok(false)
    }

    fn eager_shape_preload(&self) -> bool {
        false
    }

    fn take_pooled_output(&mut self) -> Option<Vec<Vec<f32>>> {
        None
    }

    fn layer_norm(
        &mut self,
        rows: usize,
        hidden: usize,
        data: &mut [f32],
        weight: &[f32],
        bias: &[f32],
        eps: f32,
    ) -> Result<()> {
        ensure!(
            data.len() == rows * hidden,
            "layer_norm data shape mismatch"
        );
        ensure!(
            weight.len() == hidden && bias.len() == hidden,
            "layer_norm parameter shape mismatch"
        );
        for row in 0..rows {
            let start = row * hidden;
            let row_data = &mut data[start..start + hidden];
            let mean = row_data.iter().copied().sum::<f32>() / hidden as f32;
            let var = row_data
                .iter()
                .map(|value| {
                    let centered = *value - mean;
                    centered * centered
                })
                .sum::<f32>()
                / hidden as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for i in 0..hidden {
                row_data[i] = (row_data[i] - mean) * inv * weight[i] + bias[i];
            }
        }
        Ok(())
    }
}

#[derive(Copy, Clone)]
enum BLayout {
    RowMajorKn,
    RowMajorNkTransposed,
}

struct CpuProvider;

impl KernelProvider for CpuProvider {
    fn name(&self) -> &'static str {
        "cpu-accelerate"
    }

    fn matmul(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        b_layout: BLayout,
        c: &mut [f32],
    ) -> Result<()> {
        ensure!(a.len() == m * k, "matmul A shape mismatch");
        ensure!(b.len() == n * k, "matmul B shape mismatch");
        ensure!(c.len() == m * n, "matmul C shape mismatch");
        matmul_impl(m, n, k, a, b, b_layout, c);
        Ok(())
    }
}

pub(crate) struct MetalProvider {
    context: metal_backend::MpsGraphContext,
    block_contexts: HashMap<&'static str, Box<dyn Any + Send>>,
    dtype: Precision,
    execution: MetalExecutionConfig,
}

impl MetalProvider {
    #[cfg(target_os = "macos")]
    pub(crate) fn sweep_idle_plans(&mut self, idle_ms: f64) -> u64 {
        self.block_contexts
            .values_mut()
            .map(|context| {
                if let Some(context) = context.downcast_mut::<modernbert::MetalContext>() {
                    context.sweep_idle_plans(idle_ms)
                } else if let Some(context) = context.downcast_mut::<qwen3::MetalContext>() {
                    context.sweep_idle_plans(idle_ms)
                } else {
                    0
                }
            })
            .sum()
    }

    #[cfg(test)]
    fn new(dtype: Precision) -> Result<Self> {
        Self::new_with_config(
            dtype,
            MetalExecutionConfig {
                execution: Execution::Lazy,
                package_root: None,
                f16_projections: false,
            },
        )
    }

    pub(crate) fn new_with_config(
        dtype: Precision,
        execution: MetalExecutionConfig,
    ) -> Result<Self> {
        Ok(Self {
            context: metal_backend::MpsGraphContext::new_with_config(execution.clone())?,
            block_contexts: HashMap::new(),
            dtype,
            execution,
        })
    }
}

impl KernelProvider for MetalProvider {
    fn name(&self) -> &'static str {
        match self.dtype {
            Precision::F32 => "metal-mpsgraph-resident-encoder-fp32",
            Precision::F16 => "metal-mpsgraph-resident-encoder-f16",
        }
    }

    fn matmul(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        b_layout: BLayout,
        c: &mut [f32],
    ) -> Result<()> {
        ensure!(a.len() == m * k, "matmul A shape mismatch");
        ensure!(b.len() == n * k, "matmul B shape mismatch");
        ensure!(c.len() == m * n, "matmul C shape mismatch");
        self.context
            .matmul(m, n, k, a, b, b_layout, c, false, self.dtype)
    }

    fn matmul_static_rhs(
        &mut self,
        m: usize,
        n: usize,
        k: usize,
        a: &[f32],
        b: &[f32],
        b_layout: BLayout,
        c: &mut [f32],
    ) -> Result<()> {
        ensure!(a.len() == m * k, "matmul A shape mismatch");
        ensure!(b.len() == n * k, "matmul B shape mismatch");
        ensure!(c.len() == m * n, "matmul C shape mismatch");
        self.context
            .matmul(m, n, k, a, b, b_layout, c, true, self.dtype)
    }

    fn block_forward(&mut self, request: BlockForwardRequest<'_>) -> Result<bool> {
        if !self.block_contexts.contains_key(request.family) {
            let context =
                (request.create_context)(self.dtype, self.execution.clone(), BlockBackend::Metal)?;
            self.block_contexts.insert(request.family, context);
        }
        let context = self
            .block_contexts
            .get_mut(request.family)
            .expect("block context inserted above");
        (request.run)(context.as_mut())?;
        Ok(true)
    }
}

#[cfg(target_os = "macos")]
mod metal_backend {
    use std::ffi::{c_char, c_void, CStr, CString};
    use std::ptr::NonNull;

    use anyhow::{bail, ensure, Result};

    use super::{
        decode_f16_bits, encode_f16_bits, BLayout, EncoderLayer, Execution, MetalExecutionConfig,
        Precision,
    };

    #[repr(C)]
    struct SynapseMpsEncoderLayerParams {
        query_weight: *const c_void,
        query_bias: *const c_void,
        key_weight: *const c_void,
        key_bias: *const c_void,
        value_weight: *const c_void,
        value_bias: *const c_void,
        attention_output_weight: *const c_void,
        attention_output_bias: *const c_void,
        attention_ln_weight: *const c_void,
        attention_ln_bias: *const c_void,
        intermediate_weight: *const c_void,
        intermediate_bias: *const c_void,
        output_weight: *const c_void,
        output_bias: *const c_void,
        output_ln_weight: *const c_void,
        output_ln_bias: *const c_void,
    }

    #[repr(i32)]
    #[derive(Copy, Clone)]
    enum SynapseMpsDType {
        Float32 = 0,
        Float16 = 1,
    }

    impl From<Precision> for SynapseMpsDType {
        fn from(value: Precision) -> Self {
            match value {
                Precision::F32 => Self::Float32,
                Precision::F16 => Self::Float16,
            }
        }
    }

    pub struct MpsGraphContext {
        raw: NonNull<c_void>,
        execution: MetalExecutionConfig,
    }

    // MPSGraph contexts are used serially behind the engine's model mutex.
    unsafe impl Send for MpsGraphContext {}

    impl MpsGraphContext {
        pub fn new_with_config(execution: MetalExecutionConfig) -> Result<Self> {
            let raw = unsafe { synapse_mps_context_new() };
            let raw = NonNull::new(raw).ok_or_else(last_error)?;
            Ok(Self { raw, execution })
        }

        #[allow(clippy::too_many_arguments)]
        pub fn matmul(
            &mut self,
            m: usize,
            n: usize,
            k: usize,
            a: &[f32],
            b: &[f32],
            b_layout: BLayout,
            c: &mut [f32],
            cache_rhs: bool,
            dtype: Precision,
        ) -> Result<()> {
            let b_is_row_major_nk = match b_layout {
                BLayout::RowMajorKn => 0,
                BLayout::RowMajorNkTransposed => 1,
            };
            let ffi_dtype = SynapseMpsDType::from(dtype) as i32;
            let status = match dtype {
                Precision::F32 => unsafe {
                    synapse_mps_matmul(
                        self.raw.as_ptr(),
                        m as u64,
                        n as u64,
                        k as u64,
                        a.as_ptr().cast(),
                        b.as_ptr().cast(),
                        ffi_dtype,
                        b_is_row_major_nk,
                        c.as_mut_ptr().cast(),
                        i32::from(cache_rhs),
                    )
                },
                Precision::F16 => {
                    let a_half = encode_f16_bits(a);
                    let b_half = encode_f16_bits(b);
                    let mut output_half = vec![0u16; c.len()];
                    let status = unsafe {
                        synapse_mps_matmul(
                            self.raw.as_ptr(),
                            m as u64,
                            n as u64,
                            k as u64,
                            a_half.as_ptr().cast(),
                            b_half.as_ptr().cast(),
                            ffi_dtype,
                            b_is_row_major_nk,
                            output_half.as_mut_ptr().cast(),
                            i32::from(cache_rhs),
                        )
                    };
                    if status == 0 {
                        c.copy_from_slice(&decode_f16_bits(&output_half));
                    }
                    status
                }
            };
            if status != 0 {
                bail!(
                    "MPSGraph matmul failed with status {status}: {}",
                    last_error()
                );
            }
            Ok(())
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encoder_forward(
            &mut self,
            hidden_states: &mut [f32],
            attention_mask: &[u8],
            batch: usize,
            seq: usize,
            hidden: usize,
            heads: usize,
            intermediate: usize,
            layer_norm_eps: f32,
            layers: &[EncoderLayer],
            dtype: Precision,
        ) -> Result<()> {
            ensure!(
                batch > 0 && seq > 0 && hidden > 0 && heads > 0 && intermediate > 0,
                "encoder dimensions must be non-zero"
            );
            ensure!(
                hidden.is_multiple_of(heads),
                "hidden size must divide heads"
            );
            ensure!(
                hidden_states.len() == batch * seq * hidden,
                "encoder hidden shape mismatch"
            );
            ensure!(
                attention_mask.len() == batch * seq,
                "encoder mask shape mismatch"
            );
            ensure!(!layers.is_empty(), "encoder requires at least one layer");

            let hidden_hidden = hidden * hidden;
            let intermediate_hidden = intermediate * hidden;
            let hidden_intermediate = hidden * intermediate;
            for (index, layer) in layers.iter().enumerate() {
                ensure!(
                    layer.query.weight.data.len() == hidden_hidden
                        && layer.key.weight.data.len() == hidden_hidden
                        && layer.value.weight.data.len() == hidden_hidden
                        && layer.attention_output.weight.data.len() == hidden_hidden,
                    "encoder layer {index} attention weight shape mismatch"
                );
                ensure!(
                    layer.query.bias.len() == hidden
                        && layer.key.bias.len() == hidden
                        && layer.value.bias.len() == hidden
                        && layer.attention_output.bias.len() == hidden
                        && layer.attention_ln_weight.len() == hidden
                        && layer.attention_ln_bias.len() == hidden
                        && layer.output_ln_weight.len() == hidden
                        && layer.output_ln_bias.len() == hidden,
                    "encoder layer {index} hidden vector shape mismatch"
                );
                ensure!(
                    layer.intermediate.weight.data.len() == intermediate_hidden
                        && layer.intermediate.bias.len() == intermediate,
                    "encoder layer {index} intermediate shape mismatch"
                );
                ensure!(
                    layer.output.weight.data.len() == hidden_intermediate
                        && layer.output.bias.len() == hidden,
                    "encoder layer {index} output shape mismatch"
                );
            }

            let additive_mask: Vec<f32> = attention_mask
                .iter()
                .map(|&mask| if mask == 0 { -10_000.0 } else { 0.0 })
                .collect();
            let params: Vec<SynapseMpsEncoderLayerParams> = match dtype {
                Precision::F32 => layers
                    .iter()
                    .map(|layer| SynapseMpsEncoderLayerParams {
                        query_weight: layer.query.weight.data.as_ptr().cast(),
                        query_bias: layer.query.bias.as_slice().as_ptr().cast(),
                        key_weight: layer.key.weight.data.as_ptr().cast(),
                        key_bias: layer.key.bias.as_slice().as_ptr().cast(),
                        value_weight: layer.value.weight.data.as_ptr().cast(),
                        value_bias: layer.value.bias.as_slice().as_ptr().cast(),
                        attention_output_weight: layer.attention_output.weight.data.as_ptr().cast(),
                        attention_output_bias: layer
                            .attention_output
                            .bias
                            .as_slice()
                            .as_ptr()
                            .cast(),
                        attention_ln_weight: layer.attention_ln_weight.as_slice().as_ptr().cast(),
                        attention_ln_bias: layer.attention_ln_bias.as_slice().as_ptr().cast(),
                        intermediate_weight: layer.intermediate.weight.data.as_ptr().cast(),
                        intermediate_bias: layer.intermediate.bias.as_slice().as_ptr().cast(),
                        output_weight: layer.output.weight.data.as_ptr().cast(),
                        output_bias: layer.output.bias.as_slice().as_ptr().cast(),
                        output_ln_weight: layer.output_ln_weight.as_slice().as_ptr().cast(),
                        output_ln_bias: layer.output_ln_bias.as_slice().as_ptr().cast(),
                    })
                    .collect(),
                Precision::F16 => layers
                    .iter()
                    .map(|layer| {
                        Ok(SynapseMpsEncoderLayerParams {
                            query_weight: layer.query.weight.metal_f16_bits()?.as_ptr().cast(),
                            query_bias: layer.query.bias.metal_f16_bits()?.as_ptr().cast(),
                            key_weight: layer.key.weight.metal_f16_bits()?.as_ptr().cast(),
                            key_bias: layer.key.bias.metal_f16_bits()?.as_ptr().cast(),
                            value_weight: layer.value.weight.metal_f16_bits()?.as_ptr().cast(),
                            value_bias: layer.value.bias.metal_f16_bits()?.as_ptr().cast(),
                            attention_output_weight: layer
                                .attention_output
                                .weight
                                .metal_f16_bits()?
                                .as_ptr()
                                .cast(),
                            attention_output_bias: layer
                                .attention_output
                                .bias
                                .metal_f16_bits()?
                                .as_ptr()
                                .cast(),
                            attention_ln_weight: layer
                                .attention_ln_weight
                                .metal_f16_bits()?
                                .as_ptr()
                                .cast(),
                            attention_ln_bias: layer
                                .attention_ln_bias
                                .metal_f16_bits()?
                                .as_ptr()
                                .cast(),
                            intermediate_weight: layer
                                .intermediate
                                .weight
                                .metal_f16_bits()?
                                .as_ptr()
                                .cast(),
                            intermediate_bias: layer
                                .intermediate
                                .bias
                                .metal_f16_bits()?
                                .as_ptr()
                                .cast(),
                            output_weight: layer.output.weight.metal_f16_bits()?.as_ptr().cast(),
                            output_bias: layer.output.bias.metal_f16_bits()?.as_ptr().cast(),
                            output_ln_weight: layer
                                .output_ln_weight
                                .metal_f16_bits()?
                                .as_ptr()
                                .cast(),
                            output_ln_bias: layer.output_ln_bias.metal_f16_bits()?.as_ptr().cast(),
                        })
                    })
                    .collect::<Result<_>>()?,
            };
            let ffi_dtype = SynapseMpsDType::from(dtype) as i32;
            if matches!(self.execution.execution, Execution::Explicit) {
                let package = self.execution.package_path(batch, seq);
                let load_package = package.as_ref().is_some_and(|path| path.exists());
                let package_c = package
                    .as_ref()
                    .map(|path| CString::new(path.to_string_lossy().as_bytes()))
                    .transpose()?;
                let mut prepare_wall_s = 0.0;
                let mut specialize_wall_s = 0.0;
                let mut serialize_wall_s = 0.0;
                let prepare_status = unsafe {
                    synapse_mps_prepare_encoder(
                        self.raw.as_ptr(),
                        batch as u64,
                        seq as u64,
                        hidden as u64,
                        heads as u64,
                        intermediate as u64,
                        layers.len() as u64,
                        layer_norm_eps,
                        ffi_dtype,
                        0,
                        package_c
                            .as_ref()
                            .map_or(std::ptr::null(), |path| path.as_ptr()),
                        i32::from(load_package),
                        0,
                        &mut prepare_wall_s,
                        &mut specialize_wall_s,
                        &mut serialize_wall_s,
                    )
                };
                if prepare_status != 0 {
                    bail!(
                        "MPSGraph encoder preparation failed with status {prepare_status}: {}",
                        last_error()
                    );
                }
                eprintln!(
                    "Metal executable {} {}x{}: prepare={prepare_wall_s:.6}s specialize={specialize_wall_s:.6}s serialize={serialize_wall_s:.6}s",
                    if load_package { "loaded" } else { "compiled" }, batch, seq
                );
            }
            let status = match dtype {
                Precision::F32 => {
                    let mut output = vec![0.0f32; hidden_states.len()];
                    let status = unsafe {
                        synapse_mps_encoder_forward(
                            self.raw.as_ptr(),
                            batch as u64,
                            seq as u64,
                            hidden as u64,
                            heads as u64,
                            intermediate as u64,
                            layers.len() as u64,
                            layer_norm_eps,
                            ffi_dtype,
                            hidden_states.as_ptr().cast(),
                            additive_mask.as_ptr(),
                            output.as_mut_ptr().cast(),
                            params.as_ptr(),
                        )
                    };
                    if status == 0 {
                        hidden_states.copy_from_slice(&output);
                    }
                    status
                }
                Precision::F16 => {
                    let input_half = encode_f16_bits(hidden_states);
                    let mut output_half = vec![0u16; hidden_states.len()];
                    let status = unsafe {
                        synapse_mps_encoder_forward(
                            self.raw.as_ptr(),
                            batch as u64,
                            seq as u64,
                            hidden as u64,
                            heads as u64,
                            intermediate as u64,
                            layers.len() as u64,
                            layer_norm_eps,
                            ffi_dtype,
                            input_half.as_ptr().cast(),
                            additive_mask.as_ptr(),
                            output_half.as_mut_ptr().cast(),
                            params.as_ptr(),
                        )
                    };
                    if status == 0 {
                        hidden_states.copy_from_slice(&decode_f16_bits(&output_half));
                    }
                    status
                }
            };
            if status != 0 {
                bail!(
                    "MPSGraph encoder forward failed with status {status}: {}",
                    last_error()
                );
            }
            Ok(())
        }
    }

    impl Drop for MpsGraphContext {
        fn drop(&mut self) {
            unsafe { synapse_mps_context_free(self.raw.as_ptr()) }
        }
    }

    fn last_error() -> anyhow::Error {
        unsafe {
            let raw = synapse_mps_last_error();
            if raw.is_null() {
                return anyhow::anyhow!("unknown MPSGraph error");
            }
            let message = CStr::from_ptr(raw).to_string_lossy();
            if message.is_empty() {
                anyhow::anyhow!("unknown MPSGraph error")
            } else {
                anyhow::anyhow!(message.into_owned())
            }
        }
    }

    unsafe extern "C" {
        fn synapse_mps_context_new() -> *mut c_void;
        fn synapse_mps_context_free(context: *mut c_void);
        fn synapse_mps_matmul(
            context: *mut c_void,
            m: u64,
            n: u64,
            k: u64,
            a: *const c_void,
            b: *const c_void,
            dtype: i32,
            b_is_row_major_nk: i32,
            c: *mut c_void,
            cache_rhs: i32,
        ) -> i32;
        fn synapse_mps_prepare_encoder(
            context: *mut c_void,
            batch: u64,
            seq: u64,
            hidden: u64,
            heads: u64,
            intermediate: u64,
            layer_count: u64,
            layer_norm_eps: f32,
            dtype: i32,
            optimization_level: i32,
            package_path: *const c_char,
            load_package: i32,
            append_package: i32,
            prepare_wall_s: *mut f64,
            specialize_wall_s: *mut f64,
            serialize_wall_s: *mut f64,
        ) -> i32;
        fn synapse_mps_encoder_forward(
            context: *mut c_void,
            batch: u64,
            seq: u64,
            hidden: u64,
            heads: u64,
            intermediate: u64,
            layer_count: u64,
            layer_norm_eps: f32,
            dtype: i32,
            input: *const c_void,
            additive_mask: *const f32,
            output: *mut c_void,
            layers: *const SynapseMpsEncoderLayerParams,
        ) -> i32;
        fn synapse_mps_last_error() -> *const c_char;
    }
}

#[cfg(not(target_os = "macos"))]
mod metal_backend {
    use anyhow::{bail, Result};

    use super::{BLayout, EncoderLayer, Precision};

    pub struct MpsGraphContext;

    impl MpsGraphContext {
        pub fn new_with_config(_execution: super::MetalExecutionConfig) -> Result<Self> {
            bail!("Metal MPSGraph provider is only available on macOS")
        }

        #[allow(clippy::too_many_arguments)]
        pub fn matmul(
            &mut self,
            _m: usize,
            _n: usize,
            _k: usize,
            _a: &[f32],
            _b: &[f32],
            _b_layout: BLayout,
            _c: &mut [f32],
            _cache_rhs: bool,
            _dtype: Precision,
        ) -> Result<()> {
            bail!("Metal MPSGraph provider is only available on macOS")
        }

        #[allow(clippy::too_many_arguments)]
        pub fn encoder_forward(
            &mut self,
            _hidden_states: &mut [f32],
            _attention_mask: &[u8],
            _batch: usize,
            _seq: usize,
            _hidden: usize,
            _heads: usize,
            _intermediate: usize,
            _layer_norm_eps: f32,
            _layers: &[EncoderLayer],
            _dtype: Precision,
        ) -> Result<()> {
            bail!("Metal MPSGraph provider is only available on macOS")
        }
    }
}

#[cfg(target_os = "macos")]
fn matmul_impl(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    b_layout: BLayout,
    c: &mut [f32],
) {
    use std::os::raw::c_int;

    const CBLAS_ROW_MAJOR: c_int = 101;
    const CBLAS_NO_TRANS: c_int = 111;
    const CBLAS_TRANS: c_int = 112;

    #[link(name = "Accelerate", kind = "framework")]
    unsafe extern "C" {
        fn cblas_sgemm(
            order: c_int,
            trans_a: c_int,
            trans_b: c_int,
            m: c_int,
            n: c_int,
            k: c_int,
            alpha: f32,
            a: *const f32,
            lda: c_int,
            b: *const f32,
            ldb: c_int,
            beta: f32,
            c: *mut f32,
            ldc: c_int,
        );
    }

    let trans_b = match b_layout {
        BLayout::RowMajorKn => CBLAS_NO_TRANS,
        BLayout::RowMajorNkTransposed => CBLAS_TRANS,
    };
    let ldb = match b_layout {
        BLayout::RowMajorKn => n,
        BLayout::RowMajorNkTransposed => k,
    } as c_int;

    unsafe {
        cblas_sgemm(
            CBLAS_ROW_MAJOR,
            CBLAS_NO_TRANS,
            trans_b,
            m as c_int,
            n as c_int,
            k as c_int,
            1.0,
            a.as_ptr(),
            k as c_int,
            b.as_ptr(),
            ldb,
            0.0,
            c.as_mut_ptr(),
            n as c_int,
        );
    }
}

#[cfg(not(target_os = "macos"))]
fn matmul_impl(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    b: &[f32],
    b_layout: BLayout,
    c: &mut [f32],
) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for p in 0..k {
                let b_value = match b_layout {
                    BLayout::RowMajorKn => b[p * n + j],
                    BLayout::RowMajorNkTransposed => b[j * k + p],
                };
                sum += a[i * k + p] * b_value;
            }
            c[i * n + j] = sum;
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Tensor {
    pub(crate) dtype: TensorDType,
    pub(crate) shape: Vec<usize>,
    pub(crate) strides: Vec<usize>,
    pub(crate) data: Vec<f32>,
    pub(crate) metal_f16_bits: Option<Vec<u16>>,
    /// Set while this is a weight that has not been converted for host use.
    source: Option<MappedTensor>,
}

#[derive(Copy, Clone, Debug)]
pub(crate) enum TensorDType {
    F32,
}

#[derive(Clone, Debug)]
struct ParamVector {
    values: Vec<f32>,
    metal_f16_bits: Option<Vec<u16>>,
}

impl ParamVector {
    fn load(source: &MappedTensor, precision: Precision) -> Result<Self> {
        ensure!(
            source.shape().len() == 1,
            "expected vector tensor, got {:?}",
            source.shape()
        );
        let values = source.values().into_vec();
        Ok(Self {
            metal_f16_bits: matches!(precision, Precision::F16).then(|| encode_f16_bits(&values)),
            values,
        })
    }

    fn len(&self) -> usize {
        self.values.len()
    }

    fn as_slice(&self) -> &[f32] {
        &self.values
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    fn metal_f16_bits(&self) -> Result<&[u16]> {
        self.metal_f16_bits
            .as_deref()
            .context("f16 mirror missing for Metal parameter")
    }
}

impl Tensor {
    pub(crate) fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = shape.iter().product::<usize>();
        ensure!(
            expected == data.len(),
            "tensor data length {} does not match shape {:?}",
            data.len(),
            shape
        );
        Ok(Self {
            dtype: TensorDType::F32,
            strides: row_major_strides(&shape),
            shape,
            data,
            metal_f16_bits: None,
            source: None,
        })
    }

    /// A weight whose shape is known and whose values stay in the mapped file.
    pub(crate) fn mapped(source: &MappedTensor) -> Self {
        Self {
            dtype: TensorDType::F32,
            strides: row_major_strides(source.shape()),
            shape: source.shape().to_vec(),
            data: Vec::new(),
            metal_f16_bits: None,
            source: Some(source.clone()),
        }
    }

    /// Where a weight lies that was not converted for host use.
    pub(crate) fn source(&self) -> Result<&MappedTensor> {
        self.source
            .as_ref()
            .context("weight is not in a mapped file")
    }

    /// Convert a mapped weight into the one form that its provider reads.
    pub(crate) fn load_host(&mut self, form: Precision) {
        let Some(source) = self.source.take() else {
            return;
        };
        match form {
            Precision::F32 => self.data = source.values().into_vec(),
            Precision::F16 => self.metal_f16_bits = Some(source.f16_bits().into_vec()),
        }
    }

    /// The f32 values, or an error if this weight has none in host memory.
    pub(crate) fn values(&self) -> Result<&[f32]> {
        ensure!(
            self.data.len() == self.shape.iter().product::<usize>(),
            "f32 values missing for tensor {:?}",
            self.shape
        );
        Ok(&self.data)
    }

    pub(crate) fn zeros(shape: Vec<usize>) -> Self {
        let len = shape.iter().product::<usize>();
        Self {
            dtype: TensorDType::F32,
            strides: row_major_strides(&shape),
            shape,
            data: vec![0.0; len],
            metal_f16_bits: None,
            source: None,
        }
    }

    pub(crate) fn dim(&self, index: usize) -> usize {
        self.shape[index]
    }

    #[cfg_attr(not(target_os = "macos"), allow(dead_code))]
    pub(crate) fn metal_f16_bits(&self) -> Result<&[u16]> {
        self.metal_f16_bits
            .as_deref()
            .context("f16 mirror missing for Metal tensor")
    }

    pub(crate) fn matrix_shape(&self) -> Result<(usize, usize)> {
        self.ensure_f32_contiguous()?;
        ensure!(
            self.shape.len() == 2,
            "expected matrix tensor, got {:?}",
            self.shape
        );
        Ok((self.shape[0], self.shape[1]))
    }

    pub(crate) fn ensure_f32_contiguous(&self) -> Result<()> {
        ensure!(
            matches!(self.dtype, TensorDType::F32),
            "only f32 tensors are executable"
        );
        ensure!(
            self.strides == row_major_strides(&self.shape),
            "only contiguous row-major tensors are executable"
        );
        Ok(())
    }
}

pub(crate) fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    let mut stride = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = stride;
        stride *= shape[i];
    }
    strides
}

pub(crate) fn encode_f16_bits(values: &[f32]) -> Vec<u16> {
    values
        .iter()
        .map(|&value| half::f16::from_f32(value).to_bits())
        .collect()
}

#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn decode_f16_bits(values: &[u16]) -> Vec<f32> {
    values
        .iter()
        .map(|&value| half::f16::from_bits(value).to_f32())
        .collect()
}

#[derive(Deserialize)]
struct BertConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    vocab_size: usize,
    max_position_embeddings: usize,
    #[serde(default = "default_type_vocab_size")]
    type_vocab_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    layer_norm_eps: f32,
    #[serde(default = "default_hidden_act")]
    hidden_act: String,
    #[serde(default)]
    pad_token_id: u32,
}

fn default_type_vocab_size() -> usize {
    2
}

fn default_layer_norm_eps() -> f32 {
    1e-12
}

fn default_hidden_act() -> String {
    "gelu".to_string()
}

struct BertModel {
    config: BertConfig,
    embeddings: Embeddings,
    layers: Vec<EncoderLayer>,
}

struct Embeddings {
    /// Read row by row from the mapped file.
    word: MappedTensor,
    position: Tensor,
    token_type: Tensor,
    layer_norm_weight: ParamVector,
    layer_norm_bias: ParamVector,
}

struct EncoderLayer {
    query: Linear,
    key: Linear,
    value: Linear,
    attention_output: Linear,
    attention_ln_weight: ParamVector,
    attention_ln_bias: ParamVector,
    intermediate: Linear,
    output: Linear,
    output_ln_weight: ParamVector,
    output_ln_bias: ParamVector,
}

struct Linear {
    weight: Tensor,
    bias: ParamVector,
}

impl BertModel {
    fn load(path: &Path, precision: Precision) -> Result<Self> {
        let model_root = resolve_model_root(path)?;
        let config_path = model_root.join("config.json");
        let config: BertConfig = serde_json::from_str(
            &fs::read_to_string(&config_path)
                .with_context(|| format!("read config {}", config_path.display()))?,
        )
        .with_context(|| format!("parse config {}", config_path.display()))?;
        ensure!(
            config.hidden_act == "gelu" || config.hidden_act == "gelu_new",
            "unsupported hidden_act {}",
            config.hidden_act
        );
        ensure!(
            config
                .hidden_size
                .is_multiple_of(config.num_attention_heads),
            "hidden size must divide heads"
        );

        let checkpoint = Checkpoint::open(&safetensor_files(&model_root, path)?)?;
        let param = |name: &str| ParamVector::load(checkpoint.get(name)?, precision);
        let linear = |prefix: &str| -> Result<Linear> {
            let source = checkpoint.get(&format!("{prefix}.weight"))?;
            let mut weight = Tensor::new(source.shape().to_vec(), source.values().into_vec())?;
            if matches!(precision, Precision::F16) {
                weight.metal_f16_bits = Some(source.f16_bits().into_vec());
            }
            let bias = param(&format!("{prefix}.bias"))?;
            Ok(Linear { weight, bias })
        };
        let table = |name: &str| -> Result<Tensor> {
            let source = checkpoint.get(name)?;
            Tensor::new(source.shape().to_vec(), source.values().into_vec())
        };
        let embeddings = Embeddings {
            word: checkpoint.get("embeddings.word_embeddings.weight")?.clone(),
            position: table("embeddings.position_embeddings.weight")?,
            token_type: table("embeddings.token_type_embeddings.weight")?,
            layer_norm_weight: param("embeddings.LayerNorm.weight")?,
            layer_norm_bias: param("embeddings.LayerNorm.bias")?,
        };
        ensure!(
            embeddings.word.shape() == [config.vocab_size, config.hidden_size],
            "word embedding shape {:?} does not match config",
            embeddings.word.shape()
        );
        ensure!(
            embeddings.position.dim(0) >= config.max_position_embeddings.min(512),
            "position embedding table unexpectedly short"
        );
        ensure!(
            embeddings.token_type.dim(0) >= config.type_vocab_size.min(1),
            "token type embedding table unexpectedly short"
        );

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for layer_index in 0..config.num_hidden_layers {
            let prefix = format!("encoder.layer.{layer_index}");
            layers.push(EncoderLayer {
                query: linear(&format!("{prefix}.attention.self.query"))?,
                key: linear(&format!("{prefix}.attention.self.key"))?,
                value: linear(&format!("{prefix}.attention.self.value"))?,
                attention_output: linear(&format!("{prefix}.attention.output.dense"))?,
                attention_ln_weight: param(&format!("{prefix}.attention.output.LayerNorm.weight"))?,
                attention_ln_bias: param(&format!("{prefix}.attention.output.LayerNorm.bias"))?,
                intermediate: linear(&format!("{prefix}.intermediate.dense"))?,
                output: linear(&format!("{prefix}.output.dense"))?,
                output_ln_weight: param(&format!("{prefix}.output.LayerNorm.weight"))?,
                output_ln_bias: param(&format!("{prefix}.output.LayerNorm.bias"))?,
            });
        }

        Ok(Self {
            config,
            embeddings,
            layers,
        })
    }

    fn embed_ids(
        &self,
        provider: &mut dyn KernelProvider,
        sequences: &[Vec<u32>],
        shape: Option<BatchShape>,
    ) -> Result<Vec<Vec<f32>>> {
        let real_batch = sequences.len();
        ensure!(real_batch > 0, "MiniLM batch must not be empty");
        ensure!(
            sequences.iter().all(|ids| !ids.is_empty()),
            "MiniLM token sequences must not be empty"
        );
        let real_seq = sequences.iter().map(Vec::len).max().unwrap_or(1).max(1);
        let target = shape.unwrap_or(BatchShape {
            batch: real_batch,
            seq: real_seq,
        });
        ensure!(
            target.batch >= real_batch && target.seq >= real_seq,
            "MiniLM target shape {}x{} does not cover input {}x{}",
            target.batch,
            target.seq,
            real_batch,
            real_seq
        );
        let (batch, seq) = (target.batch, target.seq);
        let mut input_ids = vec![self.config.pad_token_id; batch * seq];
        let mut attention_mask = vec![0u8; batch * seq];
        for (row, ids) in sequences.iter().enumerate() {
            for (col, &id) in ids.iter().enumerate() {
                input_ids[row * seq + col] = id;
                attention_mask[row * seq + col] = 1;
            }
        }

        let hidden = self.forward(provider, &input_ids, &attention_mask, batch, seq)?;
        if let Some(mut pooled) = provider.take_pooled_output() {
            ensure!(
                pooled.len() == batch
                    && pooled
                        .iter()
                        .all(|row| row.len() == self.config.hidden_size),
                "provider returned pooled vectors with the wrong shape"
            );
            pooled.truncate(real_batch);
            return Ok(pooled);
        }
        let mut pooled = mean_pool_l2(
            &hidden,
            &attention_mask,
            batch,
            seq,
            self.config.hidden_size,
        );
        pooled.truncate(real_batch);
        Ok(pooled)
    }

    fn forward(
        &self,
        provider: &mut dyn KernelProvider,
        input_ids: &[u32],
        attention_mask: &[u8],
        batch: usize,
        seq: usize,
    ) -> Result<Tensor> {
        let hidden = self.config.hidden_size;
        let heads = self.config.num_attention_heads;
        let rows = batch * seq;
        let mut x = Tensor::zeros(vec![batch, seq, hidden]);

        for b in 0..batch {
            for s in 0..seq {
                let token_id = input_ids[b * seq + s] as usize;
                ensure!(
                    token_id < self.config.vocab_size,
                    "token id {token_id} outside vocab"
                );
                ensure!(
                    s < self.embeddings.position.dim(0),
                    "position {s} outside position embeddings"
                );
                let out = (b * seq + s) * hidden;
                let row = &mut x.data[out..out + hidden];
                self.embeddings.word.row(token_id, row);
                for (h, value) in row.iter_mut().enumerate() {
                    *value += self.embeddings.position.data[s * hidden + h];
                    *value += self.embeddings.token_type.data[h];
                }
            }
        }
        provider.layer_norm(
            rows,
            hidden,
            &mut x.data,
            self.embeddings.layer_norm_weight.as_slice(),
            self.embeddings.layer_norm_bias.as_slice(),
            self.config.layer_norm_eps,
        )?;

        let mut run = |context: &mut dyn Any| {
            let context = context
                .downcast_mut::<MiniLmBlockContext>()
                .context("MiniLM provider returned the wrong block context type")?;
            context.last_pooled = context.graph.encoder_forward(
                &mut x.data,
                attention_mask,
                batch,
                seq,
                hidden,
                heads,
                self.config.intermediate_size,
                self.config.layer_norm_eps,
                &self.layers,
                context.precision,
            )?;
            Ok(())
        };
        if provider.block_forward(BlockForwardRequest {
            family: self.family_name(),
            create_context: new_minilm_block_context,
            run: &mut run,
        })? {
            return Ok(x);
        }

        encoder_layers_scalar_forward(
            provider,
            &mut x.data,
            attention_mask,
            batch,
            seq,
            hidden,
            heads,
            self.config.intermediate_size,
            self.config.layer_norm_eps,
            &self.layers,
        )?;
        Ok(x)
    }
}

impl ModelFamily for BertModel {
    fn family_name(&self) -> &'static str {
        "minilm"
    }

    fn output_dim(&self) -> usize {
        self.config.hidden_size
    }

    fn tokenizer_policy(&self) -> FamilyTokenizerPolicy {
        FamilyTokenizerPolicy {
            pad_token_id: self.config.pad_token_id,
            terminal_token_id: None,
        }
    }

    fn embed_batch(
        &self,
        provider: &mut dyn KernelProvider,
        sequences: &[Vec<u32>],
        shape: Option<BatchShape>,
    ) -> Result<Vec<Vec<f32>>> {
        self.embed_ids(provider, sequences, shape)
    }
}

fn new_minilm_block_context(
    precision: Precision,
    execution: MetalExecutionConfig,
    backend: BlockBackend,
) -> Result<Box<dyn Any + Send>> {
    let graph = match backend {
        BlockBackend::Metal => {
            MiniLmBlockGraph::Metal(metal_backend::MpsGraphContext::new_with_config(execution)?)
        }
    };
    Ok(Box::new(MiniLmBlockContext {
        graph,
        precision,
        last_pooled: None,
    }))
}

enum MiniLmBlockGraph {
    Metal(metal_backend::MpsGraphContext),
}

impl MiniLmBlockGraph {
    #[allow(clippy::too_many_arguments)]
    fn encoder_forward(
        &mut self,
        hidden_states: &mut [f32],
        attention_mask: &[u8],
        batch: usize,
        seq: usize,
        hidden: usize,
        heads: usize,
        intermediate: usize,
        layer_norm_eps: f32,
        layers: &[EncoderLayer],
        precision: Precision,
    ) -> Result<Option<Vec<Vec<f32>>>> {
        match self {
            Self::Metal(graph) => graph
                .encoder_forward(
                    hidden_states,
                    attention_mask,
                    batch,
                    seq,
                    hidden,
                    heads,
                    intermediate,
                    layer_norm_eps,
                    layers,
                    precision,
                )
                .map(|()| None),
        }
    }
}

struct MiniLmBlockContext {
    graph: MiniLmBlockGraph,
    precision: Precision,
    last_pooled: Option<Vec<Vec<f32>>>,
}

#[allow(clippy::too_many_arguments)]
fn encoder_layers_scalar_forward(
    provider: &mut dyn KernelProvider,
    hidden_states: &mut [f32],
    attention_mask: &[u8],
    batch: usize,
    seq: usize,
    hidden: usize,
    heads: usize,
    intermediate_size: usize,
    layer_norm_eps: f32,
    layers: &[EncoderLayer],
) -> Result<()> {
    let rows = batch * seq;
    let head_dim = hidden / heads;
    let mut current = hidden_states.to_vec();
    for layer in layers {
        let residual = current.clone();
        let q = layer.query.forward(provider, rows, hidden, &current)?;
        let k = layer.key.forward(provider, rows, hidden, &current)?;
        let v = layer.value.forward(provider, rows, hidden, &current)?;
        let context = self_attention(
            provider,
            &q,
            &k,
            &v,
            attention_mask,
            batch,
            seq,
            heads,
            head_dim,
        )?;
        let mut attention_out = layer
            .attention_output
            .forward(provider, rows, hidden, &context)?;
        for (value, residual_value) in attention_out.iter_mut().zip(residual) {
            *value += residual_value;
        }
        provider.layer_norm(
            rows,
            hidden,
            &mut attention_out,
            layer.attention_ln_weight.as_slice(),
            layer.attention_ln_bias.as_slice(),
            layer_norm_eps,
        )?;

        let residual = attention_out.clone();
        let mut intermediate =
            layer
                .intermediate
                .forward(provider, rows, hidden, &attention_out)?;
        for value in &mut intermediate {
            *value = gelu(*value);
        }
        let mut output = layer
            .output
            .forward(provider, rows, intermediate_size, &intermediate)?;
        for (value, residual_value) in output.iter_mut().zip(residual) {
            *value += residual_value;
        }
        provider.layer_norm(
            rows,
            hidden,
            &mut output,
            layer.output_ln_weight.as_slice(),
            layer.output_ln_bias.as_slice(),
            layer_norm_eps,
        )?;
        current = output;
    }
    hidden_states.copy_from_slice(&current);
    Ok(())
}

impl Linear {
    fn forward(
        &self,
        provider: &mut dyn KernelProvider,
        rows: usize,
        input: usize,
        values: &[f32],
    ) -> Result<Vec<f32>> {
        let (output, weight_input) = self.weight.matrix_shape()?;
        ensure!(
            weight_input == input,
            "linear input mismatch: weight expects {weight_input}, got {input}"
        );
        ensure!(self.bias.len() == output, "linear bias shape mismatch");
        let bias = self.bias.as_slice();
        ensure!(values.len() == rows * input, "linear values shape mismatch");
        let mut out = vec![0.0f32; rows * output];
        provider.matmul_static_rhs(
            rows,
            output,
            input,
            values,
            &self.weight.data,
            BLayout::RowMajorNkTransposed,
            &mut out,
        )?;
        for row in 0..rows {
            let start = row * output;
            for col in 0..output {
                out[start + col] += bias[col];
            }
        }
        Ok(out)
    }
}

#[allow(clippy::too_many_arguments)]
fn self_attention(
    provider: &mut dyn KernelProvider,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    attention_mask: &[u8],
    batch: usize,
    seq: usize,
    heads: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    let hidden = heads * head_dim;
    let mut context = vec![0.0f32; batch * seq * hidden];
    let scale = 1.0f32 / (head_dim as f32).sqrt();

    let mut q_head = vec![0.0f32; seq * head_dim];
    let mut k_head = vec![0.0f32; seq * head_dim];
    let mut v_head = vec![0.0f32; seq * head_dim];
    let mut scores = vec![0.0f32; seq * seq];
    let mut ctx_head = vec![0.0f32; seq * head_dim];

    for b in 0..batch {
        for head in 0..heads {
            for s in 0..seq {
                let source = (b * seq + s) * hidden + head * head_dim;
                let dest = s * head_dim;
                q_head[dest..dest + head_dim].copy_from_slice(&q[source..source + head_dim]);
                k_head[dest..dest + head_dim].copy_from_slice(&k[source..source + head_dim]);
                v_head[dest..dest + head_dim].copy_from_slice(&v[source..source + head_dim]);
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
            for query_pos in 0..seq {
                let row_start = query_pos * seq;
                let row = &mut scores[row_start..row_start + seq];
                for key_pos in 0..seq {
                    row[key_pos] *= scale;
                    if attention_mask[b * seq + key_pos] == 0 {
                        row[key_pos] = -10_000.0;
                    }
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
                &mut ctx_head,
            )?;
            for s in 0..seq {
                let source = s * head_dim;
                let dest = (b * seq + s) * hidden + head * head_dim;
                context[dest..dest + head_dim]
                    .copy_from_slice(&ctx_head[source..source + head_dim]);
            }
        }
    }
    Ok(context)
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

fn gelu(value: f32) -> f32 {
    0.5 * value * (1.0 + libm::erff(value * std::f32::consts::FRAC_1_SQRT_2))
}

fn mean_pool_l2(
    hidden: &Tensor,
    attention_mask: &[u8],
    batch: usize,
    seq: usize,
    hidden_size: usize,
) -> Vec<Vec<f32>> {
    let mut vectors = Vec::with_capacity(batch);
    for b in 0..batch {
        let mut vector = vec![0.0f32; hidden_size];
        let mut count = 0.0f32;
        for s in 0..seq {
            if attention_mask[b * seq + s] == 1 {
                count += 1.0;
                let start = (b * seq + s) * hidden_size;
                for (value, hidden_value) in vector
                    .iter_mut()
                    .zip(&hidden.data[start..start + hidden_size])
                {
                    *value += *hidden_value;
                }
            }
        }
        let denom = count.max(1.0);
        for value in &mut vector {
            *value /= denom;
        }
        normalize_l2(&mut vector);
        vectors.push(vector);
    }
    vectors
}

pub(crate) fn normalize_l2(vector: &mut [f32]) {
    let norm = vector
        .iter()
        .map(|value| value * value)
        .sum::<f32>()
        .sqrt()
        .max(1e-12);
    for value in vector {
        *value /= norm;
    }
}

/// The safetensors files holding a model: the file itself when `original_path`
/// names one, else `model.safetensors`, else every shard the index lists.
pub(crate) fn safetensor_files(model_root: &Path, original_path: &Path) -> Result<Vec<PathBuf>> {
    if original_path.is_file()
        && original_path.extension().and_then(|value| value.to_str()) == Some("safetensors")
    {
        return Ok(vec![original_path.to_path_buf()]);
    }

    let single_file = model_root.join("model.safetensors");
    if single_file.is_file() {
        return Ok(vec![single_file]);
    }

    let index_file = model_root.join("model.safetensors.index.json");
    if index_file.is_file() {
        #[derive(Deserialize)]
        struct SafetensorsIndex {
            weight_map: HashMap<String, String>,
        }
        let index: SafetensorsIndex = serde_json::from_str(
            &fs::read_to_string(&index_file)
                .with_context(|| format!("read safetensors index {}", index_file.display()))?,
        )
        .with_context(|| format!("parse safetensors index {}", index_file.display()))?;
        let unique_files: HashSet<_> = index.weight_map.into_values().collect();
        return Ok(unique_files
            .into_iter()
            .map(|shard| model_root.join(shard))
            .collect());
    }

    bail!(
        "could not find model.safetensors or model.safetensors.index.json under {}",
        model_root.display()
    )
}

/// Converts every f32, f16 and bf16 tensor in one safetensors file's bytes.
/// Other dtypes are skipped. The bytes may be a read buffer or a file mapping;
/// the returned tensors own copies, so the caller may release `bytes` after.
pub(crate) fn tensors_from_safetensors_bytes(
    path: &Path,
    bytes: &[u8],
) -> Result<HashMap<String, Tensor>> {
    let safetensors = SafeTensors::deserialize(bytes)
        .map_err(|error| anyhow::anyhow!("load safetensors {}: {error}", path.display()))?;
    let mut tensors = HashMap::new();
    for name in safetensors.names() {
        let view = safetensors
            .tensor(name)
            .map_err(|error| anyhow::anyhow!("read tensor {name}: {error}"))?;
        if matches!(
            view.dtype(),
            SafeDtype::F32 | SafeDtype::F16 | SafeDtype::BF16
        ) {
            tensors.insert(
                name.to_string(),
                tensor_from_view(view.dtype(), view.shape(), view.data())?,
            );
        }
    }
    Ok(tensors)
}

fn tensor_from_view(dtype: SafeDtype, shape: &[usize], bytes: &[u8]) -> Result<Tensor> {
    let stored = Stored::from_dtype(dtype).with_context(|| {
        format!("unsupported safetensor dtype {dtype:?}; expected f32/f16/bf16")
    })?;
    let mut values = vec![0.0; shape.iter().product()];
    stored.widen(bytes, &mut values);
    let mut tensor = Tensor::new(shape.to_vec(), values)?;
    if matches!(dtype, SafeDtype::F16) {
        tensor.metal_f16_bits = Some(
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|chunk| u16::from_le_bytes(*chunk))
                .collect(),
        );
    }
    Ok(tensor)
}

pub(crate) fn resolve_model_root(path: &Path) -> Result<PathBuf> {
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    if path.extension().and_then(|value| value.to_str()) == Some("safetensors") {
        return path
            .parent()
            .map(Path::to_path_buf)
            .context("model file has no parent directory");
    }
    bail!(
        "model path {} is neither a directory nor a safetensors file",
        path.display()
    )
}

pub(crate) fn load_catalog_family(
    path: &Path,
    model: &serde_json::Value,
) -> Result<Box<dyn ModelFamily>> {
    match model["architecture"]["family"].as_str() {
        Some("modernbert") => modernbert::load_catalog(path, model),
        Some("qwen3") => qwen3::load_catalog(path, model),
        _ => bail!("model_unsupported"),
    }
}

pub(crate) fn pad_sequences(
    sequences: &[Vec<u32>],
    shape: BatchShape,
    pad: u32,
) -> Result<(Vec<u32>, Vec<u8>)> {
    ensure!(
        sequences.len() <= shape.batch && sequences.iter().all(|s| s.len() <= shape.seq),
        "padding shape does not cover input"
    );
    let mut ids = vec![pad; shape.batch * shape.seq];
    let mut mask = vec![0; shape.batch * shape.seq];
    for (row, sequence) in sequences.iter().enumerate() {
        for (col, &id) in sequence.iter().enumerate() {
            ids[row * shape.seq + col] = id;
            mask[row * shape.seq + col] = 1;
        }
    }
    Ok((ids, mask))
}

#[cfg(test)]
mod bucket_policy_tests {
    use super::*;

    const FULL_CONTEXT: usize = 8192;
    const FULL_CONTEXT_ATTENTION_UNITS: usize = FULL_CONTEXT * FULL_CONTEXT;

    #[test]
    fn policy_v2_covers_full_context_with_bounded_sequence_padding() {
        let buckets = bucket_shapes(FULL_CONTEXT, FULL_CONTEXT_ATTENTION_UNITS, usize::MAX);
        assert_eq!(
            buckets.iter().map(|shape| shape.seq).collect::<Vec<_>>(),
            BUCKET_SEQUENCE_LADDER
        );
        assert_eq!(buckets.len(), 18);
        assert_eq!(
            eager_shapes(&buckets)
                .iter()
                .map(|shape| shape.seq)
                .collect::<Vec<_>>(),
            vec![64, 96, 128, 160, 192, 256, 320, 384, 448, 512]
        );

        for length in 65..=FULL_CONTEXT {
            let shape = covering_bucket(length, &buckets).expect("length must be covered");
            assert!(
                shape.seq * 2 <= length * 3,
                "length {length} padded past the 1.5x sequence bound to {}",
                shape.seq
            );
        }
        for shape in &buckets {
            assert!(
                shape.batch * shape.seq * shape.seq <= FULL_CONTEXT_ATTENTION_UNITS,
                "shape {}x{} exceeds the attention budget",
                shape.batch,
                shape.seq
            );
        }
    }

    #[test]
    fn policy_v2_maps_profile_lengths_to_nearby_singleton_shapes() {
        let buckets = bucket_shapes(FULL_CONTEXT, FULL_CONTEXT_ATTENTION_UNITS, usize::MAX);
        for (length, expected_seq) in [
            (511, 512),
            (513, 768),
            (603, 768),
            (1203, 1536),
            (2600, 3072),
            (4096, 4096),
        ] {
            let plans = plan_batches(&[length], &buckets).expect("profile length must be covered");
            assert_eq!(plans.len(), 1);
            assert_eq!(
                plans[0].shape,
                BatchShape {
                    batch: 1,
                    seq: expected_seq
                }
            );
        }
    }

    #[test]
    fn policy_v2_keeps_existing_short_full_batches_on_capacity_graphs() {
        let buckets = bucket_shapes(FULL_CONTEXT, FULL_CONTEXT_ATTENTION_UNITS, usize::MAX);
        for (length, expected_seq) in [(131, 160), (320, 320), (448, 448)] {
            let plans = plan_batches(&[length; 8], &buckets).expect("short batch must be covered");
            assert_eq!(plans.len(), 1);
            assert_eq!(plans[0].indices, (0..8).collect::<Vec<_>>());
            assert_eq!(
                plans[0].shape,
                BatchShape {
                    batch: 8,
                    seq: expected_seq
                }
            );
        }
    }

    #[test]
    fn sequences_longer_than_the_grouped_length_run_one_at_a_time() {
        let buckets = bucket_shapes(FULL_CONTEXT, FULL_CONTEXT_ATTENTION_UNITS, 448);
        let plans = plan_batches(&[300, 2000, 310, 500, 1900, 448], &buckets).unwrap();
        let runs = plans
            .iter()
            .map(|plan| (plan.indices.as_slice(), plan.shape.batch, plan.shape.seq))
            .collect::<Vec<_>>();
        assert_eq!(
            runs,
            [
                (&[0, 2, 5][..], 8, 448),
                (&[3], 1, 512),
                (&[4], 1, 2048),
                (&[1], 1, 2048),
            ]
        );
    }

    #[test]
    fn planner_respects_capacity_and_restores_original_order() {
        let buckets = bucket_shapes(FULL_CONTEXT, FULL_CONTEXT_ATTENTION_UNITS, usize::MAX);
        let lengths = [1203, 63, 603, 511, 4096, 513, 2600];
        let plans = plan_batches(&lengths, &buckets).expect("mixed batch must be covered");
        let mut restored = vec![usize::MAX; lengths.len()];
        for plan in &plans {
            assert!(plan.indices.len() <= plan.shape.batch);
            assert!(plan
                .indices
                .iter()
                .all(|&index| lengths[index] <= plan.shape.seq));
            assert!(
                plan.shape.batch * plan.shape.seq * plan.shape.seq <= FULL_CONTEXT_ATTENTION_UNITS
            );
            for &index in &plan.indices {
                restored[index] = index;
            }
        }
        assert_eq!(restored, (0..lengths.len()).collect::<Vec<_>>());
    }

    #[test]
    fn cache_shape_set_is_bounded_and_covers_singletons_and_full_batches() {
        let buckets = bucket_shapes(
            FULL_CONTEXT,
            BUCKET_MAX_BATCH_ROWS * FULL_CONTEXT_ATTENTION_UNITS,
            usize::MAX,
        );
        let shapes = cache_shapes(&buckets);
        assert_eq!(shapes.len(), 36);
        for bucket in buckets {
            assert!(shapes.contains(&BatchShape {
                batch: 1,
                seq: bucket.seq
            }));
            assert!(shapes.contains(&bucket));
        }
    }

    #[test]
    fn bucket_builder_omits_shape_that_public_load_rejects_as_over_budget() {
        let buckets = bucket_shapes(FULL_CONTEXT, FULL_CONTEXT_ATTENTION_UNITS - 1, usize::MAX);
        assert_eq!(covering_bucket(FULL_CONTEXT, &buckets), None);
        assert_eq!(plan_batches(&[FULL_CONTEXT], &buckets), Err(FULL_CONTEXT));
    }
}
