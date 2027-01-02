#![allow(dead_code, private_interfaces)]

use std::collections::{HashMap, HashSet};
use std::fs;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use safetensors::tensor::{Dtype as SafeDtype, SafeTensors};
use serde::Deserialize;

use crate::cuda::{ModernBertContext, Qwen3Context};
use crate::layout::{shared_beginning, Layout, Pooling};
use crate::Precision;

#[derive(Clone, Debug)]
struct Tensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

impl Tensor {
    fn vector(self, name: &str) -> Result<Vec<f32>> {
        ensure!(
            self.shape.len() == 1,
            "{name} is not a vector: {:?}",
            self.shape
        );
        Ok(self.data)
    }

    fn matrix(self, name: &str) -> Result<Vec<f32>> {
        ensure!(
            self.shape.len() == 2,
            "{name} is not a matrix: {:?}",
            self.shape
        );
        Ok(self.data)
    }
}

/// A matrix of weights in the card's precision.
pub(crate) enum Matrix {
    /// The bytes of the weight file, which already has that precision.
    Stored(Arc<FileBytes>, Range<usize>),
    Converted(Vec<u8>),
}

impl Matrix {
    pub(crate) fn bytes(&self) -> &[u8] {
        match self {
            Self::Stored(file, range) => &file[range.clone()],
            Self::Converted(bytes) => bytes,
        }
    }
}

pub(crate) struct ModernBertLayer {
    pub(crate) qkv_weight: Matrix,
    pub(crate) attention_output_weight: Matrix,
    pub(crate) attention_norm_weight: Option<Vec<f32>>,
    pub(crate) mlp_input_weight: Matrix,
    pub(crate) mlp_output_weight: Matrix,
    pub(crate) mlp_norm_weight: Vec<f32>,
    pub(crate) sliding_attention: bool,
}

pub(crate) struct ModernBertModel {
    pub(crate) hidden: usize,
    epsilon: f32,
    max_position_embeddings: usize,
    pub(crate) pad_token_id: u32,
    /// The embedding of every token after its norm, ready for the card.
    embeddings: Vec<u8>,
    precision: Precision,
    profile: Option<crate::manifest::Profile>,
    head: Option<ModernHead>,
}

/// What the card needs of a ModernBERT model. The matrices may hold its file, so
/// this may not outlive the load (see [`StoredTensor`]).
pub(crate) struct ModernBertWeights {
    pub(crate) hidden: usize,
    pub(crate) heads: usize,
    pub(crate) intermediate: usize,
    pub(crate) epsilon: f32,
    pub(crate) global_rope_theta: f32,
    pub(crate) local_rope_theta: f32,
    pub(crate) local_half_window: usize,
    pub(crate) layers: Vec<ModernBertLayer>,
    pub(crate) final_norm: Vec<f32>,
}

pub(crate) struct Qwen3Layer {
    pub(crate) input_norm: Vec<f32>,
    pub(crate) post_attention_norm: Vec<f32>,
    pub(crate) q_weight: Matrix,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_weight: Matrix,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) v_weight: Matrix,
    pub(crate) o_weight: Matrix,
    pub(crate) gate_weight: Matrix,
    pub(crate) up_weight: Matrix,
    pub(crate) down_weight: Matrix,
}

/// What the card needs of a Qwen3 model. The matrices may hold its file, so this may
/// not outlive the load (see [`StoredTensor`]).
pub(crate) struct Qwen3Weights {
    pub(crate) hidden: usize,
    pub(crate) query_heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) intermediate: usize,
    pub(crate) epsilon: f32,
    pub(crate) rope_theta: f32,
    pub(crate) vocab_size: usize,
    pub(crate) embeddings: Matrix,
    pub(crate) layers: Vec<Qwen3Layer>,
    pub(crate) final_norm: Vec<f32>,
}

pub(crate) struct Qwen3Model {
    pub(crate) hidden: usize,
    vocab_size: usize,
    eos_token_id: u32,
    profile: Option<crate::manifest::Profile>,
    readout: Option<(Vec<f32>, Vec<f32>)>,
}

pub(crate) fn resolve_model_root(path: &Path) -> Result<PathBuf> {
    if path.is_dir() {
        return Ok(path.to_path_buf());
    }
    // Any regular file is one safetensors file. The extension cannot be
    // required: the module passes catalog packages by their content-addressed
    // cache path, which has none.
    if path.is_file() {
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

/// The contents of one weight file. The CUDA build maps the file, so that a
/// model of several gigabytes needs no buffer of its own. The build without
/// CUDA runs no models and forbids the `unsafe` that a mapping takes.
#[cfg(all(feature = "cuda", not(target_os = "macos")))]
type FileBytes = memmap2::Mmap;
#[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
type FileBytes = Vec<u8>;

/// Where a tensor lies in its file. It is converted only when the model takes it,
/// so a load never holds a second converted copy of the weights.
///
/// Nothing may hold on to the file after the load, and that ends the mapping:
/// Windows can neither delete nor replace a file while it is mapped.
struct StoredTensor {
    file: Arc<FileBytes>,
    range: Range<usize>,
    dtype: SafeDtype,
    shape: Vec<usize>,
}

impl StoredTensor {
    fn load(&self) -> Result<Tensor> {
        tensor_from_bytes(self.dtype, &self.shape, &self.file[self.range.clone()])
    }

    /// Some rows of a matrix.
    fn rows(&self, rows: Range<usize>) -> Result<Vec<f32>> {
        let &[count, width] = self.shape.as_slice() else {
            bail!("not a matrix: {:?}", self.shape)
        };
        ensure!(rows.end <= count);
        let row_bytes = self.range.len() / count;
        let first = self.range.start + rows.start * row_bytes;
        let bytes = &self.file[first..first + rows.len() * row_bytes];
        Ok(tensor_from_bytes(self.dtype, &[rows.len(), width], bytes)?.data)
    }
}

type StoredTensors = HashMap<String, StoredTensor>;

fn load_safetensor_map(root: &Path, original: &Path) -> Result<StoredTensors> {
    if original.is_file() {
        return load_safetensors_file(original);
    }
    let single = root.join("model.safetensors");
    if single.is_file() {
        return load_safetensors_file(&single);
    }
    let index_file = root.join("model.safetensors.index.json");
    if !index_file.is_file() {
        bail!(
            "could not find model.safetensors or model.safetensors.index.json under {}",
            root.display()
        );
    }
    #[derive(Deserialize)]
    struct Index {
        weight_map: HashMap<String, String>,
    }
    let index: Index = serde_json::from_str(
        &fs::read_to_string(&index_file)
            .with_context(|| format!("read safetensors index {}", index_file.display()))?,
    )
    .with_context(|| format!("parse safetensors index {}", index_file.display()))?;
    let mut merged = HashMap::new();
    let unique: HashSet<String> = index.weight_map.into_values().collect();
    for name in unique {
        merged.extend(load_safetensors_file(&root.join(name))?);
    }
    Ok(merged)
}

fn load_safetensors_file(path: &Path) -> Result<StoredTensors> {
    #[cfg(all(feature = "cuda", not(target_os = "macos")))]
    let file = {
        let file =
            fs::File::open(path).with_context(|| format!("open safetensors {}", path.display()))?;
        // SAFETY: the mapping is read-only, and nothing writes into a weight
        // file: the model cache only creates files under another name and
        // renames them into place, and a model is unloaded before its files
        // are deleted.
        unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("mmap safetensors {}", path.display()))?
    };
    #[cfg(not(all(feature = "cuda", not(target_os = "macos"))))]
    let file = fs::read(path).with_context(|| format!("read safetensors {}", path.display()))?;
    let file = Arc::new(file);
    let bytes: &[u8] = &file;
    let tensors = SafeTensors::deserialize(bytes)
        .map_err(|error| anyhow::anyhow!("load safetensors {}: {error}", path.display()))?;
    let mut result = HashMap::new();
    for (name, view) in tensors.iter() {
        if matches!(
            view.dtype(),
            SafeDtype::F32 | SafeDtype::F16 | SafeDtype::BF16
        ) {
            let start = view.data().as_ptr().addr() - bytes.as_ptr().addr();
            let stored = StoredTensor {
                file: Arc::clone(&file),
                range: start..start + view.data().len(),
                dtype: view.dtype(),
                shape: view.shape().to_vec(),
            };
            result.insert(name.to_string(), stored);
        }
    }
    Ok(result)
}

fn tensor_from_bytes(dtype: SafeDtype, shape: &[usize], bytes: &[u8]) -> Result<Tensor> {
    let data: Vec<f32> = match dtype {
        SafeDtype::F32 => bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes(chunk.try_into().expect("f32 chunk")))
            .collect(),
        SafeDtype::F16 => bytes
            .chunks_exact(2)
            .map(|chunk| {
                half::f16::from_bits(u16::from_le_bytes(chunk.try_into().expect("f16 chunk")))
                    .to_f32()
            })
            .collect(),
        SafeDtype::BF16 => bytes
            .chunks_exact(2)
            .map(|chunk| {
                half::bf16::from_bits(u16::from_le_bytes(chunk.try_into().expect("bf16 chunk")))
                    .to_f32()
            })
            .collect(),
        other => bail!("unsupported safetensor dtype {other:?}; expected f32/f16/bf16"),
    };
    ensure!(
        bytes.len()
            == data.len()
                * match dtype {
                    SafeDtype::F32 => 4,
                    _ => 2,
                }
    );
    ensure!(
        shape.iter().product::<usize>() == data.len(),
        "tensor shape/data mismatch for {shape:?}"
    );
    Ok(Tensor {
        shape: shape.to_vec(),
        data,
    })
}

fn tensor_candidates(name: &str) -> [String; 4] {
    [
        name.to_owned(),
        format!("bert.{name}"),
        format!("model.{name}"),
        format!("model.bert.{name}"),
    ]
}

fn get_tensor<'a>(tensors: &'a StoredTensors, name: &str) -> Result<&'a StoredTensor> {
    let candidates = tensor_candidates(name);
    candidates
        .iter()
        .find_map(|candidate| tensors.get(candidate))
        .ok_or_else(|| anyhow::anyhow!("missing tensor; tried {}", candidates.join(", ")))
}

fn take_matrix(
    tensors: &StoredTensors,
    name: &str,
    shape: [usize; 2],
    precision: Precision,
) -> Result<Matrix> {
    let stored = get_tensor(tensors, name)?;
    ensure!(
        stored.shape == shape,
        "{name} has the shape {:?} instead of {shape:?}",
        stored.shape
    );
    Ok(match (stored.dtype, precision) {
        (SafeDtype::F16, Precision::F16) | (SafeDtype::F32, Precision::F32) => {
            Matrix::Stored(Arc::clone(&stored.file), stored.range.clone())
        }
        _ => Matrix::Converted(to_bytes(&stored.load()?.data, precision)),
    })
}

/// The values as the card reads them.
fn to_bytes(values: &[f32], precision: Precision) -> Vec<u8> {
    match precision {
        Precision::F16 => values
            .iter()
            .flat_map(|&value| half::f16::from_f32(value).to_le_bytes())
            .collect(),
        Precision::F32 => values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect(),
    }
}

fn take_vector(tensors: &StoredTensors, name: &str) -> Result<Vec<f32>> {
    get_tensor(tensors, name)?.load()?.vector(name)
}

const MODERNBERT_EMBEDDINGS: &str = "embeddings.tok_embeddings.weight";
const MODERNBERT_EMBEDDING_NORM: &str = "embeddings.norm.weight";
const MODERNBERT_FINAL_NORM: &str = "final_norm.weight";
const QWEN3_EMBEDDINGS: &str = "embed_tokens.weight";
const QWEN3_FINAL_NORM: &str = "norm.weight";

fn family_layer_tensor_name(index: usize, name: &str) -> String {
    format!("layers.{index}.{name}.weight")
}

#[derive(Deserialize)]
struct ModernConfig {
    model_type: String,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    max_position_embeddings: usize,
    pad_token_id: u32,
    #[serde(default = "default_modern_eps")]
    norm_eps: f32,
    #[serde(default = "default_local_attention")]
    local_attention: usize,
    #[serde(default = "default_global_interval")]
    global_attn_every_n_layers: usize,
    #[serde(default = "default_global_theta")]
    global_rope_theta: f32,
    #[serde(default = "default_local_theta")]
    local_rope_theta: f32,
    #[serde(default)]
    layer_types: Option<Vec<String>>,
}
fn default_modern_eps() -> f32 {
    1e-5
}
fn default_local_attention() -> usize {
    128
}
fn default_global_interval() -> usize {
    3
}
fn default_global_theta() -> f32 {
    160_000.0
}
fn default_local_theta() -> f32 {
    10_000.0
}

impl ModernBertModel {
    pub(crate) fn load(
        path: &Path,
        profile: Option<&crate::manifest::Profile>,
        precision: Precision,
    ) -> Result<(Self, ModernBertWeights)> {
        let root = resolve_model_root(path)?;
        let config: ModernConfig = if let Some(profile) = profile {
            let mut params = profile.params();
            params["model_type"] = "modernbert".into();
            serde_json::from_value(params)?
        } else {
            serde_json::from_str(&fs::read_to_string(root.join("config.json"))?)?
        };
        ensure!(config.model_type == "modernbert");
        ensure!(config.hidden_size % config.num_attention_heads == 0);
        let mut tensors = load_safetensor_map(&root, path)?;
        let head = if profile.is_some_and(|p| p.operation() == "rerank") {
            Some(ModernHead::load(&tensors)?)
        } else {
            None
        };
        if let Some(prefix) = profile.and_then(|p| p.model["tensor_prefix"].as_str()) {
            if !prefix.is_empty() {
                tensors = tensors
                    .into_iter()
                    .filter_map(|(k, v)| k.strip_prefix(prefix).map(|k| (k.to_owned(), v)))
                    .collect();
            }
        }
        let (hidden, intermediate) = (config.hidden_size, config.intermediate_size);
        let embeddings = normalized_embeddings(
            get_tensor(&tensors, MODERNBERT_EMBEDDINGS)?,
            hidden,
            &take_vector(&tensors, MODERNBERT_EMBEDDING_NORM)?,
            config.norm_eps,
            precision,
        )?;
        let final_norm = take_vector(&tensors, MODERNBERT_FINAL_NORM)?;
        let layer_types = config.layer_types.clone().unwrap_or_else(|| {
            (0..config.num_hidden_layers)
                .map(|index| {
                    if index % config.global_attn_every_n_layers == 0 {
                        "full_attention"
                    } else {
                        "sliding_attention"
                    }
                    .to_owned()
                })
                .collect()
        });
        ensure!(layer_types.len() == config.num_hidden_layers);
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for (index, layer_type) in layer_types.iter().enumerate() {
            let attention = match layer_type.as_str() {
                "full_attention" => false,
                "sliding_attention" => true,
                other => bail!("unsupported ModernBERT attention type {other}"),
            };
            let matrix = |name: &str, shape| {
                take_matrix(
                    &tensors,
                    &family_layer_tensor_name(index, name),
                    shape,
                    precision,
                )
            };
            let norm = |name: &str| take_vector(&tensors, &family_layer_tensor_name(index, name));
            layers.push(ModernBertLayer {
                qkv_weight: matrix("attn.Wqkv", [3 * hidden, hidden])?,
                attention_output_weight: matrix("attn.Wo", [hidden, hidden])?,
                attention_norm_weight: (index > 0).then(|| norm("attn_norm")).transpose()?,
                mlp_input_weight: matrix("mlp.Wi", [2 * intermediate, hidden])?,
                mlp_output_weight: matrix("mlp.Wo", [hidden, intermediate])?,
                mlp_norm_weight: norm("mlp_norm")?,
                sliding_attention: attention,
            });
        }
        let model = Self {
            hidden,
            epsilon: config.norm_eps,
            max_position_embeddings: config.max_position_embeddings,
            pad_token_id: config.pad_token_id,
            embeddings,
            precision,
            profile: profile.cloned(),
            head,
        };
        let weights = ModernBertWeights {
            hidden,
            heads: config.num_attention_heads,
            intermediate,
            epsilon: config.norm_eps,
            global_rope_theta: config.global_rope_theta,
            local_rope_theta: config.local_rope_theta,
            local_half_window: config.local_attention / 2,
            layers,
            final_norm,
        };
        Ok((model, weights))
    }

    pub(crate) fn embed(
        &self,
        context: &mut ModernBertContext,
        sequences: &[Vec<u32>],
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(!sequences.is_empty() && sequences.iter().all(|ids| !ids.is_empty()));
        ensure!(sequences
            .iter()
            .all(|ids| ids.len() <= self.max_position_embeddings));
        let pooling = self
            .profile
            .as_ref()
            .map_or("cls", |p| p.model["grammar"]["pooling"].as_str().unwrap());
        let layout = Layout::new(sequences, 0, Pooling::named(pooling)?);
        let row_bytes = self.hidden * self.precision.bytes();
        let mut input = vec![0; layout.rows() * row_bytes];
        for (row, token) in input.chunks_exact_mut(row_bytes).zip(&layout.tokens) {
            if let Some(token) = *token {
                let first = token as usize * row_bytes;
                row.copy_from_slice(
                    self.embeddings
                        .get(first..first + row_bytes)
                        .context("invalid_tokens")?,
                );
            }
        }
        let mut output = vec![0.0; layout.batch * self.hidden];
        context.forward(&input, &layout, &mut output)?;
        let mut vectors = Vec::with_capacity(sequences.len());
        for state in output.chunks_exact(self.hidden) {
            let mut vector = state.to_vec();
            if let Some(head) = &self.head {
                vector = vec![head.score(&vector, self.epsilon)];
            } else if self
                .profile
                .as_ref()
                .is_none_or(|p| p.model["output"]["normalization"] == "l2")
            {
                normalize_l2(&mut vector);
            }
            vectors.push(vector);
        }
        Ok(vectors)
    }
}

/// The norm of each row of an embedding table, in the card's precision. Every text
/// needs it for each of its tokens, so it is calculated once for all tokens.
fn normalized_embeddings(
    table: &StoredTensor,
    hidden: usize,
    weight: &[f32],
    epsilon: f32,
    precision: Precision,
) -> Result<Vec<u8>> {
    // So many rows at a time that only little of the table is there twice.
    const ROWS: usize = 256;
    ensure!(table.shape.len() == 2 && table.shape[1] == hidden && weight.len() == hidden);
    let row_bytes = hidden * precision.bytes();
    let mut normalized = vec![0; table.shape[0] * row_bytes];
    let threads = std::thread::available_parallelism().map_or(1, |count| count.get().min(8));
    let share = table.shape[0].div_ceil(threads).next_multiple_of(ROWS);
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for (index, target) in normalized.chunks_mut(share * row_bytes).enumerate() {
            workers.push(scope.spawn(move || {
                synapse_core::thread_guard::protect_current_thread_or_abort();
                for (part, target) in target.chunks_mut(ROWS * row_bytes).enumerate() {
                    let first = index * share + part * ROWS;
                    let count = target.len() / row_bytes;
                    let mut rows = table.rows(first..first + count)?;
                    layer_norm(&mut rows, count, hidden, weight, epsilon);
                    target.copy_from_slice(&to_bytes(&rows, precision));
                }
                anyhow::Ok(())
            }));
        }
        workers
            .into_iter()
            .try_for_each(|worker| worker.join().expect("embedding thread"))
    })?;
    Ok(normalized)
}

#[derive(Deserialize)]
struct QwenConfig {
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

impl Qwen3Model {
    pub(crate) fn load(
        path: &Path,
        profile: Option<&crate::manifest::Profile>,
    ) -> Result<(Self, Qwen3Weights)> {
        let root = resolve_model_root(path)?;
        let config: QwenConfig = if let Some(profile) = profile {
            let mut params = profile.params();
            params["rms_norm_eps"] = params["norm_eps"].clone();
            serde_json::from_value(params)?
        } else {
            serde_json::from_str(&fs::read_to_string(root.join("config.json"))?)?
        };
        ensure!(config.num_hidden_layers > 0);
        ensure!(config.num_attention_heads % config.num_key_value_heads == 0);
        let mut tensors = load_safetensor_map(&root, path)?;
        if let Some(prefix) = profile.and_then(|p| p.model["tensor_prefix"].as_str()) {
            if !prefix.is_empty() {
                tensors = tensors
                    .into_iter()
                    .filter_map(|(k, v)| k.strip_prefix(prefix).map(|k| (k.to_owned(), v)))
                    .collect();
            }
        }
        let hidden = config.hidden_size;
        let matrix = |name: &str, width| take_matrix(&tensors, name, width, Precision::F16);
        let embeddings = matrix(QWEN3_EMBEDDINGS, [config.vocab_size, hidden])?;
        let readout = profile
            .filter(|p| p.operation() == "rerank")
            .map(|p| {
                let row = |name: &str| -> Result<Vec<f32>> {
                    let id = p.model["grammar"]["readout"][name]["id"]
                        .as_u64()
                        .context("head_tensor_missing")? as usize;
                    get_tensor(&tensors, QWEN3_EMBEDDINGS)?.rows(id..id + 1)
                };
                Ok::<_, anyhow::Error>((row("yes")?, row("no")?))
            })
            .transpose()?;
        let query_width = config.num_attention_heads * config.head_dim;
        let key_width = config.num_key_value_heads * config.head_dim;
        let intermediate = config.intermediate_size;
        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for index in 0..config.num_hidden_layers {
            let norm = |name: &str| take_vector(&tensors, &family_layer_tensor_name(index, name));
            let weight = |name: &str, shape| matrix(&family_layer_tensor_name(index, name), shape);
            layers.push(Qwen3Layer {
                input_norm: norm("input_layernorm")?,
                post_attention_norm: norm("post_attention_layernorm")?,
                q_weight: weight("self_attn.q_proj", [query_width, hidden])?,
                q_norm: norm("self_attn.q_norm")?,
                k_weight: weight("self_attn.k_proj", [key_width, hidden])?,
                k_norm: norm("self_attn.k_norm")?,
                v_weight: weight("self_attn.v_proj", [key_width, hidden])?,
                o_weight: weight("self_attn.o_proj", [hidden, query_width])?,
                gate_weight: weight("mlp.gate_proj", [intermediate, hidden])?,
                up_weight: weight("mlp.up_proj", [intermediate, hidden])?,
                down_weight: weight("mlp.down_proj", [hidden, intermediate])?,
            });
        }
        let final_norm = take_vector(&tensors, QWEN3_FINAL_NORM)?;
        let model = Self {
            hidden,
            vocab_size: config.vocab_size,
            eos_token_id: config
                .eos_token_id
                .context("Qwen3 config is missing eos_token_id")?,
            profile: profile.cloned(),
            readout,
        };
        let weights = Qwen3Weights {
            hidden,
            query_heads: config.num_attention_heads,
            kv_heads: config.num_key_value_heads,
            head_dim: config.head_dim,
            intermediate,
            epsilon: config.rms_norm_eps,
            rope_theta: config.rope_theta,
            vocab_size: config.vocab_size,
            embeddings,
            layers,
            final_norm,
        };
        Ok((model, weights))
    }

    fn pooling(&self) -> Result<Pooling> {
        Pooling::named(self.profile.as_ref().map_or("last_non_pad", |p| {
            p.model["grammar"]["pooling"].as_str().unwrap()
        }))
    }

    /// How many tokens at the beginning of all `sequences` are calculated only once.
    /// Without looking ahead, they come out the same in each. The result is the last
    /// token, which is never one of them.
    pub(crate) fn shared_beginning(&self, sequences: &[Vec<u32>]) -> usize {
        match self.pooling() {
            Ok(Pooling::Last) => shared_beginning(sequences),
            _ => 0,
        }
    }

    pub(crate) fn embed(
        &self,
        context: &mut Qwen3Context,
        sequences: &[Vec<u32>],
        shared: usize,
    ) -> Result<Vec<Vec<f32>>> {
        ensure!(!sequences.is_empty() && sequences.iter().all(|ids| !ids.is_empty()));
        ensure!(sequences
            .iter()
            .all(|ids| ids.len() <= crate::manifest::max_context_tokens()));
        let layout = Layout::new(sequences, shared, self.pooling()?);
        let token_ids: Vec<u32> = layout.tokens.iter().map(|t| t.unwrap_or(0)).collect();
        ensure!(token_ids
            .iter()
            .all(|&token| (token as usize) < self.vocab_size));
        let mut output = vec![0.0f32; layout.batch * self.hidden];
        context.forward(&token_ids, &layout, &mut output)?;
        let mut vectors = Vec::with_capacity(sequences.len());
        for state in output.chunks_exact(self.hidden) {
            let mut vector = state.to_vec();
            if let Some((yes, no)) = &self.readout {
                vector = vec![yes_no_score(&vector, yes, no)];
            } else if self
                .profile
                .as_ref()
                .is_none_or(|p| p.model["output"]["normalization"] == "l2")
            {
                normalize_l2(&mut vector);
            }
            vectors.push(vector);
        }
        Ok(vectors)
    }

    pub(crate) fn eos_token_id(&self) -> u32 {
        self.eos_token_id
    }
}

pub(crate) fn normalize_l2(vector: &mut [f32]) {
    let norm = vector
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt()
        .max(1e-12) as f32;
    for value in vector {
        *value /= norm;
    }
}

fn layer_norm(data: &mut [f32], rows: usize, hidden: usize, weight: &[f32], epsilon: f32) {
    for row in 0..rows {
        let values = &mut data[row * hidden..(row + 1) * hidden];
        let mean = values.iter().sum::<f32>() / hidden as f32;
        let variance = values
            .iter()
            .map(|value| (*value - mean).powi(2))
            .sum::<f32>()
            / hidden as f32;
        let inverse = 1.0 / (variance + epsilon).sqrt();
        for index in 0..hidden {
            values[index] = (values[index] - mean) * inverse * weight[index];
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use serde_json::Value;
    use sha2::{Digest, Sha256};

    use super::{
        family_layer_tensor_name, load_safetensor_map, resolve_model_root, tensor_candidates,
        MODERNBERT_EMBEDDINGS, MODERNBERT_EMBEDDING_NORM, MODERNBERT_FINAL_NORM, QWEN3_EMBEDDINGS,
        QWEN3_FINAL_NORM,
    };

    const GTE_HEADER: &[u8] =
        include_bytes!("../tests/fixtures/gte-modernbert-e7f32e3c.safetensors.header");
    const QWEN3_HEADER: &[u8] =
        include_bytes!("../tests/fixtures/qwen3-embedding-97b0c614.safetensors.header");

    fn header_names(bytes: &[u8]) -> HashSet<String> {
        let length = u64::from_le_bytes(bytes[..8].try_into().expect("safetensors length"));
        let end = 8 + usize::try_from(length).expect("header length fits usize");
        let header: Value =
            serde_json::from_slice(&bytes[8..end]).expect("safetensors header JSON");
        header
            .as_object()
            .expect("safetensors header object")
            .keys()
            .filter(|name| name.as_str() != "__metadata__")
            .cloned()
            .collect()
    }

    #[test]
    fn a_package_file_without_a_safetensors_extension_loads_as_one_file() {
        // The module hands catalog lanes their converted package by its
        // content-addressed cache path, which has no file extension.
        let dir =
            std::env::temp_dir().join(format!("synapse-engine-cuda-blob-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let blob = dir.join("9259f3b731a35f260d74df99b618231a4d68f5dce9d75c6e4f039e1dbad646cd");
        let header = br#"{"w":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header);
        bytes.extend_from_slice(&1.5f32.to_le_bytes());
        std::fs::write(&blob, bytes).unwrap();

        let root = resolve_model_root(&blob).unwrap();
        assert_eq!(root, dir);
        let tensors = load_safetensor_map(&root, &blob).unwrap();
        assert_eq!(tensors.len(), 1);
        assert!(tensors.contains_key("w"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn assert_resolves(names: &HashSet<String>, base: &str) {
        let candidates = tensor_candidates(base);
        assert!(
            candidates.iter().any(|name| names.contains(name)),
            "real checkpoint header has none of: {}",
            candidates.join(", ")
        );
    }

    #[test]
    fn loader_ignores_non_weight_integer_tensors() {
        let mut header = br#"{"float":{"dtype":"F32","shape":[1],"data_offsets":[0,4]},"position_ids":{"dtype":"I64","shape":[1],"data_offsets":[4,12]}}"#.to_vec();
        while header.len() % 8 != 0 {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(1.5_f32.to_le_bytes());
        bytes.extend(0_i64.to_le_bytes());
        let path = std::env::temp_dir().join(format!(
            "synapse-owned-cuda-mixed-dtype-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        let tensors = super::load_safetensors_file(&path).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(tensors.len(), 1);
        assert_eq!(tensors["float"].load().unwrap().data, vec![1.5]);
    }

    #[test]
    fn pinned_gte_header_resolves_every_production_tensor_name() {
        assert_eq!(
            format!("{:x}", Sha256::digest(GTE_HEADER)),
            "6cb5eb4efd5757d8f4ef3ef789e3d75168568388a5ce7c816e335c2342cbc8fc"
        );
        let names = header_names(GTE_HEADER);
        assert_resolves(&names, MODERNBERT_EMBEDDINGS);
        assert_resolves(&names, MODERNBERT_EMBEDDING_NORM);
        assert_resolves(&names, MODERNBERT_FINAL_NORM);
        for index in 0..22 {
            for name in ["attn.Wqkv", "attn.Wo", "mlp.Wi", "mlp.Wo", "mlp_norm"] {
                assert_resolves(&names, &family_layer_tensor_name(index, name));
            }
            if index > 0 {
                assert_resolves(&names, &family_layer_tensor_name(index, "attn_norm"));
            }
        }
    }

    #[test]
    fn pinned_qwen3_header_resolves_every_production_tensor_name() {
        assert_eq!(
            format!("{:x}", Sha256::digest(QWEN3_HEADER)),
            "1ff013283b0190994f5557f04301841482bcba6c006dd557fcb15563d4f1768b"
        );
        let names = header_names(QWEN3_HEADER);
        assert_resolves(&names, QWEN3_EMBEDDINGS);
        assert_resolves(&names, QWEN3_FINAL_NORM);
        for index in 0..28 {
            for name in [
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
            ] {
                assert_resolves(&names, &family_layer_tensor_name(index, name));
            }
        }
    }
}

struct ModernHead {
    /// By columns: all outputs' weights for the first input, then for the second.
    dense: Vec<f32>,
    norm: Vec<f32>,
    classifier: Vec<f32>,
    bias: f32,
}
impl ModernHead {
    fn load(tensors: &StoredTensors) -> Result<Self> {
        let norm = take_vector(tensors, "head.norm.weight")?;
        let rows = get_tensor(tensors, "head.dense.weight")?
            .load()?
            .matrix("head.dense.weight")?;
        ensure!(rows.len() == norm.len().pow(2));
        Ok(Self {
            dense: transposed(&rows, norm.len()),
            norm,
            classifier: get_tensor(tensors, "classifier.weight")?
                .load()?
                .matrix("classifier.weight")?,
            bias: take_vector(tensors, "classifier.bias")?[0],
        })
    }
    fn score(&self, pooled: &[f32], epsilon: f32) -> f32 {
        let n = pooled.len();
        let mut hidden = vec![0.0; n];
        // Input by input, the compiler can work on many outputs at once. Each output
        // still adds up its products in the same order.
        for (weights, x) in self.dense.chunks_exact(n).zip(pooled) {
            for (sum, weight) in hidden.iter_mut().zip(weights) {
                *sum += weight * x;
            }
        }
        for x in &mut hidden {
            // Use the checkpoint's erf-based GELU, not the tanh formulation.
            *x = 0.5 * *x * (1.0 + erf(*x / std::f32::consts::SQRT_2));
        }
        layer_norm(&mut hidden, 1, n, &self.norm, epsilon);
        sigmoid(dot(&self.classifier, &hidden) + self.bias)
    }
}
fn transposed(square: &[f32], n: usize) -> Vec<f32> {
    (0..n * n).map(|i| square[i % n * n + i / n]).collect()
}
fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}
fn yes_no_score(hidden: &[f32], yes: &[f32], no: &[f32]) -> f32 {
    sigmoid(dot(hidden, yes) - dot(hidden, no))
}
fn erf(x: f32) -> f32 {
    let sign = x.signum();
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * x);
    sign * (1.0
        - (((((1.0614054 * t - 1.4531521) * t) + 1.4214138) * t - 0.28449672) * t + 0.2548296)
            * t
            * (-x * x).exp())
}

#[cfg(test)]
mod readout_tests {
    use super::*;
    #[test]
    fn qwen_readout_is_two_way_and_stable() {
        assert!((yes_no_score(&[1., 2.], &[2., 3.], &[1., 2.]) - 0.95257413).abs() < 1e-6);
        assert_eq!(yes_no_score(&[1000.], &[2.], &[1.]), 1.);
    }
    #[test]
    fn modern_head_applies_sigmoid_after_classifier() {
        let head = ModernHead {
            dense: vec![1., 0., 0., 1.],
            norm: vec![1., 1.],
            classifier: vec![0., 0.],
            bias: 2.,
        };
        assert!((head.score(&[1., 2.], 1e-5) - 0.8807971).abs() < 1e-6);
    }
}

#[cfg(test)]
mod converted_package_tests {
    use super::*;
    use serde_json::json;
    use sha2::{Digest, Sha256};
    use std::collections::BTreeMap;
    fn package(
        profile: &crate::manifest::Profile,
        shapes: BTreeMap<String, Vec<usize>>,
    ) -> Vec<u8> {
        let mut data = Vec::new();
        let mut header = serde_json::Map::new();
        header.insert(
            "__metadata__".into(),
            json!({"profile":profile.id,"conversion_rule":"v1"}),
        );
        for (name, shape) in shapes {
            let start = data.len();
            for _ in 0..shape.iter().product::<usize>() {
                data.extend_from_slice(&half::f16::from_f32(1.0).to_bits().to_le_bytes());
            }
            header.insert(
                name,
                json!({"dtype":"F16","shape":shape,"data_offsets":[start,data.len()]}),
            );
        }
        let mut bytes = serde_json::to_vec(&header).unwrap();
        while bytes.len() % 8 != 0 {
            bytes.push(b' ');
        }
        let mut out = (bytes.len() as u64).to_le_bytes().to_vec();
        out.extend(bytes);
        out.extend(data);
        out
    }
    #[test]
    fn converted_profiles_load_without_config() {
        for slug in [
            "gte-modernbert-base",
            "gte-reranker-modernbert-base",
            "qwen3-embedding-0.6b",
            "qwen3-reranker-0.6b",
        ] {
            let mut p =
                crate::manifest::Profile::select(&format!("{slug}.owned-cuda"), None).unwrap();
            let params = &mut p.model["architecture"]["params"];
            for (key, value) in [
                ("hidden_size", 2),
                ("intermediate_size", 2),
                ("num_hidden_layers", 1),
                ("num_attention_heads", 1),
                ("num_key_value_heads", 1),
                ("head_dim", 2),
                ("vocab_size", 4),
                ("pad_token_id", 3),
            ] {
                params[key] = value.into();
            }
            p.model["grammar"]["pad"]["id"] = 3.into();
            let prefix = p.model["tensor_prefix"].as_str().unwrap().to_owned();
            let mut shapes = BTreeMap::new();
            let modern = p.model["architecture"]["family"] == "modernbert";
            if modern {
                for (key, shape) in [
                    (MODERNBERT_EMBEDDINGS, vec![4, 2]),
                    (MODERNBERT_EMBEDDING_NORM, vec![2]),
                    (MODERNBERT_FINAL_NORM, vec![2]),
                ] {
                    shapes.insert(format!("{prefix}{key}"), shape);
                }
                for (key, shape) in [
                    ("attn.Wqkv", vec![6, 2]),
                    ("attn.Wo", vec![2, 2]),
                    ("mlp.Wi", vec![4, 2]),
                    ("mlp.Wo", vec![2, 2]),
                    ("mlp_norm", vec![2]),
                ] {
                    shapes.insert(
                        format!("{prefix}{}", family_layer_tensor_name(0, key)),
                        shape,
                    );
                }
                if p.operation() == "rerank" {
                    for (key, shape) in [
                        ("head.dense.weight", vec![2, 2]),
                        ("head.norm.weight", vec![2]),
                        ("classifier.weight", vec![1, 2]),
                        ("classifier.bias", vec![1]),
                    ] {
                        shapes.insert(key.into(), shape);
                    }
                }
            } else {
                shapes.insert(format!("{prefix}{QWEN3_EMBEDDINGS}"), vec![4, 2]);
                shapes.insert(format!("{prefix}{QWEN3_FINAL_NORM}"), vec![2]);
                for key in [
                    "input_layernorm",
                    "post_attention_layernorm",
                    "self_attn.q_norm",
                    "self_attn.k_norm",
                ] {
                    shapes.insert(
                        format!("{prefix}{}", family_layer_tensor_name(0, key)),
                        vec![2],
                    );
                }
                for key in [
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ] {
                    shapes.insert(
                        format!("{prefix}{}", family_layer_tensor_name(0, key)),
                        vec![2, 2],
                    );
                }
                p.model["grammar"]["readout"]["yes"]["id"] = 1.into();
                p.model["grammar"]["readout"]["no"]["id"] = 2.into();
            }
            if let Some(tensors) = p.model["head"]["tensors"].as_object_mut() {
                for tensor in tensors.values_mut() {
                    let key = tensor["key"].as_str().unwrap();
                    tensor["shape"] = json!(shapes[key]);
                }
            }
            let bytes = package(&p, shapes);
            p.package_digest = format!("sha256:{:x}", Sha256::digest(&bytes));
            let root =
                std::env::temp_dir().join(format!("cuda-package-{}-{slug}", std::process::id()));
            fs::create_dir_all(&root).unwrap();
            let path = root.join("model.safetensors");
            fs::write(&path, bytes).unwrap();
            assert!(!root.join("config.json").exists());
            p.validate_header(&root, &p.package_digest).unwrap();
            p.verify_package(&path, &synapse_core::checked_files::CheckedFiles::default())
                .unwrap();
            if modern {
                let (loaded, _) = ModernBertModel::load(&root, Some(&p), Precision::F16).unwrap();
                assert_eq!(loaded.hidden, 2);
                assert_eq!(loaded.head.is_some(), p.operation() == "rerank");
            } else {
                let (loaded, _) = Qwen3Model::load(&root, Some(&p)).unwrap();
                assert_eq!(loaded.hidden, 2);
                assert_eq!(loaded.readout.is_some(), p.operation() == "rerank");
            }
            fs::remove_dir_all(root).unwrap();
        }
    }
}
