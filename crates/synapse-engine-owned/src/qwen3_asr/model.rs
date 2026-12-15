//! Read decoder weights from the verified derived files, without materializing
//! a dense copy of any Q8 projection or reading the encoder tensors.

use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use synapse_quant::q8asr::VerifiedAsrArtifacts;

const HEAD: &str = "thinker.lm_head.weight";
const EMBEDDINGS: &str = "thinker.model.embed_tokens.weight";
const CONFIG: &str = "config.json";
const GENERATION: &str = "generation_config.json";
const TRANSFER_BYTES: usize = 8 * 1024 * 1024;

#[repr(C)]
#[derive(Deserialize)]
pub(super) struct Dimensions {
    #[serde(rename = "hidden_size")]
    pub hidden: u32,
    #[serde(rename = "intermediate_size")]
    intermediate: u32,
    #[serde(rename = "num_attention_heads")]
    query_heads: u32,
    #[serde(rename = "num_key_value_heads")]
    kv_heads: u32,
    pub head_dim: u32,
    #[serde(rename = "num_hidden_layers")]
    layers: u32,
    #[serde(rename = "vocab_size")]
    pub vocab: u32,
    #[serde(rename = "rms_norm_eps")]
    epsilon: f32,
}

#[derive(Deserialize)]
struct ModelConfig {
    thinker_config: ThinkerConfig,
}

#[derive(Deserialize)]
struct ThinkerConfig {
    audio_token_id: u32,
    audio_config: serde_json::Value,
    text_config: TextConfig,
}

#[derive(Deserialize)]
struct TextConfig {
    #[serde(flatten)]
    dims: Dimensions,
    tie_word_embeddings: bool,
    rope_theta: f32,
    max_position_embeddings: usize,
}

#[derive(Deserialize)]
struct GenerationConfig {
    eos_token_id: Vec<u32>,
    do_sample: bool,
}

pub(super) struct Config {
    pub dims: Dimensions,
    pub stop_ids: Vec<u32>,
    pub audio_id: u32,
    pub max_positions: usize,
    pub rope_theta: f32,
    tied: bool,
}

impl Config {
    pub(super) fn load(directory: &Path) -> Result<Self> {
        let manifest: serde_json::Value =
            serde_json::from_str(include_str!("../../../../bench/parity/models.json"))?;
        let files = &manifest["models"]["qwen3-asr-1.7b"]["files"];
        let pinned = |name| -> Result<Vec<u8>> {
            let path = directory.join(name);
            let bytes = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
            ensure!(
                files[name].as_str() == Some(&format!("{:x}", Sha256::digest(&bytes))),
                "ASR {name} differs from the pinned checkpoint"
            );
            Ok(bytes)
        };
        Self::parse(&pinned(CONFIG)?, &pinned(GENERATION)?)
    }

    fn parse(config: &[u8], generation: &[u8]) -> Result<Self> {
        let ModelConfig { thinker_config } = serde_json::from_slice(config)?;
        let generation: GenerationConfig = serde_json::from_slice(generation)?;
        let ThinkerConfig {
            audio_token_id,
            audio_config,
            text_config,
        } = thinker_config;
        ensure!(
            audio_config["d_model"] == 1024
                && audio_config["num_mel_bins"] == 128
                && audio_config["encoder_layers"] == 24
                && audio_config["n_window"] == 50
                && audio_config["n_window_infer"] == 800
                && audio_config["downsample_hidden_size"] == 480
                && audio_config["encoder_attention_heads"] == 16
                && audio_config["encoder_ffn_dim"] == 4096
                && audio_config["output_dim"] == 2048
                && audio_config["activation_function"] == "gelu",
            "unsupported ASR audio configuration"
        );
        let dims = text_config.dims;
        ensure!(
            !generation.do_sample
                && generation.eos_token_id.len() == 2
                && generation.eos_token_id[0] != generation.eos_token_id[1]
                && generation
                    .eos_token_id
                    .iter()
                    .all(|&id| id < dims.vocab && id != audio_token_id)
                && audio_token_id < dims.vocab,
            "invalid ASR generation configuration"
        );
        Ok(Self {
            dims,
            audio_id: audio_token_id,
            stop_ids: generation.eos_token_id,
            max_positions: text_config.max_position_embeddings,
            rope_theta: text_config.rope_theta,
            tied: text_config.tie_word_embeddings,
        })
    }
}

#[derive(Deserialize)]
struct Lineage {
    format: String,
    family: String,
    derived_digest: String,
    tensors: Vec<Q8Tensor>,
}

#[derive(Deserialize)]
struct Q8Tensor {
    name: String,
    shape: [u32; 2],
    byte_offset: u64,
    byte_length: u64,
}

#[derive(Deserialize)]
struct HalfTensor {
    dtype: String,
    shape: Vec<u32>,
    data_offsets: [u64; 2],
}

pub(super) struct HalfPackage {
    file: File,
    data_start: u64,
    len: u64,
    tensors: BTreeMap<String, HalfTensor>,
}

impl HalfPackage {
    pub(super) fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut size = [0; 8];
        file.read_exact(&mut size)?;
        let size = u64::from_le_bytes(size);
        ensure!(
            size <= 100_000_000 && size <= len - 8,
            "invalid f16 package header"
        );
        let mut header = vec![0; size as usize];
        file.read_exact(&mut header)?;
        let mut fields: BTreeMap<String, serde_json::Value> = serde_json::from_slice(&header)?;
        fields.remove("__metadata__");
        let tensors = fields
            .into_iter()
            .map(|(name, tensor)| Ok((name, serde_json::from_value(tensor)?)))
            .collect::<Result<_>>()?;
        Ok(Self {
            file,
            data_start: size + 8,
            len,
            tensors,
        })
    }

    fn range(&self, name: &str, shape: &[u32]) -> Result<(u64, u64)> {
        let tensor = self
            .tensors
            .get(name)
            .with_context(|| format!("missing ASR f16 tensor {name}"))?;
        let [start, end] = tensor.data_offsets;
        let size = shape.iter().fold(2u64, |n, &d| n * u64::from(d));
        ensure!(
            tensor.dtype == "F16"
                && tensor.shape == shape
                && end.checked_sub(start) == Some(size)
                && end <= self.len - self.data_start,
            "invalid ASR f16 tensor {name}"
        );
        Ok((self.data_start + start, size))
    }

    pub(super) fn read(&mut self, name: &str, shape: &[u32], bytes: &mut Vec<u8>) -> Result<()> {
        let (start, size) = self.range(name, shape)?;
        bytes.resize(usize::try_from(size)?, 0);
        self.file.seek(SeekFrom::Start(start))?;
        self.file.read_exact(bytes)?;
        Ok(())
    }
}

// The uploads are synchronous; neither the loader nor Metal keeps a reference
// to this reusable transfer window after a call returns.
fn stream(
    file: &mut File,
    start: u64,
    size: u64,
    scratch: &mut [u8],
    upload: &mut impl FnMut(usize, usize, &[u8]) -> Result<()>,
) -> Result<()> {
    file.seek(SeekFrom::Start(start))?;
    let size = usize::try_from(size)?;
    let mut offset = 0;
    while offset < size {
        let bytes = &mut scratch[..(size - offset).min(TRANSFER_BYTES)];
        file.read_exact(bytes)?;
        upload(size, offset, bytes)?;
        offset += bytes.len();
    }
    Ok(())
}

fn head_name(tied: bool, name: &str) -> Result<&'static str> {
    // The tied checkpoint writes an explicit head. The pinned source tensor
    // hashes in qwen3-asr-reference.json match for the head and input embedding.
    // The artifacts' hashes verify their two different encodings of those bytes.
    match name {
        HEAD => Ok(HEAD),
        EMBEDDINGS if tied => Ok(EMBEDDINGS),
        _ => anyhow::bail!("ASR derived output head does not match the model config"),
    }
}

fn q8_size(tensor: &Q8Tensor, name: &str, shape: [u32; 2], offset: u64) -> Result<u64> {
    let [rows, width] = shape;
    let size = u64::from(rows) * u64::from(width / 32) * 34;
    ensure!(
        width % 32 == 0
            && tensor.name == name
            && tensor.shape == shape
            && tensor.byte_offset == offset
            && tensor.byte_length == size,
        "invalid ASR Q8_0 tensor {name}"
    );
    Ok(size)
}

pub(super) fn upload_decoder(
    config: &Config,
    artifacts: &VerifiedAsrArtifacts,
    mut upload: impl FnMut(usize, usize, &[u8]) -> Result<()>,
) -> Result<()> {
    let mut q8 = File::open(&artifacts.q8.object_path)?;
    let mut half = HalfPackage::open(&artifacts.f16_path)?;
    let lineage: Lineage = serde_json::from_reader(File::open(&artifacts.q8.metadata_path)?)?;
    let d = &config.dims;
    ensure!(
        lineage.format == "synapse-owned-decode-q8_0-v1"
            && lineage.family == "qwen3-asr-1.7b"
            && lineage.derived_digest == artifacts.q8.derived_digest
            && lineage.tensors.len() == d.layers as usize * 7 + 1,
        "invalid ASR Q8_0 lineage"
    );
    let mut inventory = lineage.tensors.iter();
    let mut offset = 0;
    let q_width = d.query_heads * d.head_dim;
    let kv_width = d.kv_heads * d.head_dim;
    let hidden = d.hidden;
    let mlp = d.intermediate;
    let mut scratch = vec![0; TRANSFER_BYTES];
    for i in 0..d.layers {
        let prefix = format!("thinker.model.layers.{i}");
        // Validate the canonical serialized order as well as shapes and byte
        // ranges: the Q8 object's pinned digest does not cover its sidecar.
        for (suffix, shape) in [
            ("self_attn.q_proj.weight", [q_width, hidden]),
            ("self_attn.k_proj.weight", [kv_width, hidden]),
            ("self_attn.v_proj.weight", [kv_width, hidden]),
            ("self_attn.o_proj.weight", [hidden, q_width]),
            ("mlp.gate_proj.weight", [mlp, hidden]),
            ("mlp.up_proj.weight", [mlp, hidden]),
            ("mlp.down_proj.weight", [hidden, mlp]),
        ] {
            let name = format!("{prefix}.{suffix}");
            let size = q8_size(
                inventory.next().context("missing ASR projection")?,
                &name,
                shape,
                offset,
            )?;
            stream(&mut q8, offset, size, &mut scratch, &mut upload)?;
            offset += size;
        }
        for (suffix, width) in [
            ("input_layernorm.weight", hidden),
            ("post_attention_layernorm.weight", hidden),
            ("self_attn.q_norm.weight", d.head_dim),
            ("self_attn.k_norm.weight", d.head_dim),
        ] {
            let (start, size) = half.range(&format!("{prefix}.{suffix}"), &[width])?;
            stream(&mut half.file, start, size, &mut scratch, &mut upload)?;
        }
    }
    let head = inventory.next().context("missing ASR output head")?;
    let name = head_name(config.tied, &head.name)?;
    let head_size = q8_size(head, name, [d.vocab, hidden], offset)?;
    ensure!(
        offset + head_size == q8.metadata()?.len(),
        "invalid ASR Q8_0 object size"
    );
    let (start, size) = half.range("thinker.model.norm.weight", &[hidden])?;
    stream(&mut half.file, start, size, &mut scratch, &mut upload)?;
    stream(&mut q8, offset, head_size, &mut scratch, &mut upload)?;
    // Keep f16 embeddings only to look up inputs. For an untied model this
    // matrix is separate from the head; for a tied model, the head still uses Q8.
    let (start, size) = half.range(EMBEDDINGS, &[d.vocab, hidden])?;
    stream(&mut half.file, start, size, &mut scratch, &mut upload)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_asr_pinned_config_and_head_policy() -> Result<()> {
        let config = Config::load(
            &Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../bench/parity/checkpoints/qwen3-asr-1.7b"),
        )?;
        assert_eq!(config.stop_ids, [151643, 151645]);
        assert_eq!(config.audio_id, 151676);
        assert!(config.tied);
        let record: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../bench/parity/reference/qwen3-asr-reference.json"
        ))?;
        let facts = &record["checkpoint_weight_facts"];
        let sources = &facts["source_tensors"];
        assert!(sources[HEAD]["sha256"].is_string());
        assert_eq!(sources[HEAD]["sha256"], sources[EMBEDDINGS]["sha256"]);
        assert_eq!(facts["loaded_head_embedding_share_storage"], true);
        assert_eq!(head_name(config.tied, HEAD)?, HEAD);
        assert_eq!(head_name(true, EMBEDDINGS)?, EMBEDDINGS);
        assert_eq!(head_name(false, HEAD)?, HEAD);
        assert!(head_name(false, EMBEDDINGS).is_err());
        Ok(())
    }

    #[test]
    fn qwen3_asr_rejects_relabelled_q8_ranges() {
        let tensor = Q8Tensor {
            name: HEAD.into(),
            shape: [10, 64],
            byte_offset: 680,
            byte_length: 680,
        };
        assert_eq!(q8_size(&tensor, HEAD, [10, 64], 680).unwrap(), 680);
        assert!(q8_size(&tensor, HEAD, [10, 64], 0).is_err());
        assert!(q8_size(&tensor, HEAD, [20, 32], 680).is_err());
        assert!(q8_size(&tensor, EMBEDDINGS, [10, 64], 680).is_err());
    }
}
