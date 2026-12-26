//! Backend-independent ASR artifacts and the mandatory verified load boundary.

use std::{
    collections::BTreeSet,
    fs::{self, File},
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::LazyLock,
};

use anyhow::{ensure, Context, Result};
use half::{bf16, f16};
use safetensors::tensor::Dtype;
use serde::{Deserialize, Serialize};

use super::{
    q8artifact::{self, CachedQ8Artifact, QuantizerFamily},
    tensor_source::TensorSource,
};
use crate::ArtifactError;

pub const QUANTIZER_REVISION: &str = "q8-ingest-v1";
pub const F16_PROFILE: &str = "qwen3-asr-1.7b-q8_0-f16-v1";

/// Pins shared by every ASR backend, stored on the source model in models.json.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AsrArtifactPins {
    pub quantizer_revision: String,
    pub q8_0_digest: String,
    pub f16_digest: String,
}

/// The checkpoint's digest and its artifact pins. Every load needs them, and
/// parsing the whole manifest for them each time would be wasted work.
static PINNED: LazyLock<(String, AsrArtifactPins)> = LazyLock::new(|| {
    let manifest: serde_json::Value =
        serde_json::from_str(include_str!("../../../bench/parity/models.json"))
            .expect("embedded manifest");
    let model = &manifest["models"]["qwen3-asr-1.7b"];
    let source_digest = model["checkpoint_digest"]
        .as_str()
        .expect("ASR checkpoint digest");
    let pins =
        serde_json::from_value(model["derived_artifacts"].clone()).expect("ASR artifact pins");
    (source_digest.to_owned(), pins)
});

/// Paths may reach an engine only after both files have passed the pinned hashes.
#[derive(Debug)]
pub struct VerifiedAsrArtifacts {
    pub q8: CachedQ8Artifact,
    pub f16_path: PathBuf,
}

/// Returns a file's SHA-256 as bare hex. Called with the file and the digest it
/// should have, so that an implementation can keep a record of files it already
/// hashed and answer from it while a file is provably unchanged.
pub type FileDigest<'a> = &'a dyn Fn(&Path, &str) -> Result<String>;

/// Hash the file, whatever its digest should be.
pub fn hash_file(path: &Path, _expected: &str) -> Result<String> {
    q8artifact::sha256_file(path)
}

/// Derive missing and damaged files, and check both files on *every* load, cold
/// or cached.
///
/// ASR engine and catalog callers must use this boundary so both artifact files
/// are verified before their paths are returned. `digest` reads each file's
/// digest: [`hash_file`], or a caller's record of unchanged files.
/// No path is returned on a mismatch; the typed cause is `ArtifactPoisoned`.
/// Callers must propagate that error rather than using unverified artifacts.
pub fn load_verified_asr_artifacts(
    source: &Path,
    cache: &Path,
    digest: FileDigest<'_>,
) -> Result<VerifiedAsrArtifacts> {
    let (source_digest, pins) = &*PINNED;
    load_with_pins(source, cache, source_digest, pins, digest)
}

fn load_with_pins(
    source: &Path,
    cache: &Path,
    source_digest: &str,
    pins: &AsrArtifactPins,
    digest: FileDigest<'_>,
) -> Result<VerifiedAsrArtifacts> {
    let q8_pin = bare(&pins.q8_0_digest);
    let f16_pin = bare(&pins.f16_digest);
    loop {
        let q8 = q8artifact::derive_q8_reading(
            source,
            cache,
            QuantizerFamily::Qwen3Asr,
            source_digest,
            &pins.quantizer_revision,
            // A cached file that can't be read counts as a wrong one.
            &|path| Ok(digest(path, q8_pin).unwrap_or_default()),
        )?;
        let f16_cached = f16_path(&q8).is_file();
        let f16_path = derive_f16(source, &q8)?;
        // The sidecar records the original digest; it cannot prove the object is unchanged.
        // A reused object was just read for its digest; a new one is read back.
        let q8_digest = if q8.reused {
            q8.derived_digest.clone()
        } else {
            digest(&q8.object_path, q8_pin)?
        };
        let f16_digest = match digest(&f16_path, f16_pin) {
            Err(_) if f16_cached => String::new(),
            read => read?,
        };
        let files = [
            (&q8.object_path, q8_digest == q8_pin, q8.reused),
            (&f16_path, f16_digest == f16_pin, f16_cached),
        ];
        if files.iter().all(|(_, right, _)| *right) {
            return Ok(VerifiedAsrArtifacts { q8, f16_path });
        }
        // Both files are made from the download, so a wrong one from an earlier
        // load is made again: nothing else would ever repair it. The deletion can
        // fail while an engine or another program has the file open.
        for (path, _, cached) in files.iter().filter(|(_, right, _)| !right) {
            if !cached {
                return Err(ArtifactError::ArtifactPoisoned.into());
            }
            fs::remove_file(path).with_context(|| format!("replace damaged {}", path.display()))?;
        }
    }
}

fn bare(digest: &str) -> &str {
    digest.strip_prefix("sha256:").unwrap_or(digest)
}

#[cfg(test)]
#[path = "q8asr_tests.rs"]
mod tests;

fn f16_path(q8: &CachedQ8Artifact) -> PathBuf {
    q8.object_path.with_file_name("remaining.f16.safetensors")
}

/// Write the canonical F16 package for tensors not stored in the Q8 object.
pub fn derive_f16(source: &Path, q8: &CachedQ8Artifact) -> Result<PathBuf> {
    let output = f16_path(q8);
    if output.is_file() {
        return Ok(output);
    }
    let tensors = TensorSource::open(source)?;
    let config = serde_json::from_slice(&fs::read(tensors.root.join("config.json"))?)?;
    let names = q8artifact::tensor_order(QuantizerFamily::Qwen3Asr, &config, &tensors)?;
    let quantized = names
        .iter()
        .map(|name| tensors.resolve(name))
        .collect::<Result<BTreeSet<_>>>()?;
    let remaining = tensors
        .tensors
        .iter()
        .filter(|(name, _)| {
            name.as_str() == "thinker.model.embed_tokens.weight"
                || !quantized.contains(name.as_str())
        })
        .collect::<Vec<_>>();
    // Match parity's conversion-rule-v1 package header exactly, without retaining
    // its all-tensors output buffer. Tensor data is appended one tensor at a time.
    let mut header =
        format!("{{\"__metadata__\":{{\"conversion_rule\":\"v1\",\"profile\":\"{F16_PROFILE}\"}}");
    let mut offset = 0_u64;
    for (name, tensor) in &remaining {
        let elements = tensor
            .shape
            .iter()
            .try_fold(1_u64, |n, d| n.checked_mul(*d as u64))
            .context("f16 shape overflow")?;
        let end = offset
            .checked_add(elements.checked_mul(2).context("f16 size overflow")?)
            .context("f16 offset overflow")?;
        header.push_str(&format!(
            ",{}:{{\"dtype\":\"F16\",\"shape\":{},\"data_offsets\":[{offset},{end}]}}",
            serde_json::to_string(name)?,
            serde_json::to_string(&tensor.shape)?
        ));
        offset = end;
    }
    header.push('}');
    while header.len() % 8 != 0 {
        header.push(' ');
    }
    let temp = output.with_extension(format!("{}.{}.tmp", std::process::id(), crate::now_ms()));
    let result = (|| -> Result<()> {
        let mut writer = BufWriter::new(File::create(&temp)?);
        writer.write_all(&(header.len() as u64).to_le_bytes())?;
        writer.write_all(header.as_bytes())?;
        for (name, _) in remaining {
            let (record, mut bytes) = tensors.read(name)?;
            let width = match record.dtype {
                Dtype::BF16 | Dtype::F16 => 2,
                Dtype::F32 => 4,
                dtype => anyhow::bail!("unsupported f16 tensor {name}: {dtype:?}"),
            };
            let elements = bytes.len() / width;
            for index in 0..elements {
                let input = &bytes[index * width..(index + 1) * width];
                let value = match record.dtype {
                    Dtype::BF16 => bf16::from_bits(u16::from_le_bytes(input.try_into()?)).to_f32(),
                    Dtype::F16 => f16::from_bits(u16::from_le_bytes(input.try_into()?)).to_f32(),
                    Dtype::F32 => f32::from_le_bytes(input.try_into()?),
                    _ => unreachable!(),
                };
                let rounded = f16::from_f32(value);
                ensure!(
                    value.is_finite() && rounded.is_finite(),
                    "non-finite f16 weight in {name}"
                );
                bytes[index * 2..index * 2 + 2].copy_from_slice(&rounded.to_bits().to_le_bytes());
            }
            writer.write_all(&bytes[..elements * 2])?;
        }
        writer.flush()?;
        writer.get_ref().sync_all()?;
        fs::rename(&temp, &output)?;
        Ok(())
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result?;
    Ok(output)
}
