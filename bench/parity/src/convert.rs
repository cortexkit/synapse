//! Conversion rule `v1`: pinned checkpoint to canonical converted package.
//!
//! Each worker profile (CUDA, Vulkan, direct ANE) loads exactly one package,
//! produced only by this converter. For every output tensor:
//!
//! - a tensor in the profile's fp32 list is stored as F32. An untransformed
//!   tensor is widened from the checkpoint exactly (f16, bf16 and f32 all
//!   widen to f32 without rounding), so an f32 source is copied bit for bit;
//! - every other tensor is stored as F16 with IEEE round-to-nearest-even,
//!   `half::f16::from_f32` applied to the value widened to f32. A finite value
//!   that rounds to infinity is an error, not a silent overflow;
//! - when the profile names a rotation, the rotated tensors are computed in
//!   f64 with a fixed summation order, rounded once to f32, and then stored
//!   by the two rules above.
//!
//! The package layout is `safetensors::write_package`: tensors in
//! lexicographic name order and `__metadata__` exactly the profile id and
//! `conversion_rule: v1`. Its SHA-256 is the profile's
//! `converted_package_digest`.
//!
//! Conversion also runs on customers' computers, at the first use of a model
//! of up to 2.5 GB. It therefore maps the checkpoint and writes the package a
//! small piece at a time, so its own memory stays at a few megabytes whatever
//! the size of the model.
//!
//! ModernBERT residual-stream rotation (scope `modernbert-residual-stream-v1`,
//! which centers the residual stream and folds normalization scales into
//! the surrounding projections). Weights use
//! the checkpoint's `[out, in]` layout, applied as `y = x Wᵀ` to row vectors;
//! `Q` is the `d × d` matrix `hadamard::generate` builds, `C = I − 11ᵀ/d`, and `γ` are the
//! LayerNorm scales:
//!
//! - token embeddings: each row centered, then `E C Q`;
//! - each layer's attention QKV and MLP input weights: the consuming norm's
//!   `γ` folded into the input columns, then right-multiplied by `Q` (layer
//!   0's QKV takes the embedding norm's `γ`, since layer 0 has no attention
//!   norm);
//! - each layer's attention output and MLP output weights: centered over
//!   output rows, then left-multiplied by `Qᵀ`;
//! - new `rotation_in.weight` = `Qᵀ C diag(γ_embedding) Q`, the first layer's
//!   residual projection, and new `rotation_out.weight` = `diag(γ_final) Q`,
//!   the final unrotation;
//! - the four norm scale families are folded away and not stored, so every
//!   norm becomes parameter-free.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{BufWriter, Write};
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::arch::expected_tensors;
use crate::canonical::sha256_file;
use crate::hadamard;
use crate::manifest::{Family, Fp32Tensors, Manifest, Model, Profile};
use crate::rules::{MODERNBERT_ROTATION, ROTATION_IN_KEY, ROTATION_OUT_KEY};
use crate::safetensors::{
    package_header, package_metadata, widen, Checkpoint, HeaderEntry, StDType,
};
use crate::{perr, ParityError, Result};

/// Elements encoded at a time.
const CHUNK_ELEMENTS: usize = 64 * 1024;
/// Bytes collected before a write to the output, and hashed at a time.
const WRITE_BYTES: usize = 1 << 20;

/// Why a conversion failed. A failed write is kept apart from a checkpoint
/// that can't be converted, because only the first one (a full disk, say) can
/// be cured by the user, and the caller needs the `io::Error` to tell.
#[derive(Debug)]
pub enum ConvertError {
    Checkpoint(ParityError),
    Write(std::io::Error),
}

impl std::fmt::Display for ConvertError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Checkpoint(error) => error.fmt(f),
            Self::Write(error) => write!(f, "write the converted package: {error}"),
        }
    }
}

impl std::error::Error for ConvertError {}

impl From<ParityError> for ConvertError {
    fn from(error: ParityError) -> Self {
        Self::Checkpoint(error)
    }
}

impl From<ConvertError> for ParityError {
    fn from(error: ConvertError) -> Self {
        Self(error.to_string())
    }
}

/// What a finished conversion wrote.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvertedPackage {
    /// Lowercase hex SHA-256 of the package.
    pub sha256: String,
    pub bytes: u64,
}

/// f16 rounding mode. Only `NearestEven` is conversion rule `v1`; the other
/// mode exists so tests can show a package rounded toward zero is caught.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rounding {
    NearestEven,
    #[cfg_attr(not(test), allow(dead_code))]
    TowardZero,
}

/// Deliberate faults in the rotation fold, used only by tests to show each
/// one changes the package digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FoldFault {
    None,
    #[cfg_attr(not(test), allow(dead_code))]
    SwapSide,
    #[cfg_attr(not(test), allow(dead_code))]
    SkipTensor(String),
}

/// How one rotated tensor is computed.
enum Fold {
    /// `W Q`, with each row of `W` centered first. The token embeddings.
    CenterThenRight,
    /// `W diag(γ) Q`.
    ScaleThenRight(Vec<f64>),
    /// `Qᵀ W`, with each column of `W` centered first.
    CenterThenLeft,
    /// One of the two `d × d` projections the checkpoint does not have.
    Projection(Vec<f64>),
}

/// The rotation of one ModernBERT checkpoint: which tensors it computes and
/// which it folds away. The large tensors are computed only when they are
/// written, because all of them together in f64 would need over a gigabyte.
struct Rotation<'a> {
    q: &'a [f64],
    qt: Vec<f64>,
    d: usize,
    swap_side: bool,
    folds: BTreeMap<String, Fold>,
    dropped: Vec<String>,
}

/// Where the bytes of a package tensor come from.
enum Source<'a> {
    /// The checkpoint's bytes, unchanged.
    Copy,
    /// The checkpoint's values, stored in the package's dtype.
    Encode,
    Rotated(&'a Rotation<'a>, &'a Fold),
}

struct PlannedTensor<'a> {
    name: String,
    dtype: StDType,
    shape: Vec<u64>,
    source: Source<'a>,
}

impl PlannedTensor<'_> {
    fn byte_len(&self) -> usize {
        self.shape.iter().product::<u64>() as usize * self.dtype.size()
    }
}

/// Hashes and counts the bytes that reach the writer it wraps.
struct HashingWriter<W> {
    inner: W,
    hasher: Sha256,
    bytes: u64,
}

impl<W: Write> Write for HashingWriter<W> {
    fn write(&mut self, buffer: &[u8]) -> std::io::Result<usize> {
        // A tensor copied from the mapped checkpoint arrives as one large
        // slice. Taking it in pieces hashes each piece while its pages are
        // still in memory from being written.
        let written = self.inner.write(&buffer[..buffer.len().min(WRITE_BYTES)])?;
        self.hasher.update(&buffer[..written]);
        self.bytes += written as u64;
        Ok(written)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

/// Regenerate a manifest rotation matrix and check it against its pinned
/// digest.
pub fn load_rotation(manifest: &Manifest, name: &str) -> Result<Vec<f64>> {
    let rotation = manifest
        .rotations
        .get(name)
        .ok_or_else(|| perr!("unknown rotation `{name}`"))?;
    hadamard::regenerate_checked(name, rotation)
}

/// Convert a checkpoint file into the package file `output`, replacing any
/// file of that name. On an error `output` may be left incomplete, and the
/// caller deletes it.
pub fn convert_profile_file(
    manifest: &Manifest,
    profile_id: &str,
    checkpoint_path: &Path,
    output: &Path,
) -> std::result::Result<ConvertedPackage, ConvertError> {
    let checkpoint = open_pinned(manifest, profile_id, checkpoint_path)?;
    let file = std::fs::File::create(output).map_err(ConvertError::Write)?;
    convert_profile(manifest, profile_id, &checkpoint, file)
}

/// Digest and size of the package a checkpoint file converts to, without
/// storing the package.
pub fn converted_package(
    manifest: &Manifest,
    profile_id: &str,
    checkpoint_path: &Path,
) -> std::result::Result<ConvertedPackage, ConvertError> {
    let checkpoint = open_pinned(manifest, profile_id, checkpoint_path)?;
    convert_profile(manifest, profile_id, &checkpoint, std::io::sink())
}

/// Open the checkpoint of a profile's model after checking its pinned digest.
fn open_pinned(manifest: &Manifest, profile_id: &str, path: &Path) -> Result<Checkpoint> {
    let profile = manifest
        .profiles
        .get(profile_id)
        .ok_or_else(|| perr!("unknown profile `{profile_id}`"))?;
    let model = manifest.model(&profile.model)?;
    let pinned = model
        .files
        .get("model.safetensors")
        .ok_or_else(|| perr!("{}: no pinned model.safetensors digest", profile.model))?;
    // Hashed through ordinary reads rather than through the mapping, because a
    // disk that can't read the file then returns an error; reading a mapped
    // page of such a file would end the process.
    let actual = sha256_file(path).map_err(|error| perr!("hash {}: {error}", path.display()))?;
    if &actual != pinned {
        return Err(perr!(
            "{} has SHA-256 {actual}, manifest pins {pinned}",
            path.display()
        ));
    }
    Checkpoint::open(path)
}

/// Convert one profile from an opened checkpoint and write the package to
/// `out`.
fn convert_profile(
    manifest: &Manifest,
    profile_id: &str,
    checkpoint: &Checkpoint,
    out: impl Write,
) -> std::result::Result<ConvertedPackage, ConvertError> {
    let profile = manifest
        .profiles
        .get(profile_id)
        .ok_or_else(|| perr!("unknown profile `{profile_id}`"))?;
    let rotation = match profile.rotation.as_deref() {
        None | Some("none") => None,
        Some(name) => Some(load_rotation(manifest, name)?),
    };
    convert_with(
        manifest.model(&profile.model)?,
        profile_id,
        profile,
        checkpoint,
        rotation.as_deref(),
        Rounding::NearestEven,
        &FoldFault::None,
        out,
    )
}

#[allow(clippy::too_many_arguments)]
fn convert_with(
    model: &Model,
    profile_id: &str,
    profile: &Profile,
    checkpoint: &Checkpoint,
    rotation: Option<&[f64]>,
    rounding: Rounding,
    fault: &FoldFault,
    out: impl Write,
) -> std::result::Result<ConvertedPackage, ConvertError> {
    if !profile.lane.is_worker() {
        return Err(perr!(
            "profile `{profile_id}` is in-process Metal and has no converted package"
        )
        .into());
    }
    let expected = expected_tensors(model)?;
    for (name, shape) in &expected {
        let info = checkpoint.info(name)?;
        if &info.shape != shape {
            return Err(perr!(
                "checkpoint tensor `{name}` has shape {:?}, expected {shape:?}",
                info.shape
            )
            .into());
        }
    }
    if let Some(extra) = checkpoint
        .header
        .tensors
        .keys()
        .find(|name| !expected.contains_key(*name))
    {
        return Err(perr!("checkpoint has unexpected tensor `{extra}`").into());
    }

    let rotation = match (profile.rotation.as_deref(), rotation) {
        (None | Some("none"), None) => None,
        (Some(MODERNBERT_ROTATION), Some(q)) => {
            if model.architecture.family != Family::Modernbert {
                return Err(
                    perr!("rotation `{MODERNBERT_ROTATION}` applies only to ModernBERT").into(),
                );
            }
            Some(fold_modernbert(model, checkpoint, q, fault)?)
        }
        (name, matrix) => {
            return Err(perr!(
                "profile `{profile_id}` rotation {name:?} with matrix present = {}",
                matrix.is_some()
            )
            .into())
        }
    };

    let plan = plan_tensors(
        model,
        profile,
        checkpoint,
        &expected,
        rotation.as_ref(),
        rounding,
    )?;
    let entries: Vec<HeaderEntry> = plan
        .iter()
        .map(|t| (t.name.as_str(), t.dtype, t.shape.as_slice(), t.byte_len()))
        .collect();
    let mut out = BufWriter::with_capacity(
        WRITE_BYTES,
        HashingWriter {
            inner: out,
            hasher: Sha256::new(),
            bytes: 0,
        },
    );
    out.write_all(&package_header(&package_metadata(profile_id), &entries))
        .map_err(ConvertError::Write)?;
    for tensor in &plan {
        write_tensor(tensor, checkpoint, rounding, &mut out)?;
    }
    let written = out
        .into_inner()
        .map_err(|error| ConvertError::Write(error.into_error()))?;
    Ok(ConvertedPackage {
        sha256: written
            .hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect(),
        bytes: written.bytes,
    })
}

/// Decide every package tensor's dtype, shape and source, in package order.
fn plan_tensors<'a>(
    model: &Model,
    profile: &Profile,
    checkpoint: &Checkpoint,
    expected: &BTreeMap<String, Vec<u64>>,
    rotation: Option<&'a Rotation<'a>>,
    rounding: Rounding,
) -> Result<Vec<PlannedTensor<'a>>> {
    let mut names: BTreeSet<&String> = expected.keys().collect();
    if let Some(rotation) = rotation {
        names.retain(|name| !rotation.dropped.contains(name));
        names.extend(rotation.folds.keys());
    }
    if let Fp32Tensors::List(kept) = &profile.fp32_tensors {
        if let Some(missing) = kept.iter().find(|name| !names.contains(name)) {
            return Err(perr!("fp32 tensor `{missing}` is not in the package"));
        }
    }
    let mut plan = Vec::with_capacity(names.len());
    for name in names {
        let fp32 = match &profile.fp32_tensors {
            Fp32Tensors::All(_) => true,
            Fp32Tensors::List(kept) => kept.contains(name),
        };
        let mut dtype = if fp32 { StDType::F32 } else { StDType::F16 };
        let fold = rotation.and_then(|r| Some((r, r.folds.get(name)?)));
        let (shape, source) = if let Some((rotation, fold)) = fold {
            // A rotated tensor keeps its checkpoint shape; the two added
            // projections are `d × d`.
            let square = vec![rotation.d as u64; 2];
            (
                expected.get(name).cloned().unwrap_or(square),
                Source::Rotated(rotation, fold),
            )
        } else {
            let info = checkpoint.info(name)?;
            let source = if info.dtype == StDType::I64 {
                if model.architecture.family != Family::ParakeetTdt
                    || !name.ends_with(".conv.norm.num_batches_tracked")
                    || !info.shape.is_empty()
                {
                    return Err(perr!("unexpected integer tensor `{name}`"));
                }
                // BatchNorm's inference-unused scalar counter is retained
                // losslessly, rather than rounded as a floating-point weight.
                dtype = StDType::I64;
                Source::Copy
            } else if info.dtype == dtype && (fp32 || rounding == Rounding::NearestEven) {
                // f32 to f32 needs no rounding, and f16 to f16 is the identity
                // under any rounding mode that returns representable values
                // unchanged.
                Source::Copy
            } else {
                Source::Encode
            };
            (info.shape.clone(), source)
        };
        plan.push(PlannedTensor {
            name: name.clone(),
            dtype,
            shape,
            source,
        });
    }
    Ok(plan)
}

fn write_tensor(
    tensor: &PlannedTensor,
    checkpoint: &Checkpoint,
    rounding: Rounding,
    out: &mut impl Write,
) -> std::result::Result<(), ConvertError> {
    let name = tensor.name.as_str();
    let mut bytes = Vec::new();
    let mut store = |values: &[f32]| {
        encode(name, values, tensor.dtype, rounding, &mut bytes)?;
        out.write_all(&bytes).map_err(ConvertError::Write)
    };
    match tensor.source {
        Source::Copy => out
            .write_all(checkpoint.raw(name)?.1)
            .map_err(ConvertError::Write),
        Source::Encode => {
            let (info, raw) = checkpoint.raw(name)?;
            let mut values = Vec::new();
            for chunk in raw.chunks(CHUNK_ELEMENTS * info.dtype.size()) {
                widen(name, info.dtype, chunk, &mut values)?;
                store(&values)?;
            }
            Ok(())
        }
        Source::Rotated(rotation, fold) => rotation.write(name, fold, checkpoint, |rotated| {
            let values: Vec<f32> = rotated.iter().map(|v| *v as f32).collect();
            store(&values)
        }),
    }
}

/// Replace `bytes` with `values` stored as `dtype`, which is F32 or F16.
fn encode(
    name: &str,
    values: &[f32],
    dtype: StDType,
    rounding: Rounding,
    bytes: &mut Vec<u8>,
) -> Result<()> {
    bytes.clear();
    if dtype == StDType::F32 {
        bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
        return Ok(());
    }
    for &value in values {
        let half = round_f16(value, rounding);
        if value.is_finite() && !half.is_finite() {
            return Err(perr!("tensor `{name}` value {value} overflows f16"));
        }
        bytes.extend(half.to_le_bytes());
    }
    Ok(())
}

fn round_f16(value: f32, rounding: Rounding) -> half::f16 {
    let nearest = half::f16::from_f32(value);
    match rounding {
        Rounding::NearestEven => nearest,
        Rounding::TowardZero => {
            if nearest.is_finite() && nearest.to_f32().abs() > value.abs() {
                // One step toward zero in magnitude.
                half::f16::from_bits(nearest.to_bits() - 1)
            } else {
                nearest
            }
        }
    }
}

/// `a` (`m × k`) times `b` (`k × n`), row-major. Each output element sums its
/// `k` products in ascending `k` order, starting from zero; the loop order
/// keeps that order whatever the compiler vectorizes, so results are
/// reproducible bit for bit.
pub(crate) fn matmul(a: &[f64], m: usize, k: usize, b: &[f64], n: usize) -> Vec<f64> {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        let out = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let scale = a[i * k + p];
            let row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                out[j] += scale * row[j];
            }
        }
    }
    c
}

fn transpose(a: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut t = vec![0.0; a.len()];
    for i in 0..rows {
        for j in 0..cols {
            t[j * rows + i] = a[i * cols + j];
        }
    }
    t
}

fn values_f64(checkpoint: &Checkpoint, name: &str) -> Result<(Vec<u64>, Vec<f64>)> {
    let shape = checkpoint.info(name)?.shape.clone();
    let values = checkpoint
        .values_f32(name)?
        .into_iter()
        .map(f64::from)
        .collect();
    Ok((shape, values))
}

/// Subtract each row's mean (summed in ascending column order).
fn center_rows(values: &mut [f64], cols: usize) {
    for row in values.chunks_exact_mut(cols) {
        let mean = row.iter().sum::<f64>() / cols as f64;
        row.iter_mut().for_each(|v| *v -= mean);
    }
}

/// Subtract each column's mean over the rows (summed in ascending row order).
fn center_columns(values: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        let mean = (0..rows).map(|i| values[i * cols + j]).sum::<f64>() / rows as f64;
        for i in 0..rows {
            values[i * cols + j] -= mean;
        }
    }
}

fn scale_columns(values: &mut [f64], cols: usize, gamma: &[f64]) {
    for row in values.chunks_exact_mut(cols) {
        row.iter_mut().zip(gamma).for_each(|(v, g)| *v *= g);
    }
}

fn fold_modernbert<'a>(
    model: &Model,
    checkpoint: &Checkpoint,
    q: &'a [f64],
    fault: &FoldFault,
) -> Result<Rotation<'a>> {
    let p = model.tensor_prefix.as_str();
    let d = model.architecture.int("hidden_size")? as usize;
    let layers = model.architecture.int("num_hidden_layers")?;
    if q.len() != d * d {
        return Err(perr!("rotation matrix is not {d}x{d}"));
    }
    let qt = transpose(q, d, d);
    let gamma = |name: &str| -> Result<Vec<f64>> { Ok(values_f64(checkpoint, name)?.1) };
    let mut folds = BTreeMap::new();
    let mut dropped = Vec::new();

    let embedding_norm = format!("{p}embeddings.norm.weight");
    let gamma_embedding = gamma(&embedding_norm)?;
    folds.insert(
        format!("{p}embeddings.tok_embeddings.weight"),
        Fold::CenterThenRight,
    );

    for layer in 0..layers {
        let l = format!("{p}layers.{layer}");
        let attention_gamma = if layer == 0 {
            gamma_embedding.clone()
        } else {
            gamma(&format!("{l}.attn_norm.weight"))?
        };
        folds.insert(
            format!("{l}.attn.Wqkv.weight"),
            Fold::ScaleThenRight(attention_gamma),
        );
        folds.insert(
            format!("{l}.mlp.Wi.weight"),
            Fold::ScaleThenRight(gamma(&format!("{l}.mlp_norm.weight"))?),
        );
        folds.insert(format!("{l}.attn.Wo.weight"), Fold::CenterThenLeft);
        folds.insert(format!("{l}.mlp.Wo.weight"), Fold::CenterThenLeft);
        if layer > 0 {
            dropped.push(format!("{l}.attn_norm.weight"));
        }
        dropped.push(format!("{l}.mlp_norm.weight"));
    }

    // rotation_in = Qᵀ · C · diag(γ_embedding) · Q
    let mut c_gamma = vec![0.0f64; d * d];
    for i in 0..d {
        for j in 0..d {
            let centering = if i == j { 1.0 } else { 0.0 } - 1.0 / d as f64;
            c_gamma[i * d + j] = centering * gamma_embedding[j];
        }
    }
    let rotation_in = matmul(&matmul(&qt, d, d, &c_gamma, d), d, d, q, d);
    folds.insert(ROTATION_IN_KEY.to_string(), Fold::Projection(rotation_in));

    // rotation_out = diag(γ_final) · Q
    let final_norm = format!("{p}final_norm.weight");
    let gamma_final = gamma(&final_norm)?;
    let mut rotation_out = q.to_vec();
    for (i, row) in rotation_out.chunks_exact_mut(d).enumerate() {
        row.iter_mut().for_each(|v| *v *= gamma_final[i]);
    }
    folds.insert(ROTATION_OUT_KEY.to_string(), Fold::Projection(rotation_out));

    dropped.push(embedding_norm);
    dropped.push(final_norm);
    // A skipped in-scope tensor is neither rotated nor dropped: it passes
    // through from the checkpoint unrotated.
    if let FoldFault::SkipTensor(name) = fault {
        folds.remove(name);
        dropped.retain(|d| d != name);
    }
    Ok(Rotation {
        q,
        qt,
        d,
        swap_side: *fault == FoldFault::SwapSide,
        folds,
        dropped,
    })
}

impl Rotation<'_> {
    /// Compute one rotated tensor and pass its values, in row-major order, to
    /// `store`.
    fn write(
        &self,
        name: &str,
        fold: &Fold,
        checkpoint: &Checkpoint,
        mut store: impl FnMut(&[f64]) -> std::result::Result<(), ConvertError>,
    ) -> std::result::Result<(), ConvertError> {
        let d = self.d;
        match fold {
            Fold::Projection(values) => store(values),
            // Row `i` of `W Q` depends on row `i` of `W` alone, so the token
            // embeddings, by far the largest tensor, are never held as f64.
            Fold::CenterThenRight | Fold::ScaleThenRight(_) => {
                // The side-swap fault computes `(Q Wᵀ)ᵀ = W Qᵀ` instead: the
                // same product with Q applied from the other side of the
                // transposed weight.
                let matrix = if self.swap_side { &self.qt } else { self.q };
                let (info, raw) = checkpoint.raw(name)?;
                let mut row = Vec::with_capacity(d);
                for raw_row in raw.chunks(d * info.dtype.size()) {
                    widen(name, info.dtype, raw_row, &mut row)?;
                    let mut values: Vec<f64> = row.iter().copied().map(f64::from).collect();
                    match fold {
                        Fold::ScaleThenRight(gamma) => scale_columns(&mut values, d, gamma),
                        _ => center_rows(&mut values, d),
                    }
                    store(&matmul(&values, 1, d, matrix, d))?;
                }
                Ok(())
            }
            Fold::CenterThenLeft => {
                let (shape, mut values) = values_f64(checkpoint, name)?;
                let cols = shape[1] as usize;
                center_columns(&mut values, d, cols);
                // `Qᵀ W`; the side-swap fault computes `(Wᵀ Qᵀ)ᵀ = Q W` instead.
                store(&if self.swap_side {
                    transpose(
                        &matmul(&transpose(&values, d, cols), cols, d, &self.qt, d),
                        cols,
                        d,
                    )
                } else {
                    matmul(&self.qt, d, d, &values, cols)
                })
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::canonical::sha256_hex;
    use crate::manifest::{Manifest, MANIFEST_FILE};
    use crate::safetensors::{
        verify_package_structure, write_package, write_package_with, Header, PackageTensor,
    };
    use serde_json::json;

    fn manifest() -> Manifest {
        Manifest::load(&crate::parity_dir().join(MANIFEST_FILE)).unwrap()
    }

    /// A pinned model shrunk to two layers of width 12, so the full
    /// conversion, rotation included, runs in milliseconds.
    fn tiny_model(manifest: &Manifest, slug: &str) -> Model {
        let mut model = manifest.model(slug).unwrap().clone();
        let mut sizes = vec![
            ("num_hidden_layers", 2),
            ("hidden_size", 12),
            ("intermediate_size", 6),
            ("vocab_size", 5),
        ];
        match model.architecture.family {
            Family::Modernbert => {}
            Family::Qwen3 => sizes.extend([
                ("num_attention_heads", 2),
                ("num_key_value_heads", 1),
                ("head_dim", 4),
            ]),
            Family::ParakeetTdt => sizes.extend([
                ("num_attention_heads", 2),
                ("num_mel_bins", 8),
                ("subsampling_conv_channels", 4),
                ("decoder_hidden_size", 3),
            ]),
            Family::Qwen3Asr => panic!("Qwen3-ASR has no converted worker package"),
        }
        for (name, size) in sizes {
            model.architecture.params.insert(name.into(), json!(size));
        }
        model
    }

    fn encode_values(values: &[f32], dtype: StDType) -> Vec<u8> {
        match dtype {
            StDType::I64 => panic!("floating-point fixture cannot contain integer tensors"),
            StDType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            StDType::F16 => values
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
                .collect(),
            StDType::Bf16 => values
                .iter()
                .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
                .collect(),
        }
    }

    /// A checkpoint holding every tensor the tiny model needs, with
    /// deterministic values. The first two elements of every non-norm tensor
    /// are chosen to separate rounding modes when the source is f32.
    fn tiny_checkpoint(model: &Model, dtype: StDType) -> Checkpoint {
        let mut tensors = BTreeMap::new();
        for (index, (name, shape)) in expected_tensors(model).unwrap().into_iter().enumerate() {
            if name.ends_with(".num_batches_tracked") {
                tensors.insert(
                    name,
                    PackageTensor {
                        dtype: StDType::I64,
                        shape,
                        bytes: (1_i64 << 40).to_le_bytes().to_vec(),
                    },
                );
                continue;
            }
            let count = shape.iter().product::<u64>() as usize;
            let values: Vec<f32> = (0..count)
                .map(|i| {
                    if name.ends_with("norm.weight") {
                        1.0 + (i % 7) as f32 / 16.0
                    } else if i == 0 {
                        // Halfway between two f16 values: nearest-even rounds
                        // down, as round-toward-zero does.
                        1.0 + 2f32.powi(-11)
                    } else if i == 1 {
                        // Above halfway: nearest-even rounds up, toward-zero
                        // rounds down.
                        1.0 + 2f32.powi(-11) + 2f32.powi(-13)
                    } else if i == 2 {
                        // Subnormal in f16.
                        1.3 * 2f32.powi(-20)
                    } else if i == 3 {
                        -0.0
                    } else {
                        ((i * 37 + index * 11) % 101) as f32 / 50.0 - 1.0
                    }
                })
                .collect();
            tensors.insert(
                name,
                PackageTensor {
                    dtype,
                    shape,
                    bytes: encode_values(&values, dtype),
                },
            );
        }
        let bytes = write_package_with(&[("format", "pt")], tensors.iter().collect());
        Checkpoint::from_bytes(bytes).unwrap()
    }

    /// A 12x12 orthogonal matrix: the order-12 Hadamard matrix with random
    /// column signs, scaled by 1/sqrt(12). It is not symmetric, so applying
    /// it from the wrong side gives a different result.
    fn tiny_rotation() -> Vec<f64> {
        let h12: [[i8; 12]; 12] = [
            [1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
            [1, 1, -1, 1, -1, -1, -1, 1, 1, 1, -1, 1],
            [1, 1, 1, -1, 1, -1, -1, -1, 1, 1, 1, -1],
            [1, -1, 1, 1, -1, 1, -1, -1, -1, 1, 1, 1],
            [1, 1, -1, 1, 1, -1, 1, -1, -1, -1, 1, 1],
            [1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1, 1],
            [1, 1, 1, 1, -1, 1, 1, -1, 1, -1, -1, -1],
            [1, -1, 1, 1, 1, -1, 1, 1, -1, 1, -1, -1],
            [1, -1, -1, 1, 1, 1, -1, 1, 1, -1, 1, -1],
            [1, -1, -1, -1, 1, 1, 1, -1, 1, 1, -1, 1],
            [1, 1, -1, -1, -1, 1, 1, 1, -1, 1, 1, -1],
            [1, -1, 1, -1, -1, -1, 1, 1, 1, -1, 1, 1],
        ];
        let signs = [1, -1, -1, 1, 1, 1, -1, 1, -1, -1, 1, 1];
        let scale = 1.0 / 12f64.sqrt();
        let mut q = Vec::with_capacity(144);
        for row in h12 {
            for (j, value) in row.into_iter().enumerate() {
                q.push(f64::from(value) * f64::from(signs[j]) * scale);
            }
        }
        q
    }

    fn header_of(bytes: &[u8]) -> Header {
        let (header, _) = crate::safetensors::split_file(bytes).unwrap();
        crate::safetensors::parse_header_json(header).unwrap()
    }

    struct Fixture {
        model: Model,
        profile: Profile,
        id: String,
    }

    fn fixture(profile_id: &str) -> Fixture {
        let manifest = manifest();
        let mut profile = manifest.profiles[profile_id].clone();
        let model = tiny_model(&manifest, &profile.model);
        // The pinned lists may name layers the shrunk model does not have.
        if let Fp32Tensors::List(kept) = &mut profile.fp32_tensors {
            let present = expected_tensors(&model).unwrap();
            kept.retain(|name| {
                present.contains_key(name) || [ROTATION_IN_KEY, ROTATION_OUT_KEY].contains(&&**name)
            });
        }
        Fixture {
            model,
            profile,
            id: profile_id.to_string(),
        }
    }

    fn convert_fixture(
        f: &Fixture,
        checkpoint: &Checkpoint,
        q: Option<&[f64]>,
        rounding: Rounding,
        fault: &FoldFault,
    ) -> Vec<u8> {
        let mut package = Vec::new();
        let written = convert_with(
            &f.model,
            &f.id,
            &f.profile,
            checkpoint,
            q,
            rounding,
            fault,
            &mut package,
        )
        .unwrap();
        assert_eq!(written.sha256, sha256_hex(&package));
        assert_eq!(written.bytes, package.len() as u64);
        package
    }

    /// Digests of packages converted from shrunk checkpoints. Installed models
    /// are recognised by the digest of their converted package, so a change
    /// here means that every customer's converted models stop matching.
    #[test]
    fn converted_bytes_never_change() {
        let mut actual = String::new();
        for profile_id in [
            "gte-modernbert-base.owned-cuda",
            "gte-modernbert-base.owned-vulkan",
            "gte-modernbert-base.ane-direct-worker",
            "gte-reranker-modernbert-base.owned-cuda",
            "gte-reranker-modernbert-base.owned-vulkan",
            "gte-reranker-modernbert-base.ane-direct-worker",
            "qwen3-embedding-0.6b.owned-cuda",
            "qwen3-embedding-0.6b.owned-vulkan",
            "qwen3-embedding-0.6b.ane-direct-worker",
            "qwen3-reranker-0.6b.owned-cuda",
            "qwen3-reranker-0.6b.owned-vulkan",
            "qwen3-reranker-0.6b.ane-direct-worker",
            "parakeet-tdt-0.6b-v3.owned-cuda",
            "parakeet-tdt-0.6b-v3.owned-vulkan",
            "parakeet-tdt-0.6b-v3.ane-direct-worker",
        ] {
            let f = fixture(profile_id);
            let q = tiny_rotation();
            let rotated = f.profile.rotation.as_deref() == Some(MODERNBERT_ROTATION);
            for dtype in [StDType::F32, StDType::F16, StDType::Bf16] {
                let package = convert_fixture(
                    &f,
                    &tiny_checkpoint(&f.model, dtype),
                    rotated.then_some(q.as_slice()),
                    Rounding::NearestEven,
                    &FoldFault::None,
                );
                actual.push_str(&format!(
                    "{profile_id} {} {}\n",
                    dtype.as_str(),
                    sha256_hex(&package)
                ));
            }
        }
        // Compared line by line, because a Windows checkout may end lines in CRLF.
        let pinned = include_str!("../tests/fixtures/converted-package-digests.txt");
        assert_eq!(
            actual.lines().collect::<Vec<_>>(),
            pinned.lines().collect::<Vec<_>>()
        );
    }

    #[test]
    fn the_rotation_fixture_is_orthogonal() {
        let q = tiny_rotation();
        let product = matmul(&transpose(&q, 12, 12), 12, 12, &q, 12);
        for i in 0..12 {
            for j in 0..12 {
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!((product[i * 12 + j] - expected).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn packages_are_canonical_and_reproducible() {
        let f = fixture("gte-modernbert-base.owned-cuda");
        let checkpoint = tiny_checkpoint(&f.model, StDType::F32);
        let a = convert_fixture(
            &f,
            &checkpoint,
            None,
            Rounding::NearestEven,
            &FoldFault::None,
        );
        let b = convert_fixture(
            &f,
            &checkpoint,
            None,
            Rounding::NearestEven,
            &FoldFault::None,
        );
        assert_eq!(a, b);
        verify_package_structure(&a, &f.id).unwrap();
        let header = header_of(&a);
        assert_eq!(header.key_order[0], "__metadata__");
        let names: Vec<&String> = header.key_order[1..].iter().collect();
        let mut sorted = names.clone();
        sorted.sort();
        assert_eq!(names, sorted);
        assert!(header.tensors.values().all(|t| t.dtype == StDType::F16));
    }

    #[test]
    fn reordered_tensors_fail() {
        let f = fixture("gte-modernbert-base.owned-cuda");
        let checkpoint = tiny_checkpoint(&f.model, StDType::F32);
        let canonical = convert_fixture(
            &f,
            &checkpoint,
            None,
            Rounding::NearestEven,
            &FoldFault::None,
        );
        let (header, data) = crate::safetensors::split_file(&canonical).unwrap();
        let parsed = crate::safetensors::parse_header_json(header).unwrap();
        let mut tensors: Vec<(String, PackageTensor)> = parsed
            .tensors
            .iter()
            .map(|(name, info)| {
                let bytes = data[info.data_offsets.0..info.data_offsets.1].to_vec();
                (
                    name.clone(),
                    PackageTensor {
                        dtype: info.dtype,
                        shape: info.shape.clone(),
                        bytes,
                    },
                )
            })
            .collect();
        tensors.reverse();
        let reordered = write_package_with(
            &[("conversion_rule", "v1"), ("profile", f.id.as_str())],
            tensors
                .iter()
                .map(|(name, tensor)| (name, tensor))
                .collect(),
        );
        assert_ne!(sha256_hex(&reordered), sha256_hex(&canonical));
        let error = verify_package_structure(&reordered, &f.id).unwrap_err();
        assert!(error.0.contains("lexicographic"), "{error}");
    }

    #[test]
    fn an_extra_metadata_key_fails() {
        let f = fixture("gte-modernbert-base.owned-cuda");
        let checkpoint = tiny_checkpoint(&f.model, StDType::F32);
        let canonical = convert_fixture(
            &f,
            &checkpoint,
            None,
            Rounding::NearestEven,
            &FoldFault::None,
        );
        let (header, data) = crate::safetensors::split_file(&canonical).unwrap();
        let parsed = crate::safetensors::parse_header_json(header).unwrap();
        let tensors: BTreeMap<String, PackageTensor> = parsed
            .tensors
            .iter()
            .map(|(name, info)| {
                let bytes = data[info.data_offsets.0..info.data_offsets.1].to_vec();
                (
                    name.clone(),
                    PackageTensor {
                        dtype: info.dtype,
                        shape: info.shape.clone(),
                        bytes,
                    },
                )
            })
            .collect();
        let extra = write_package_with(
            &[
                ("conversion_rule", "v1"),
                ("format", "pt"),
                ("profile", f.id.as_str()),
            ],
            tensors.iter().collect(),
        );
        assert_ne!(sha256_hex(&extra), sha256_hex(&canonical));
        let error = verify_package_structure(&extra, &f.id).unwrap_err();
        assert!(error.0.contains("__metadata__"), "{error}");
        // The canonical bytes are exactly what write_package produces.
        assert_eq!(write_package(&f.id, &tensors), canonical);
    }

    #[test]
    fn f16_rounding_is_nearest_even_and_toward_zero_changes_the_digest() {
        let f = fixture("gte-modernbert-base.owned-cuda");
        let checkpoint = tiny_checkpoint(&f.model, StDType::F32);
        let nearest = convert_fixture(
            &f,
            &checkpoint,
            None,
            Rounding::NearestEven,
            &FoldFault::None,
        );
        let toward_zero = convert_fixture(
            &f,
            &checkpoint,
            None,
            Rounding::TowardZero,
            &FoldFault::None,
        );
        assert_ne!(sha256_hex(&nearest), sha256_hex(&toward_zero));
        // Both are structurally valid: only the reconverted digest catches a
        // wrong rounding mode.
        verify_package_structure(&toward_zero, &f.id).unwrap();

        let package = Checkpoint::from_bytes(nearest).unwrap();
        let values = package.values_f32("layers.0.attn.Wo.weight").unwrap();
        // Exactly halfway: ties to the even neighbour, 1.0.
        assert_eq!(values[0], 1.0);
        // Above halfway: rounds up to the next f16, 1 + 2^-10.
        assert_eq!(values[1], 1.0 + 2f32.powi(-10));
        let rtz = Checkpoint::from_bytes(toward_zero).unwrap();
        assert_eq!(rtz.values_f32("layers.0.attn.Wo.weight").unwrap()[1], 1.0);
    }

    #[test]
    fn fp32_kept_tensors_are_copied_bit_exactly() {
        let mut f = fixture("gte-modernbert-base.owned-cuda");
        let kept = "layers.1.mlp.Wo.weight".to_string();
        f.profile.fp32_tensors = Fp32Tensors::List(vec![kept.clone()]);
        let checkpoint = tiny_checkpoint(&f.model, StDType::F32);
        let package = Checkpoint::from_bytes(convert_fixture(
            &f,
            &checkpoint,
            None,
            Rounding::NearestEven,
            &FoldFault::None,
        ))
        .unwrap();
        let (info, bytes) = package.raw(&kept).unwrap();
        assert_eq!(info.dtype, StDType::F32);
        assert_eq!(bytes, checkpoint.raw(&kept).unwrap().1);
    }

    #[test]
    fn f16_overflow_is_an_error() {
        let error = encode(
            "t",
            &[70000.0],
            StDType::F16,
            Rounding::NearestEven,
            &mut Vec::new(),
        )
        .unwrap_err();
        assert!(error.0.contains("overflows f16"), "{error}");
    }

    #[test]
    fn rotated_package_drops_folded_norms_and_adds_both_projections() {
        let f = fixture("gte-modernbert-base.ane-direct-worker");
        let checkpoint = tiny_checkpoint(&f.model, StDType::F16);
        let q = tiny_rotation();
        let bytes = convert_fixture(
            &f,
            &checkpoint,
            Some(&q),
            Rounding::NearestEven,
            &FoldFault::None,
        );
        verify_package_structure(&bytes, &f.id).unwrap();
        let header = header_of(&bytes);
        for added in [
            ROTATION_IN_KEY,
            ROTATION_OUT_KEY,
            "embeddings.tok_embeddings.weight",
        ] {
            assert_eq!(header.tensors[added].dtype, StDType::F32, "{added}");
        }
        assert!(header
            .tensors
            .keys()
            .all(|name| !name.ends_with("norm.weight")));
        assert_eq!(
            header.tensors["layers.0.attn.Wqkv.weight"].dtype,
            StDType::F16
        );
    }

    #[test]
    fn each_rotation_mutation_changes_the_package_digest() {
        let f = fixture("gte-modernbert-base.ane-direct-worker");
        let checkpoint = tiny_checkpoint(&f.model, StDType::F16);
        let q = tiny_rotation();
        let digest = |q: &[f64], fault: &FoldFault| {
            sha256_hex(&convert_fixture(
                &f,
                &checkpoint,
                Some(q),
                Rounding::NearestEven,
                fault,
            ))
        };
        let baseline = digest(&q, &FoldFault::None);

        let mut changed = q.clone();
        let bits = changed[5].to_bits() ^ (1 << 40);
        changed[5] = f64::from_bits(bits);
        assert_ne!(digest(&changed, &FoldFault::None), baseline, "matrix byte");

        assert_ne!(
            digest(&q, &FoldFault::SwapSide),
            baseline,
            "multiplication side"
        );

        for skipped in [
            "embeddings.tok_embeddings.weight",
            "layers.0.attn.Wqkv.weight",
            "layers.1.attn.Wo.weight",
            "layers.1.mlp.Wi.weight",
            "layers.0.mlp.Wo.weight",
            "layers.1.attn_norm.weight",
            "final_norm.weight",
        ] {
            assert_ne!(
                digest(&q, &FoldFault::SkipTensor(skipped.to_string())),
                baseline,
                "skipping {skipped}"
            );
        }
        // Skipping one of the two new projections leaves an fp32 tensor the
        // profile requires out of the package, which fails conversion.
        for skipped in [ROTATION_IN_KEY, ROTATION_OUT_KEY] {
            let fault = FoldFault::SkipTensor(skipped.to_string());
            assert!(convert_with(
                &f.model,
                &f.id,
                &f.profile,
                &checkpoint,
                Some(&q),
                Rounding::NearestEven,
                &fault,
                std::io::sink(),
            )
            .is_err());
        }
    }

    #[test]
    fn qwen3_and_unrotated_profiles_refuse_a_matrix() {
        let f = fixture("gte-modernbert-base.owned-cuda");
        let checkpoint = tiny_checkpoint(&f.model, StDType::F16);
        let q = tiny_rotation();
        assert!(convert_with(
            &f.model,
            &f.id,
            &f.profile,
            &checkpoint,
            Some(&q),
            Rounding::NearestEven,
            &FoldFault::None,
            std::io::sink(),
        )
        .is_err());
    }
}
