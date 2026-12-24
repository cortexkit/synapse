//! Weights read out of read-only mappings of their safetensors files.
//!
//! Reading a file into a buffer and converting every tensor before the first
//! one is used puts a model into memory several times over, which a computer
//! with 8 GB does not have. A mapping costs no memory of its own: its pages
//! belong to the file, so the system drops them when it needs the space and
//! reads them again on the next access. A [`Checkpoint`] therefore only knows
//! where each tensor lies, and each tensor is converted when it is needed.

use std::collections::HashMap;
use std::fs::File;
use std::ops::{Deref, Range};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use safetensors::tensor::{Dtype, SafeTensors};

/// One weight file, mapped read-only for as long as this value lives.
#[derive(Debug)]
pub(crate) struct MappedFile(memmap2::Mmap);

impl MappedFile {
    pub(crate) fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
        // SAFETY: the bytes must not change, and the file must not get shorter,
        // while it is mapped; a loaded model keeps its token table mapped until
        // it is unloaded. The model cache guarantees both. It only ever creates
        // a weight file under another name and renames it into place, and
        // `models.remove` unloads a model before it deletes the files. A rename
        // or a deletion leaves a mapped file intact: its contents live on until
        // the last mapping is gone. Only a file outside the cache, which a
        // `preload` entry names by path, is in its owner's hands: replacing it
        // by a rename is safe, writing into it while it is loaded is not.
        let map = unsafe { memmap2::Mmap::map(&file) }
            .with_context(|| format!("map {}", path.display()))?;
        Ok(Self(map))
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.0
    }
}

/// The float formats that a weight can be stored in.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Stored {
    F32,
    F16,
    Bf16,
}

impl Stored {
    pub(crate) fn from_dtype(dtype: Dtype) -> Option<Self> {
        match dtype {
            Dtype::F32 => Some(Self::F32),
            Dtype::F16 => Some(Self::F16),
            Dtype::BF16 => Some(Self::Bf16),
            _ => None,
        }
    }

    fn size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
        }
    }

    /// Widen the stored elements to f32, which is exact for all three formats.
    pub(crate) fn widen(self, bytes: &[u8], values: &mut [f32]) {
        assert_eq!(bytes.len(), values.len() * self.size());
        match self {
            Self::F32 => {
                for (value, bytes) in values.iter_mut().zip(bytes.as_chunks().0) {
                    *value = f32::from_le_bytes(*bytes);
                }
            }
            Self::F16 => {
                for (value, bytes) in values.iter_mut().zip(bytes.as_chunks().0) {
                    *value = half::f16::from_bits(u16::from_le_bytes(*bytes)).to_f32();
                }
            }
            Self::Bf16 => {
                for (value, bytes) in values.iter_mut().zip(bytes.as_chunks().0) {
                    *value = half::bf16::from_bits(u16::from_le_bytes(*bytes)).to_f32();
                }
            }
        }
    }

    /// The f16 bits that the GPU gets. Stored f16 elements are passed on
    /// unchanged; the others are widened to f32 and rounded.
    fn f16_bits(self, bytes: &[u8]) -> Vec<u16> {
        let round = |value| half::f16::from_f32(value).to_bits();
        match self {
            Self::F32 => bytes
                .as_chunks()
                .0
                .iter()
                .map(|bytes| round(f32::from_le_bytes(*bytes)))
                .collect(),
            Self::F16 => bytes
                .as_chunks()
                .0
                .iter()
                .map(|bytes| u16::from_le_bytes(*bytes))
                .collect(),
            Self::Bf16 => bytes
                .as_chunks()
                .0
                .iter()
                .map(|bytes| round(half::bf16::from_bits(u16::from_le_bytes(*bytes)).to_f32()))
                .collect(),
        }
    }
}

/// Where one tensor lies in a mapped file. Holding one costs no weight memory.
#[derive(Clone, Debug)]
pub(crate) struct MappedTensor {
    file: Arc<MappedFile>,
    range: Range<usize>,
    stored: Stored,
    shape: Vec<usize>,
}

impl MappedTensor {
    pub(crate) fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn bytes(&self) -> &[u8] {
        &self.file.bytes()[self.range.clone()]
    }

    /// Every element, widened to f32.
    pub(crate) fn values(&self) -> Converted<f32> {
        let bytes = self.bytes();
        let mut values = vec![0.0; bytes.len() / self.stored.size()];
        self.stored.widen(bytes, &mut values);
        Converted::new(values)
    }

    /// Every element as f16 bits.
    pub(crate) fn f16_bits(&self) -> Converted<u16> {
        Converted::new(self.stored.f16_bits(self.bytes()))
    }

    /// Widen one row into `row`, whose length is the tensor's row width. The
    /// caller has checked that `index` is inside the table.
    pub(crate) fn row(&self, index: usize, row: &mut [f32]) {
        let width = row.len() * self.stored.size();
        self.stored
            .widen(&self.bytes()[index * width..(index + 1) * width], row);
    }
}

/// A converted copy of one tensor on the heap. A loader drops it as soon as the
/// GPU has its own copy, so that only one or two of them exist at a time.
#[derive(Debug)]
pub(crate) struct Converted<T>(Vec<T>);

impl<T> Converted<T> {
    fn new(values: Vec<T>) -> Self {
        #[cfg(test)]
        held::add(std::mem::size_of_val(values.as_slice()));
        Self(values)
    }

    /// Keep the copy, for a weight that is served from host memory.
    pub(crate) fn into_vec(mut self) -> Vec<T> {
        std::mem::take(&mut self.0)
    }
}

impl<T> Deref for Converted<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.0
    }
}

#[cfg(test)]
impl<T> Drop for Converted<T> {
    fn drop(&mut self) {
        // `into_vec` leaves nothing behind, so a copy that is kept stays counted.
        held::remove(std::mem::size_of_val(self.0.as_slice()));
    }
}

/// One converted weight on its way to the GPU.
pub(crate) enum Upload<'a> {
    F32(&'a [f32]),
    F16(&'a [u16]),
}

/// The tensors of a model, by name.
pub(crate) struct Checkpoint {
    tensors: HashMap<String, MappedTensor>,
}

impl Checkpoint {
    /// Map every file and record its f32, f16 and bf16 tensors. Tensors of
    /// other types are no weights and are skipped.
    pub(crate) fn open(files: &[PathBuf]) -> Result<Self> {
        let mut tensors = HashMap::new();
        for path in files {
            let file = MappedFile::open(path)
                .with_context(|| format!("read safetensors {}", path.display()))?;
            let file = Arc::new(file);
            let bytes = file.bytes();
            let header = SafeTensors::deserialize(bytes)
                .map_err(|error| anyhow::anyhow!("load safetensors {}: {error}", path.display()))?;
            for (name, view) in header.iter() {
                let Some(stored) = Stored::from_dtype(view.dtype()) else {
                    continue;
                };
                let start = view.data().as_ptr().addr() - bytes.as_ptr().addr();
                let tensor = MappedTensor {
                    file: Arc::clone(&file),
                    range: start..start + view.data().len(),
                    stored,
                    shape: view.shape().to_vec(),
                };
                tensors.insert(name.to_owned(), tensor);
            }
        }
        Ok(Self { tensors })
    }

    /// The tensor with exactly this name.
    pub(crate) fn exact(&self, name: &str) -> Option<&MappedTensor> {
        self.tensors.get(name)
    }

    /// The tensor with this name behind any of the prefixes that checkpoints
    /// of the supported families use.
    pub(crate) fn get(&self, base_name: &str) -> Result<&MappedTensor> {
        let candidates = candidates(base_name);
        for candidate in &candidates {
            if let Some(tensor) = self.exact(candidate) {
                return Ok(tensor);
            }
        }
        bail!("missing tensor; tried {}", candidates.join(", "))
    }

    pub(crate) fn contains(&self, base_name: &str) -> bool {
        candidates(base_name)
            .iter()
            .any(|candidate| self.tensors.contains_key(candidate))
    }
}

fn candidates(base_name: &str) -> [String; 4] {
    [
        base_name.to_string(),
        format!("bert.{base_name}"),
        format!("model.{base_name}"),
        format!("model.bert.{base_name}"),
    ]
}

/// Counts the bytes of all converted copies that this thread holds, so that a
/// test can tell a loader that converts one tensor at a time from one that
/// converts them all first.
#[cfg(test)]
pub(crate) mod held {
    use std::cell::Cell;

    thread_local! {
        static NOW: Cell<usize> = const { Cell::new(0) };
        static PEAK: Cell<usize> = const { Cell::new(0) };
    }

    pub(super) fn add(bytes: usize) {
        NOW.set(NOW.get() + bytes);
        PEAK.set(PEAK.get().max(NOW.get()));
    }

    pub(super) fn remove(bytes: usize) {
        NOW.set(NOW.get() - bytes);
    }

    /// Run `work` and return the most bytes it held at once.
    pub(crate) fn peak<T>(work: impl FnOnce() -> T) -> (T, usize) {
        let before = NOW.get();
        PEAK.set(before);
        let result = work();
        (result, PEAK.get() - before)
    }
}

#[cfg(test)]
#[path = "mapped_weights_tests.rs"]
pub(crate) mod tests;
