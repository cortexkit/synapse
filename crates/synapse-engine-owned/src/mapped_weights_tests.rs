use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use safetensors::tensor::{serialize_to_file, TensorView};

use super::*;

/// A folder with a synthetic `model.safetensors`.
pub(crate) struct Fixture {
    folder: PathBuf,
    /// Name, dtype, shape and stored bytes of every tensor.
    tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
}

impl Fixture {
    pub(crate) fn new(tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>) -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let folder = std::env::temp_dir().join(format!(
            "synapse-mapped-weights-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&folder).unwrap();
        let views = tensors.iter().map(|(name, dtype, shape, bytes)| {
            let view = TensorView::new(*dtype, shape.clone(), bytes).unwrap();
            (name.as_str(), view)
        });
        serialize_to_file(views, None, &folder.join("model.safetensors")).unwrap();
        Self { folder, tensors }
    }

    /// Tensors of these shapes, all of one dtype, filled with varied values.
    pub(crate) fn filled(dtype: Dtype, shapes: &[(&str, &[usize])]) -> Self {
        let mut state = 1_u32;
        let mut next = || {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (state >> 8) as f32 / (1 << 23) as f32 - 1.0
        };
        let tensors = shapes.iter().map(|(name, shape)| {
            let bytes = (0..shape.iter().product::<usize>())
                .flat_map(|_| match dtype {
                    Dtype::F32 => next().to_le_bytes().to_vec(),
                    Dtype::F16 => half::f16::from_f32(next()).to_le_bytes().to_vec(),
                    Dtype::BF16 => half::bf16::from_f32(next()).to_le_bytes().to_vec(),
                    other => panic!("no float dtype: {other:?}"),
                })
                .collect();
            ((*name).to_owned(), dtype, shape.to_vec(), bytes)
        });
        Self::new(tensors.collect())
    }

    pub(crate) fn path(&self) -> &Path {
        &self.folder
    }

    pub(crate) fn open(&self) -> Result<Checkpoint> {
        Checkpoint::open(&[self.folder.join("model.safetensors")])
    }

    pub(crate) fn expected_values(&self, name: &str) -> Vec<f32> {
        let (_, dtype, _, bytes) = self.tensors.iter().find(|t| t.0 == name).unwrap();
        buffered_values(*dtype, bytes)
    }

    pub(crate) fn expected_f16_bits(&self, name: &str) -> Vec<u16> {
        let (_, dtype, _, bytes) = self.tensors.iter().find(|t| t.0 == name).unwrap();
        buffered_f16_bits(*dtype, bytes)
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.folder);
    }
}

/// The conversion of the loader that read the whole file into a buffer, kept
/// here so that the values can never drift from what models were certified with.
fn buffered_values(dtype: Dtype, bytes: &[u8]) -> Vec<f32> {
    match dtype {
        Dtype::F32 => bytes
            .as_chunks()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
        Dtype::F16 => bytes
            .as_chunks()
            .0
            .iter()
            .map(|chunk| half::f16::from_bits(u16::from_le_bytes(*chunk)))
            .map(half::f16::to_f32)
            .collect(),
        Dtype::BF16 => bytes
            .as_chunks()
            .0
            .iter()
            .map(|chunk| half::bf16::from_bits(u16::from_le_bytes(*chunk)))
            .map(half::bf16::to_f32)
            .collect(),
        other => panic!("no float dtype: {other:?}"),
    }
}

/// The f16 copy that the same loader made for the GPU: stored f16 bits as they
/// are, everything else rounded from its f32 value.
fn buffered_f16_bits(dtype: Dtype, bytes: &[u8]) -> Vec<u16> {
    if dtype == Dtype::F16 {
        return bytes
            .as_chunks()
            .0
            .iter()
            .map(|chunk| u16::from_le_bytes(*chunk))
            .collect();
    }
    buffered_values(dtype, bytes)
        .into_iter()
        .map(|value| half::f16::from_f32(value).to_bits())
        .collect()
}

fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|value| value.to_bits()).collect()
}

/// One table per dtype with 16 columns. The two short formats contain every bit
/// pattern there is; f32 gets a spread over its whole range.
fn all_patterns() -> Fixture {
    let half: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
    let single: Vec<u8> = (0..1_u32 << 16)
        .flat_map(|index| index.wrapping_mul(0x9e37_79b1).to_le_bytes())
        .collect();
    Fixture::new(vec![
        ("f32".into(), Dtype::F32, vec![4096, 16], single),
        ("f16".into(), Dtype::F16, vec![4096, 16], half.clone()),
        ("bf16".into(), Dtype::BF16, vec![4096, 16], half),
    ])
}

#[test]
fn mapped_values_equal_the_buffered_loader_for_every_dtype() {
    let fixture = all_patterns();
    let checkpoint = fixture.open().unwrap();
    for name in ["f32", "f16", "bf16"] {
        let tensor = checkpoint.get(name).unwrap();
        assert_eq!(tensor.shape(), [4096, 16]);
        assert_eq!(
            bits(&tensor.values()),
            bits(&fixture.expected_values(name)),
            "{name} as f32"
        );
        assert_eq!(
            *tensor.f16_bits(),
            *fixture.expected_f16_bits(name),
            "{name} as f16"
        );
    }
}

#[test]
fn a_looked_up_row_equals_the_row_of_the_widened_table() {
    let fixture = all_patterns();
    let checkpoint = fixture.open().unwrap();
    for name in ["f32", "f16", "bf16"] {
        let table = fixture.expected_values(name);
        let mut row = [0.0; 16];
        for index in [0, 1, 2047, 4095] {
            checkpoint.get(name).unwrap().row(index, &mut row);
            assert_eq!(
                bits(&row),
                bits(&table[index * 16..(index + 1) * 16]),
                "{name} row {index}"
            );
        }
    }
}

#[test]
fn a_mapping_survives_the_replacement_and_the_deletion_of_its_file() {
    let fixture = Fixture::filled(Dtype::F16, &[("weight", &[8, 8])]);
    let tensor = fixture.open().unwrap().get("weight").unwrap().clone();
    let path = fixture.path().join("model.safetensors");
    let other = fixture.path().join("other");
    std::fs::write(&other, b"another model").unwrap();
    // Windows refuses both while the file is mapped, and no Metal engine runs there.
    if cfg!(unix) {
        std::fs::rename(&other, &path).unwrap();
        std::fs::remove_file(&path).unwrap();
    }
    assert_eq!(
        bits(&tensor.values()),
        bits(&fixture.expected_values("weight"))
    );
}

#[test]
fn names_are_found_behind_their_prefixes_and_other_types_are_skipped() {
    let one = 1.0_f32.to_le_bytes().to_vec();
    let fixture = Fixture::new(vec![
        ("model.norm.weight".into(), Dtype::F32, vec![1], one),
        ("position_ids".into(), Dtype::I64, vec![1], vec![0; 8]),
    ]);
    let checkpoint = fixture.open().unwrap();
    assert!(checkpoint.contains("norm.weight"));
    assert!(checkpoint.exact("norm.weight").is_none());
    assert_eq!(*checkpoint.get("norm.weight").unwrap().values(), [1.0]);
    assert_eq!(
        checkpoint.get("position_ids").unwrap_err().to_string(),
        "missing tensor; tried position_ids, bert.position_ids, model.position_ids, model.bert.position_ids"
    );
}

#[test]
fn unreadable_files_are_named() {
    let fixture = Fixture::filled(Dtype::F32, &[("weight", &[1])]);
    let missing = fixture.path().join("missing.safetensors");
    let error = Checkpoint::open(std::slice::from_ref(&missing))
        .err()
        .unwrap();
    assert_eq!(
        error.to_string(),
        format!("read safetensors {}", missing.display())
    );
    let empty = fixture.path().join("empty.safetensors");
    std::fs::write(&empty, b"").unwrap();
    let error = Checkpoint::open(std::slice::from_ref(&empty))
        .err()
        .unwrap();
    assert!(error
        .to_string()
        .starts_with(&format!("load safetensors {}: ", empty.display())));
}
