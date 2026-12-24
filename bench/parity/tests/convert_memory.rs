//! Converting a checkpoint must not hold the checkpoint or the package in
//! memory: a customer's first use of a 2.5 GB speech model would otherwise
//! need several times that much and make a computer with 8 GB swap.

use std::alloc::{GlobalAlloc, Layout, System};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use synapse_parity::arch::expected_tensors;
use synapse_parity::canonical::sha256_file;
use synapse_parity::convert::convert_profile_file;
use synapse_parity::manifest::{Manifest, MANIFEST_FILE};
use synapse_parity::parity_dir;
use synapse_parity::safetensors::{write_package, PackageTensor, StDType};

/// Counts the live heap bytes of this test binary and their peak.
struct Counting;

static LIVE: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

// SAFETY: every call goes unchanged to the system allocator; only counters are
// added. `realloc` keeps its default, which calls the two methods below.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let live = LIVE.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(live, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        LIVE.fetch_sub(layout.size(), Ordering::Relaxed);
        System.dealloc(pointer, layout)
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

// The only test in this file, because a test running beside it would add its
// own allocations to the counters.
#[test]
fn conversion_memory_does_not_grow_with_the_checkpoint() {
    let mut manifest = Manifest::load(&parity_dir().join(MANIFEST_FILE)).unwrap();
    let directory = std::env::temp_dir().join(format!("parity-convert-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let source = directory.join("model.safetensors");
    let output = directory.join("package.safetensors");

    // One layer at the real width: a 32 MB checkpoint of f32 weights.
    let model = manifest.models.get_mut("gte-modernbert-base").unwrap();
    model
        .architecture
        .params
        .insert("num_hidden_layers".into(), json!(1));
    model
        .architecture
        .params
        .insert("vocab_size".into(), json!(4096));
    {
        let mut seed = 0_u32;
        let tensors: BTreeMap<String, PackageTensor> = expected_tensors(model)
            .unwrap()
            .into_iter()
            .map(|(name, shape)| {
                let bytes = (0..shape.iter().product::<u64>())
                    .flat_map(|_| {
                        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                        (seed as f32 / u32::MAX as f32 - 0.5).to_le_bytes()
                    })
                    .collect();
                let dtype = StDType::F32;
                (
                    name,
                    PackageTensor {
                        dtype,
                        shape,
                        bytes,
                    },
                )
            })
            .collect();
        std::fs::write(&source, write_package("source", &tensors)).unwrap();
    }
    model
        .files
        .insert("model.safetensors".into(), sha256_file(&source).unwrap());

    let before = LIVE.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let converted = convert_profile_file(
        &manifest,
        "gte-modernbert-base.owned-cuda",
        &source,
        &output,
    );
    let peak = PEAK.load(Ordering::Relaxed) - before;
    let written = sha256_file(&output);
    std::fs::remove_dir_all(&directory).unwrap();

    // Large tensors are written in pieces, so this also pins the bytes of a
    // tensor that spans several of them.
    let digest = converted.unwrap().sha256;
    assert_eq!(
        digest,
        "2f1b1f22dee1b514575ec6f5ebc804d59841eb75da1475decabd3dfbf5cb81f4"
    );
    assert_eq!(written.unwrap(), digest);
    assert!(
        peak < 4 << 20,
        "converting a 32 MB checkpoint took {peak} bytes"
    );
}
