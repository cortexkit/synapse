use half::f16;

use super::{
    compute::Params,
    decoder::{candidates_bytes, partials_bytes, position, HEAD, HEADS, KV_HEADS, KV_WIDTH, WIDTH},
    encoder::shape,
    memory::{buffer, f32_buffer, half_buffer, split_blocks},
    *,
};

/// Values in -scale..scale without a pattern that could hide a wrong index.
fn noise(seed: u32, count: u32, scale: f32) -> Vec<f32> {
    (0..count)
        .map(|i| {
            let mixed = (i ^ seed.wrapping_mul(0x9e37_79b9)).wrapping_mul(0x85eb_ca6b);
            let mixed = (mixed ^ (mixed >> 13)).wrapping_mul(0xc2b2_ae35);
            f16::from_f32(((mixed >> 16) as f32 / 32768.0 - 1.0) * scale).to_f32()
        })
        .collect()
}

fn write_half(mem: &Memory, name: &str, values: &[f32]) {
    let mut bytes: Vec<_> = values
        .iter()
        .flat_map(|&x| f16::from_f32(x).to_bits().to_le_bytes())
        .collect();
    mem.write(name, 0, &mut bytes).unwrap();
}

fn write_f32(mem: &Memory, name: &str, values: &[f32]) {
    mem.write(name, 0, &mut synapse_core::encode_f32_frame(values))
        .unwrap();
}

fn read_f32(mem: &Memory, name: &str, count: u32) -> Vec<f32> {
    let mut bytes = vec![0; count as usize * 4];
    mem.read(name, &mut bytes).unwrap();
    synapse_core::decode_f32_frame(&bytes).unwrap()
}

#[test]
#[ignore = "requires a Vulkan software adapter (e.g. lavapipe)"]
fn asr_q8_projections_match_signed_blocks_across_tile_edges() {
    // One row and three columns more than a 32 by 32 tile.
    let (rows, cols, inner) = (33, 35, 96);
    let device = Device::software_for_tests().unwrap();
    let mut gpu = Compute::new(device.clone()).unwrap();
    let mem = Memory::new(
        &device,
        vec![
            half_buffer("x", rows * inner),
            f32_buffer("wide", rows * inner),
            buffer("w", u64::from(cols * inner / 32 * 34)),
            half_buffer("y", 64 + rows * cols),
            half_buffer("y_wide", 64 + rows * cols),
            half_buffer("y_row", cols),
            f32_buffer("logits", 7 + cols),
        ],
    )
    .unwrap();
    let x = noise(1, rows * inner, 2.0);
    // These differ from every f16 value, so rounding them would show.
    let wide: Vec<_> = x.iter().map(|x| x * 1.0003).collect();
    write_half(&mem, "x", &x);
    write_f32(&mem, "wide", &wide);
    let scales = noise(2, cols * inner / 32, 0.02);
    let quants: Vec<_> = noise(3, cols * inner, 127.0)
        .into_iter()
        .map(|q| q as i8)
        .collect();
    let mut blocks = Vec::new();
    for (scale, block) in scales.iter().zip(quants.chunks(32)) {
        blocks.extend(f16::from_f32(*scale).to_bits().to_le_bytes());
        blocks.extend(block.iter().map(|&q| q as u8));
    }
    let mut weights = vec![0; blocks.len()];
    let (values, separate_scales) = weights.split_at_mut(quants.len());
    split_blocks(&blocks, values, separate_scales);
    mem.write("w", 0, &mut weights).unwrap();
    let expected = |x: &[f32], row: u32, col: u32| -> f64 {
        (0..inner)
            .map(|k| {
                let weight = (col * inner + k) as usize;
                f64::from(x[(row * inner + k) as usize])
                    * f64::from(quants[weight])
                    * f64::from(scales[weight / 32])
            })
            .sum()
    };

    let offset = |p: Params| Params { dst: 64, ..p };
    let whole = shape(rows, cols, inner);
    let last_row = Params {
        src: (rows - 1) * inner,
        ..shape(1, cols, inner)
    };
    let logits = Params { dst: 7, ..last_row };
    for (p, input, output, is_logits) in [
        (offset(whole), "x", "y", false),
        (offset(whole).f32_input(), "wide", "y_wide", false),
        (last_row, "x", "y_row", false),
        (logits.f32_input(), "wide", "logits", true),
    ] {
        gpu.q8_linear(p, (&mem, input), (&mem, "w"), (&mem, output), is_logits)
            .unwrap();
    }
    gpu.flush().unwrap();

    for (output, x, first_row, rows, skip) in [
        ("y", &x, 0, rows, 64),
        ("y_wide", &wide, 0, rows, 64),
        ("y_row", &x, rows - 1, 1, 0),
    ] {
        let mut bytes = vec![0; ((skip + rows * cols) * 2) as usize];
        mem.read(output, &mut bytes).unwrap();
        for i in 0..rows * cols {
            let at = ((skip + i) * 2) as usize;
            let actual = f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f64();
            let expected = expected(x, first_row + i / cols, i % cols);
            assert!(
                (actual - expected).abs() < 0.001 * expected.abs().max(1.0),
                "{output} {i}: {actual}, expected {expected}"
            );
        }
    }
    let logits = read_f32(&mem, "logits", 7 + cols);
    for col in 0..cols {
        let (actual, expected) = (
            f64::from(logits[(7 + col) as usize]),
            expected(&wide, rows - 1, col),
        );
        assert!(
            (actual - expected).abs() < 2e-5,
            "logit {col}: {actual}, expected {expected}"
        );
    }
}

#[test]
fn asr_resident_and_peak_storage_use_separate_allocations() {
    let floor = requirements(600_000);
    assert!(floor.min_storage_buffer_range < 128 * 1024 * 1024);
    assert!(floor.min_device_local_bytes > WEIGHT_BYTES + 2_500_000_000);
    assert!(requirements(1000).min_device_local_bytes < floor.min_device_local_bytes);
}

/// Softmax attention of one query head over the keys up to `last`, in f64.
fn direct_attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    kv_head: u32,
    last: u32,
) -> Vec<f64> {
    let row = |cache: &[f32], key: u32| -> Vec<f64> {
        let at = ((key * KV_HEADS + kv_head) * HEAD) as usize;
        cache[at..at + HEAD as usize]
            .iter()
            .map(|&x| x.into())
            .collect()
    };
    let scores: Vec<f64> = (0..=last)
        .map(|key| {
            let dot: f64 = query
                .iter()
                .zip(row(keys, key))
                .map(|(&q, k)| f64::from(q) * k)
                .sum();
            dot / f64::from(HEAD).sqrt()
        })
        .collect();
    let top = scores.iter().copied().fold(f64::MIN, f64::max);
    let mass: f64 = scores.iter().map(|s| (s - top).exp()).sum();
    let mut mixed = vec![0.0; HEAD as usize];
    for (key, score) in scores.iter().enumerate() {
        for (sum, v) in mixed.iter_mut().zip(row(values, key as u32)) {
            *sum += (score - top).exp() / mass * v;
        }
    }
    mixed
}

#[test]
#[ignore = "requires a Vulkan software adapter (e.g. lavapipe)"]
fn asr_split_attention_matches_direct_softmax_over_past_keys() {
    const CAPACITY: u32 = 1024;
    let device = Device::software_for_tests().unwrap();
    let mut gpu = Compute::new(device.clone()).unwrap();
    let rows = 6;
    let mem = Memory::new(
        &device,
        vec![
            f32_buffer("q", rows * WIDTH),
            half_buffer("k", CAPACITY * KV_WIDTH),
            half_buffer("v", CAPACITY * KV_WIDTH),
            buffer("partials", partials_bytes(rows, CAPACITY)),
            f32_buffer("mix", rows * WIDTH),
        ],
    )
    .unwrap();
    let q = noise(4, rows * WIDTH, 3.0);
    write_f32(&mem, "q", &q);
    let mut k = noise(5, CAPACITY * KV_WIDTH, 1.5);
    let v = noise(6, CAPACITY * KV_WIDTH, 4.0);
    // The largest score of one head is in the first split and dominates, so the
    // splits must be combined relative to the same maximum.
    k[..HEAD as usize].copy_from_slice(&q[..HEAD as usize]);
    // One row, as in decoding, and then a chunk of several rows that starts
    // partway into the query buffer.
    let single = [1, 127, 128, 129, 1000].map(|keys| (0, 1, keys));
    let chunks = [(1, 5, 125), (0, 3, 1), (2, 2, 257)];
    for (first_row, rows, keys) in single.into_iter().chain(chunks) {
        let seen = ((keys + rows - 1) * KV_WIDTH) as usize;
        // Positions after the last query hold data of an earlier test case or
        // nothing at all in production. Reading them would be obvious here.
        let hide = |cache: &[f32]| {
            let mut hidden = cache.to_vec();
            hidden[seen..].fill(1000.0);
            hidden
        };
        write_half(&mem, "k", &hide(&k));
        write_half(&mem, "v", &hide(&v));
        gpu.decoder_attention(
            [first_row, rows, keys - 1],
            (&mem, "q"),
            [(&mem, "k"), (&mem, "v")],
            (&mem, "partials"),
            (&mem, "mix"),
        )
        .unwrap();
        gpu.flush().unwrap();
        let mixed = read_f32(&mem, "mix", (first_row + rows) * WIDTH);
        for row in 0..rows {
            for head in 0..HEADS {
                let at = (((first_row + row) * HEADS + head) * HEAD) as usize;
                let range = at..at + HEAD as usize;
                let expected =
                    direct_attention(&q[range.clone()], &k, &v, head / 2, keys - 1 + row);
                for (dim, (actual, expected)) in mixed[range].iter().zip(expected).enumerate() {
                    assert!(
                        (f64::from(*actual) - expected).abs() < 2e-5,
                        "{keys} keys, row {row}, head {head}, {dim}: {actual}, expected {expected}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan software adapter (e.g. lavapipe)"]
fn asr_top_two_keeps_the_lowest_tied_token_and_refuses_non_finite_logits() {
    // Three groups, the last one partly filled.
    let vocab = 2 * compute::TOP_TWO_GROUP + 100;
    let device = Device::software_for_tests().unwrap();
    let mut gpu = Compute::new(device.clone()).unwrap();
    let mem = Memory::new(
        &device,
        vec![
            f32_buffer("logits", vocab),
            buffer("candidates", candidates_bytes(vocab)),
            buffer("top", 16),
        ],
    )
    .unwrap();
    let mut predict = |peaks: &[(usize, f32)]| {
        let mut logits: Vec<_> = noise(7, vocab, 5.0).iter().map(|x| x - 20.0).collect();
        for &(id, value) in peaks {
            logits[id] = value;
        }
        write_f32(&mem, "logits", &logits);
        gpu.top_two(vocab, (&mem, "logits"), (&mem, "candidates"), (&mem, "top"))
            .unwrap();
        gpu.flush().unwrap();
        let mut top = [0; 16];
        mem.read("top", &mut top).unwrap();
        position(top)
    };
    for (peaks, id, margin) in [
        (vec![(3, -1.0), (2050, -3.5)], 3, 2.5),
        (vec![(2050, 2.0), (2100, 1.75)], 2050, 0.25),
        (vec![(5, 4.0), (133, 4.0), (1500, 4.0)], 5, 0.0),
        (vec![(2147, 9.0), (0, 8.5), (1, 8.0)], 2147, 0.5),
    ] {
        assert_eq!(predict(&peaks).unwrap(), Position { id, margin });
    }
    for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let error = predict(&[(2147, value)]).unwrap_err().to_string();
        assert_eq!(error, "non-finite ASR decoder logit");
    }
}

#[test]
fn weights_on_a_gpu_without_its_own_memory_are_not_counted_as_host_memory() {
    // Measured on a Ryzen Z1 Extreme after loading the weights.
    let (rss, device) = (3_010_330_624, 3_085_512_192);
    assert_eq!(host_bytes(rss, device, true), 1);
    let with_host_copy = rss + device;
    assert!(host_bytes(with_host_copy, device, true) > 2_900_000_000);
    assert_eq!(host_bytes(88_158_208, device, false), 88_158_208);
}
