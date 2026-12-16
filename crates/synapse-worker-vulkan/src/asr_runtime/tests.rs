use half::f16;

use super::{
    compute::Params,
    encoder::shape,
    memory::{buffer, half_buffer},
    *,
};

#[test]
#[ignore = "requires a Vulkan software adapter (e.g. lavapipe)"]
fn asr_q8_prefill_and_gemv_match_signed_blocks() {
    let device = Device::software_for_tests().unwrap();
    let mut gpu = Compute::new(device.clone()).unwrap();
    let mem = Memory::new(
        &device,
        vec![
            half_buffer("x", 64),
            buffer("w", 68),
            half_buffer("y", 4),
            buffer("logits", 8),
            buffer("wide", 128),
            buffer("wide_logits", 8),
        ],
    )
    .unwrap();
    let mut x: Vec<_> = (0..64)
        .flat_map(|i| {
            f16::from_f32(if i < 32 { 1.0 } else { -2.0 })
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    mem.write("x", 0, &mut x).unwrap();
    let mut wide = 1.0001f32.to_le_bytes().repeat(32);
    mem.write("wide", 0, &mut wide).unwrap();
    let mut weight = Vec::new();
    weight.extend(f16::from_f32(0.5).to_bits().to_le_bytes());
    weight.extend((0..32).map(|i| i8::try_from(i - 18).unwrap() as u8));
    weight.extend(f16::from_f32(2.0).to_bits().to_le_bytes());
    weight.extend((0..32).map(|i| i8::try_from(17 - i).unwrap() as u8));
    mem.write("w", 0, &mut weight).unwrap();
    gpu.q8_linear(
        shape(2, 2, 32),
        (&mem, "x"),
        (&mem, "w"),
        (&mem, "y"),
        false,
    )
    .unwrap();
    gpu.q8_linear(
        shape(1, 2, 32).f32_input(),
        (&mem, "wide"),
        (&mem, "w"),
        (&mem, "wide_logits"),
        true,
    )
    .unwrap();
    gpu.q8_linear(
        Params {
            src: 32,
            ..shape(1, 2, 32)
        },
        (&mem, "x"),
        (&mem, "w"),
        (&mem, "logits"),
        true,
    )
    .unwrap();
    gpu.flush().unwrap();
    let mut result = [0; 8];
    mem.read("y", &mut result).unwrap();
    let values: Vec<_> = result
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&v| f16::from_bits(u16::from_le_bytes(v)).to_f32())
        .collect();
    assert_eq!(values, [-40.0, 96.0, 80.0, -192.0]);
    mem.read("logits", &mut result).unwrap();
    assert_eq!(
        result
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect::<Vec<_>>(),
        [80.0, -192.0]
    );
    mem.read("wide_logits", &mut result).unwrap();
    for (bytes, expected) in result.as_chunks::<4>().0.iter().zip([-40.004, 96.0096]) {
        assert!((f32::from_le_bytes(*bytes) - expected).abs() < 0.00005);
    }
}

#[test]
fn asr_resident_and_peak_storage_use_separate_allocations() {
    let floor = requirements(600_000);
    assert!(floor.min_storage_buffer_range < 128 * 1024 * 1024);
    assert!(floor.min_device_local_bytes > WEIGHT_BYTES + 2_500_000_000);
    assert!(requirements(1000).min_device_local_bytes < floor.min_device_local_bytes);
}

#[test]
#[ignore = "requires a Vulkan software adapter (e.g. lavapipe)"]
fn asr_attention_uses_all_encoder_keys_and_only_past_decoder_keys() {
    let device = Device::software_for_tests().unwrap();
    let mut gpu = Compute::new(device.clone()).unwrap();
    let plan = [
        half_buffer("q", 2 * 2 * 16),
        half_buffer("k", 3 * 16),
        half_buffer("v", 3 * 16),
        buffer("score", 2 * 2 * 3 * 4),
        half_buffer("out", 2 * 2 * 16),
        buffer("wide_q", 2 * 2 * 16 * 4),
        buffer("wide_out", 2 * 2 * 16 * 4),
    ];
    let mem = Memory::new(&device, plan.into()).unwrap();
    mem.write("q", 0, &mut [0; 128]).unwrap();
    mem.write("wide_q", 0, &mut [0; 256]).unwrap();
    mem.write("k", 0, &mut [0; 96]).unwrap();
    let mut v: Vec<_> = (0..48)
        .flat_map(|i| {
            f16::from_f32([2.0, 4.0, 8.0][i / 16])
                .to_bits()
                .to_le_bytes()
        })
        .collect();
    mem.write("v", 0, &mut v).unwrap();
    for (mode, first, q, out) in [
        (0, 14.0 / 3.0, "q", "out"),
        (1, 3.0, "q", "out"),
        (3, 3.0, "wide_q", "wide_out"),
    ] {
        gpu.attention(
            Params {
                op: mode,
                a: 2,
                b: 1,
                c: 1,
                ..shape(2, 3, 16)
            },
            (&mem, q),
            (&mem, "k"),
            (&mem, "v"),
            (&mem, "score"),
            (&mem, out),
        )
        .unwrap();
        gpu.flush().unwrap();
        let wide = mode == 3;
        let mut bytes = vec![0; if wide { 256 } else { 128 }];
        mem.read(out, &mut bytes).unwrap();
        let values: Vec<_> = if wide {
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect()
        } else {
            bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&word| f16::from_bits(u16::from_le_bytes(word)).to_f32())
                .collect()
        };
        for (i, actual) in values.into_iter().enumerate() {
            let expected = if i < 32 { first } else { 14.0 / 3.0 };
            assert!(
                (actual - expected).abs() < 0.005,
                "{mode}/{i}: {actual}, expected {expected}"
            );
        }
    }
}
