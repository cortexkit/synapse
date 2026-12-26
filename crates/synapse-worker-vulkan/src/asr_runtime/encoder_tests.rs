use half::f16;

use super::{super::memory::half_buffer, *};
use crate::runtime::Device;

#[test]
#[ignore = "requires a Vulkan software adapter (e.g. lavapipe)"]
fn asr_encoder_preserves_fp32_activations_with_f16_weights() {
    let device = Device::software_for_tests().unwrap();
    let mut gpu = Compute::new(device.clone()).unwrap();
    let weights = Memory::new(&device, vec![half_buffer("tiny.weight", 4)]).unwrap();
    let mem = Memory::new(
        &device,
        vec![
            buffer("input", 8),
            buffer("projected", 8),
            buffer("residual", 8),
            half_buffer("span", 2),
        ],
    )
    .unwrap();
    let mut weight_bytes = [1.0f32, 0.0, 0.0, 1.0]
        .into_iter()
        .flat_map(|x| f16::from_f32(x).to_bits().to_le_bytes())
        .collect::<Vec<_>>();
    weights.write("tiny.weight", 0, &mut weight_bytes).unwrap();
    let mut input_bytes = [1.0001f32, -0.1234567]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();
    mem.write("input", 0, &mut input_bytes).unwrap();

    let mut encoder = Encoder {
        gpu: &mut gpu,
        weights: &weights,
        mem: &mem,
    };
    encoder
        .linear("tiny", shape(1, 2, 2), "input", "projected", false, false)
        .unwrap();
    encoder
        .element(
            Params {
                op: 1,
                ..shape(1, 2, 0)
            },
            "input",
            "projected",
            "residual",
        )
        .unwrap();
    gpu.flush().unwrap();

    let mut raw = [0; 8];
    mem.read("residual", &mut raw).unwrap();
    let actual = raw
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(f32::from_le_bytes)
        .collect::<Vec<_>>();
    assert_eq!(actual, [2.0002, -0.2469134]);

    gpu.insert_encoder_span(shape(1, 2, 0), (&mem, "residual"), (&mem, "span"))
        .unwrap();
    gpu.flush().unwrap();
    let mut span = [0; 4];
    mem.read("span", &mut span).unwrap();
    let expected_span = [2.0002, -0.2469134].map(|x| f16::from_f32(x).to_bits().to_le_bytes());
    assert_eq!(span.as_chunks::<2>().0, expected_span.as_slice());
}

#[test]
#[ignore = "requires a Vulkan software adapter (e.g. lavapipe)"]
fn asr_encoder_attention_stays_in_its_window_and_in_fp32() {
    let device = Device::software_for_tests().unwrap();
    let mut gpu = Compute::new(device.clone()).unwrap();
    let mem = Memory::new(
        &device,
        vec![
            buffer("query", 2 * 16 * 4),
            buffer("key", 4 * 16 * 4),
            buffer("value", 4 * 16 * 4),
            buffer("score", 3 * 4),
            buffer("out", 16 * 4),
        ],
    )
    .unwrap();
    let query = 4.00012f32;
    let keys = [1.00013f32, -0.50007, 0.00029];
    let values = [1.0027f32, -7.11, 4.03105];
    // Row 0 belongs to the window before. If it counted, it would win.
    let before = 100.0f32;
    for (name, first_columns) in [
        ("query", &[before, query][..]),
        ("key", &[before, keys[0], keys[1], keys[2]]),
        ("value", &[before, values[0], values[1], values[2]]),
    ] {
        let mut bytes = vec![0; first_columns.len() * 16 * 4];
        for (row, &value) in first_columns.iter().enumerate() {
            let start = row * 16 * 4;
            bytes[start..start + 4].copy_from_slice(&value.to_le_bytes());
        }
        mem.write(name, 0, &mut bytes).unwrap();
    }
    gpu.encoder_attention(
        Params {
            a: 1,
            src: 16,
            ..shape(1, 3, 16)
        }
        .encoder_f32(),
        (&mem, "query"),
        (&mem, "key"),
        (&mem, "value"),
        (&mem, "score"),
        (&mem, "out"),
    )
    .unwrap();
    gpu.flush().unwrap();
    let mut raw = [0; 64];
    mem.read("out", &mut raw).unwrap();
    let actual = f32::from_le_bytes(raw.as_chunks::<4>().0[0]);
    let exps = keys.map(|k| (f64::from(query) * f64::from(k) * 0.25).exp());
    let expected = exps
        .into_iter()
        .zip(values)
        .map(|(e, v)| e * f64::from(v))
        .sum::<f64>()
        / exps.iter().sum::<f64>();
    assert!(
        (f64::from(actual) - expected).abs() < 3e-6,
        "{actual}, expected {expected}"
    );
}
