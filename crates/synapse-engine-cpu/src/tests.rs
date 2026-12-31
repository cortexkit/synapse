use crate::modernbert::Level;
use crate::Encoder;

const WIDTH: usize = 64;
const INNER: usize = 48;
const LAYERS: usize = 4;
const WORDS: usize = 50;
const REACH: usize = 5;
const ROPE_BASE: f64 = 1_000.0;
const EPSILON: f64 = 1e-5;

/// Numbers between -1 and 1 that are the same in every run.
struct Numbers(u64);

impl Numbers {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        (self.0 >> 40) as f32 / (1 << 23) as f32 - 1.0
    }
}

type Tensors = Vec<(String, usize, usize, Vec<f32>)>;

fn small_model() -> Tensors {
    let mut numbers = Numbers(7);
    let mut tensors = Tensors::new();
    let mut add = |name: String, rows: usize, width: usize| {
        let is_norm = name.contains("norm");
        let values = (0..rows * width)
            .map(|_| numbers.next() * 0.3 + if is_norm { 1.0 } else { 0.0 })
            .collect();
        tensors.push((name, rows, width, values));
    };
    add("token_embd.weight".into(), WORDS, WIDTH);
    add("token_embd_norm.weight".into(), 1, WIDTH);
    for layer in 0..LAYERS {
        let name = |part: &str| format!("blk.{layer}.{part}.weight");
        if layer > 0 {
            add(name("attn_norm"), 1, WIDTH);
        }
        add(name("attn_qkv"), 3 * WIDTH, WIDTH);
        add(name("attn_output"), WIDTH, WIDTH);
        add(name("ffn_norm"), 1, WIDTH);
        add(name("ffn_up"), 2 * INNER, WIDTH);
        add(name("ffn_down"), WIDTH, INNER);
    }
    add("output_norm.weight".into(), 1, WIDTH);
    tensors
}

/// Writes the model as a GGUF file and loads it.
fn load(tensors: &Tensors) -> Encoder {
    let text = |bytes: &mut Vec<u8>, text: &str| {
        bytes.extend((text.len() as u64).to_le_bytes());
        bytes.extend(text.as_bytes());
    };
    let description = [
        ("embedding_length", WIDTH as f32),
        ("attention.head_count", 2.0),
        ("feed_forward_length", INNER as f32),
        ("attention.sliding_window_pattern", 3.0),
        ("attention.sliding_window", 2.0 * REACH as f32),
        ("attention.layer_norm_epsilon", EPSILON as f32),
        ("rope.freq_base", ROPE_BASE as f32),
        ("rope.freq_base_swa", ROPE_BASE as f32),
        ("pooling_type", 1.0),
        ("block_count", LAYERS as f32),
        ("vocab_size", WORDS as f32),
        ("context_length", 200.0),
    ];
    let mut file = b"GGUF".to_vec();
    file.extend(3u32.to_le_bytes());
    file.extend((tensors.len() as u64).to_le_bytes());
    file.extend((description.len() as u64).to_le_bytes());
    for (key, value) in description {
        text(&mut file, &format!("modern-bert.{key}"));
        file.extend(6u32.to_le_bytes());
        file.extend(value.to_le_bytes());
    }
    let mut data = Vec::new();
    for (name, rows, width, values) in tensors {
        text(&mut file, name);
        file.extend(2u32.to_le_bytes());
        file.extend((*width as u64).to_le_bytes());
        file.extend((*rows as u64).to_le_bytes());
        file.extend(0u32.to_le_bytes());
        file.extend((data.len() as u64).to_le_bytes());
        data.extend(values.iter().flat_map(|value| value.to_le_bytes()));
        data.resize(data.len().next_multiple_of(32), 0);
    }
    file.resize(file.len().next_multiple_of(32), 0);
    file.extend(data);
    let path = std::env::temp_dir().join(format!(
        "synapse-engine-cpu-{}-{:?}.gguf",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, file).unwrap();
    let model = Encoder::load(&path).unwrap();
    // A mapped file can be deleted only where that doesn't end the mapping.
    if cfg!(unix) {
        std::fs::remove_file(&path).unwrap();
    }
    model
}

/// ModernBERT as its makers describe it, written for reading and not for speed.
fn by_the_book(tensors: &Tensors, tokens: &[u32]) -> Vec<f64> {
    let tensor = |name: &str| {
        let (_, _, width, values) = tensors
            .iter()
            .find(|tensor| tensor.0 == format!("{name}.weight"))
            .unwrap();
        values
            .chunks(*width)
            .map(|row| row.iter().map(|&value| f64::from(value)).collect())
            .collect::<Vec<Vec<f64>>>()
    };
    let normalize = |row: &[f64], name: &str| -> Vec<f64> {
        let mean = row.iter().sum::<f64>() / row.len() as f64;
        let variance = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / row.len() as f64;
        row.iter()
            .zip(&tensor(name)[0])
            .map(|(v, weight)| (v - mean) / (variance + EPSILON).sqrt() * weight)
            .collect()
    };
    let times = |name: &str, row: &[f64]| -> Vec<f64> {
        tensor(name)
            .iter()
            .map(|weights| weights.iter().zip(row).map(|(w, v)| w * v).sum())
            .collect()
    };
    // The normal distribution's share below x, by adding up many thin slices.
    let share_below = |x: f64| {
        let density = |t: f64| (-t * t / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
        let step = x / 2_000.0;
        0.5 + (0..2_000)
            .map(|slice| density((f64::from(slice) + 0.5) * step) * step)
            .sum::<f64>()
    };

    let words = tensor("token_embd");
    let mut state: Vec<Vec<f64>> = tokens
        .iter()
        .map(|&token| normalize(&words[token as usize], "token_embd_norm"))
        .collect();
    let size = WIDTH / 2;
    for layer in 0..LAYERS {
        let name = |part: &str| format!("blk.{layer}.{part}");
        let projected: Vec<Vec<f64>> = state
            .iter()
            .map(|row| {
                let row = if layer == 0 {
                    row.clone()
                } else {
                    normalize(row, &name("attn_norm"))
                };
                times(&name("attn_qkv"), &row)
            })
            .collect();
        let part = |token: usize, kind: usize, head: usize| {
            let start = kind * WIDTH + head * size;
            projected[token][start..start + size].to_vec()
        };
        let turned = |token: usize, kind: usize, head: usize| {
            let values = part(token, kind, head);
            let half = size / 2;
            let angle = |i: usize| token as f64 / ROPE_BASE.powf(i as f64 / half as f64);
            let left =
                (0..half).map(|i| values[i] * angle(i).cos() - values[i + half] * angle(i).sin());
            let right =
                (0..half).map(|i| values[i + half] * angle(i).cos() + values[i] * angle(i).sin());
            left.chain(right).collect::<Vec<f64>>()
        };
        for (token, row) in state.iter_mut().enumerate() {
            let mut gathered = Vec::new();
            for head in 0..2 {
                let query = turned(token, 0, head);
                let seen: Vec<usize> = (0..tokens.len())
                    .filter(|other| layer % 3 == 0 || other.abs_diff(token) <= REACH)
                    .collect();
                let weights: Vec<f64> = seen
                    .iter()
                    .map(|&other| {
                        let key = turned(other, 1, head);
                        let product: f64 = query.iter().zip(&key).map(|(q, k)| q * k).sum();
                        (product / (size as f64).sqrt()).exp()
                    })
                    .collect();
                let total: f64 = weights.iter().sum();
                let mut sum = vec![0.0; size];
                for (&other, weight) in seen.iter().zip(&weights) {
                    for (sum, value) in sum.iter_mut().zip(part(other, 2, head)) {
                        *sum += value * weight / total;
                    }
                }
                gathered.extend(sum);
            }
            for (value, change) in row.iter_mut().zip(times(&name("attn_output"), &gathered)) {
                *value += change;
            }
        }
        for row in &mut state {
            let wide = times(&name("ffn_up"), &normalize(row, &name("ffn_norm")));
            let gated: Vec<f64> = (0..INNER)
                .map(|i| wide[i] * share_below(wide[i]) * wide[INNER + i])
                .collect();
            for (value, change) in row.iter_mut().zip(times(&name("ffn_down"), &gated)) {
                *value += change;
            }
        }
    }
    let mut vector = vec![0.0; WIDTH];
    for row in &state {
        for (sum, value) in vector.iter_mut().zip(normalize(row, "output_norm")) {
            *sum += value;
        }
    }
    let length = vector.iter().map(|v| v * v).sum::<f64>().sqrt();
    vector.iter().map(|v| v / length).collect()
}

#[test]
fn every_processor_level_calculates_what_the_makers_describe() {
    let tensors = small_model();
    let model = load(&tensors);
    let mut levels = vec![Level::Base];
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        levels.push(Level::Avx2);
    }
    // One token, a text within one block, and one over several blocks.
    for length in [1, 20, 110] {
        let tokens: Vec<u32> = (0..length).map(|i| i * 7 % WORDS as u32).collect();
        let expected = by_the_book(&tensors, &tokens);
        for &level in &levels {
            let vector = model
                .embed_at(level, &tokens, &mut || true)
                .unwrap()
                .unwrap();
            for (value, expected) in vector.iter().zip(&expected) {
                assert!(
                    (f64::from(*value) - expected).abs() < 2e-5,
                    "{level:?}, {length} tokens: {value} instead of {expected}"
                );
            }
        }
    }
}

#[test]
fn a_calculation_ends_when_nobody_needs_it_any_more() {
    let model = load(&small_model());
    let mut layers = 0;
    let result = model.embed(&[1, 2, 3], &mut || {
        layers += 1;
        layers < 3
    });
    assert_eq!(result.unwrap(), None);
    assert_eq!(layers, 3);
}

#[test]
fn texts_that_the_model_cannot_take_are_refused() {
    let model = load(&small_model());
    for tokens in [vec![], vec![0; 201], vec![WORDS as u32]] {
        assert!(model.embed(&tokens, &mut || true).is_err());
    }
}

#[test]
fn a_damaged_file_is_refused() {
    let path = std::env::temp_dir().join(format!("synapse-engine-cpu-bad-{}", std::process::id()));
    let mut endless = b"GGUF".to_vec();
    endless.extend(3u32.to_le_bytes());
    endless.extend(u64::MAX.to_le_bytes());
    endless.extend(u64::MAX.to_le_bytes());
    for bytes in [&b""[..], b"GGUF", b"PK\x03\x04 something else", &endless] {
        std::fs::write(&path, bytes).unwrap();
        assert!(Encoder::load(&path).is_err());
    }
    std::fs::remove_file(&path).unwrap();
}
