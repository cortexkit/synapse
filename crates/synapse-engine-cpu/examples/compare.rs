//! Compares the engine with the makers' own calculation of a real model, and times it.
//! `compare MODEL.gguf EXPECTED.bin`
//!
//! EXPECTED.bin holds little-endian 32-bit values: the number of texts, then for each
//! text its number of tokens, the tokens and its expected vector.

use std::time::Instant;

const MIN_COSINE: f64 = 0.99999;

fn main() -> anyhow::Result<()> {
    let mut arguments = std::env::args().skip(1);
    let (Some(model), Some(expected)) = (arguments.next(), arguments.next()) else {
        anyhow::bail!("compare MODEL.gguf EXPECTED.bin");
    };
    let started = Instant::now();
    let encoder = synapse_engine_cpu::Encoder::load(model.as_ref())?;
    println!("loaded in {:.0?}", started.elapsed());
    let bytes = std::fs::read(expected)?;
    let mut values = bytes.as_chunks().0.iter().copied().map(u32::from_le_bytes);
    let mut next = || values.next().expect("the file ends too early");
    let mut lowest = 1.0f64;
    let mut times = Vec::new();
    let count = next();
    anyhow::ensure!(count > 0, "expected at least one reference vector");
    for _ in 0..count {
        let length = next();
        let tokens: Vec<u32> = (0..length).map(|_| next()).collect();
        let expected: Vec<f32> = (0..encoder.dimensions())
            .map(|_| f32::from_bits(next()))
            .collect();
        let started = Instant::now();
        let vector = encoder.embed(&tokens, &mut || true)?.expect("a result");
        times.push((tokens.len(), started.elapsed()));
        let dot = |left: &[f32], right: &[f32]| -> f64 {
            left.iter()
                .zip(right)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum()
        };
        let cosine =
            dot(&vector, &expected) / (dot(&vector, &vector) * dot(&expected, &expected)).sqrt();
        anyhow::ensure!(
            cosine.is_finite(),
            "non-finite cosine for a {length}-token case"
        );
        lowest = lowest.min(cosine);
    }
    times.sort();
    for (tokens, time) in &times {
        let speed = *tokens as f64 / time.as_secs_f64();
        println!("{tokens} tokens: {time:.1?}, {speed:.0} a second");
    }
    println!("lowest cosine {lowest:.7}");
    anyhow::ensure!(
        lowest >= MIN_COSINE,
        "cosine {lowest:.7} below {MIN_COSINE}"
    );
    Ok(())
}
