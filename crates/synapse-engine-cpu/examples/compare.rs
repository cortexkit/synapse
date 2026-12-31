//! Compares the engine with the makers' own calculation of a real model, and times it.
//! `compare MODEL.gguf EXPECTED.bin`
//!
//! EXPECTED.bin holds little-endian 32-bit values: the number of texts, then for each
//! text its number of tokens, the tokens and its expected vector.

use std::time::Instant;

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
    let mut lowest = 1.0f32;
    let mut times = Vec::new();
    for _ in 0..next() {
        let length = next();
        let tokens: Vec<u32> = (0..length).map(|_| next()).collect();
        let expected: Vec<f32> = (0..encoder.dimensions())
            .map(|_| f32::from_bits(next()))
            .collect();
        let started = Instant::now();
        let vector = encoder.embed(&tokens, &mut || true)?.expect("a result");
        times.push((tokens.len(), started.elapsed()));
        lowest = lowest.min(vector.iter().zip(&expected).map(|(a, b)| a * b).sum());
    }
    times.sort();
    for (tokens, time) in &times {
        let speed = *tokens as f64 / time.as_secs_f64();
        println!("{tokens} tokens: {time:.1?}, {speed:.0} a second");
    }
    println!("lowest cosine {lowest:.7}");
    Ok(())
}
