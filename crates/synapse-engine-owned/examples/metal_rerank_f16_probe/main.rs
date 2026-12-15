//! Opt-in hardware comparison; `cargo test` does not run this probe.
//! `metal_rerank_f16_probe MODE MODEL_CACHE PACKAGE_CACHE OUTPUT_DIR`
//! Modes: `parity`, `latency`, `memory-f32`, `memory-f16`. A model cache of `-`
//! uses the same default-root resolution as the module.

#[cfg(target_os = "macos")]
mod probe;

#[cfg(target_os = "macos")]
fn main() -> anyhow::Result<()> {
    probe::run()
}

#[cfg(not(target_os = "macos"))]
fn main() -> std::process::ExitCode {
    eprintln!("metal_rerank_f16_probe requires macOS and Metal");
    std::process::ExitCode::FAILURE
}
