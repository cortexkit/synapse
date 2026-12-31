fn main() {
    for source in [
        "src/qwen3_mpsgraph.m",
        "src/modernbert_mpsgraph.m",
        "src/parakeet_mpsgraph.m",
        "src/mpsgraph_runtime.m",
        "src/mpsgraph_runtime.h",
        "src/qwen3_asr/driver.m",
        "src/qwen3_asr/encoder.m",
        "src/qwen3_asr/weights.m",
        "src/qwen3_asr/decoder.metal",
        "src/qwen3_asr/attention.metal.h",
        "src/qwen3_asr/prefill.metal.h",
    ] {
        println!("cargo:rerun-if-changed={source}");
    }
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    cc::Build::new()
        .file("src/mpsgraph_runtime.m")
        .file("src/qwen3_mpsgraph.m")
        .file("src/modernbert_mpsgraph.m")
        .flag("-fobjc-exceptions")
        .compile("synapse_owned_mpsgraph");

    cc::Build::new()
        .file("src/parakeet_mpsgraph.m")
        .flag("-fobjc-arc")
        .flag("-fobjc-exceptions")
        // Its failures are exceptions. Without this flag, ARC never releases what a
        // function held when an exception ended it, up to a whole recording's buffers.
        .flag("-fobjc-arc-exceptions")
        .compile("synapse_parakeet_mpsgraph");

    build_qwen3_asr();

    for framework in [
        "Foundation",
        "Accelerate",
        "Metal",
        "MetalPerformanceShaders",
        "MetalPerformanceShadersGraph",
    ] {
        println!("cargo:rustc-link-lib=framework={framework}");
    }
}

fn build_qwen3_asr() {
    use std::{path::PathBuf, process::Command};

    println!("cargo:rerun-if-env-changed=DEVELOPER_DIR");
    cc::Build::new()
        .file("src/qwen3_asr/driver.m")
        .file("src/qwen3_asr/encoder.m")
        .file("src/qwen3_asr/weights.m")
        .flag("-fobjc-arc")
        .flag("-fobjc-exceptions")
        .flag("-fobjc-arc-exceptions")
        .compile("synapse_qwen3_asr_metal");

    let out = PathBuf::from(std::env::var_os("OUT_DIR").expect("Cargo OUT_DIR"));
    let library = out.join("qwen3_asr.metallib");
    let air = out.join("qwen3_asr.air");
    let has_metal = Command::new("xcrun")
        .args(["--find", "metal"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !has_metal {
        // Existing MPSGraph engines can be built with Command Line Tools alone.
        // An empty library makes only the explicit ASR decoder refuse loading.
        println!("cargo:warning=Metal compiler not found; Qwen3-ASR Metal decoder unavailable");
        std::fs::write(library, []).expect("write unavailable Qwen3-ASR metallib marker");
        return;
    }
    assert!(
        Command::new("xcrun")
            .args([
                "-sdk",
                "macosx",
                "metal",
                "-fno-fast-math",
                "-c",
                "src/qwen3_asr/decoder.metal",
                "-o"
            ])
            .arg(&air)
            .status()
            .expect("run Metal compiler")
            .success(),
        "compile Qwen3-ASR Metal kernels"
    );
    assert!(
        Command::new("xcrun")
            .args(["-sdk", "macosx", "metallib"])
            .arg(air)
            .arg("-o")
            .arg(library)
            .status()
            .expect("run metallib linker")
            .success(),
        "link Qwen3-ASR metallib"
    );
}
