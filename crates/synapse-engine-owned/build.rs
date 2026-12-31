fn main() {
    for source in [
        "src/qwen3_mpsgraph.m",
        "src/modernbert_mpsgraph.m",
        "src/parakeet_mpsgraph.m",
        "src/mpsgraph_runtime.m",
        "src/mpsgraph_runtime.h",
        "src/gpu_wake.m",
        "src/qwen3_asr/driver.m",
        "src/qwen3_asr/encoder.m",
        "src/qwen3_asr/weights.m",
        "src/qwen3_asr/decoder.metal",
        "src/qwen3_asr/attention.metal.h",
        "src/qwen3_asr/prefill.metal.h",
        "src/qwen3_asr/prefill_tensor.metal",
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

    cc::Build::new()
        .file("src/gpu_wake.m")
        .flag("-fobjc-arc")
        .compile("synapse_gpu_wake");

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
    let tensor_library = out.join("qwen3_asr_tensor.metallib");
    let library = out.join("qwen3_asr.metallib");
    let has_metal = Command::new("xcrun")
        .args(["--find", "metal"])
        .output()
        .is_ok_and(|output| output.status.success());
    if !has_metal {
        // Existing MPSGraph engines can be built with Command Line Tools alone.
        // An empty library makes only the explicit ASR decoder refuse loading.
        println!("cargo:warning=Metal compiler not found; Qwen3-ASR Metal decoder unavailable");
        std::fs::write(library, []).expect("write unavailable Qwen3-ASR metallib marker");
        std::fs::write(tensor_library, []).expect("write unavailable tensor metallib marker");
        return;
    }
    assert!(
        compile_metal("decoder.metal", &["-fno-fast-math"], None, &library),
        "compile Qwen3-ASR Metal kernels"
    );

    // Metal 4 needs Xcode 26, while the default one can be older. The variable
    // names an Xcode that has it, and then a failure ends the build: without
    // this library the engine works on every Mac, but slower on an M5.
    println!("cargo:rerun-if-env-changed=SYNAPSE_METAL4_DEVELOPER_DIR");
    let metal4 = std::env::var("SYNAPSE_METAL4_DEVELOPER_DIR").ok();
    let flags = [
        "-fno-fast-math",
        "-std=metal4.0",
        "-mmacosx-version-min=26.0",
    ];
    if !compile_metal(
        "prefill_tensor.metal",
        &flags,
        metal4.as_deref(),
        &tensor_library,
    ) {
        assert!(metal4.is_none(), "compile the Metal 4 kernel of Qwen3-ASR");
        println!("cargo:warning=no Metal 4 compiler; Qwen3-ASR won't use an M5's matrix units");
        std::fs::write(tensor_library, []).expect("write unavailable tensor metallib marker");
    }
}

/// Compile one file of `src/qwen3_asr` into a Metal library of its own.
fn compile_metal(
    source: &str,
    flags: &[&str],
    developer_dir: Option<&str>,
    library: &std::path::Path,
) -> bool {
    let xcrun = || {
        let mut command = std::process::Command::new("xcrun");
        if let Some(directory) = developer_dir {
            command.env("DEVELOPER_DIR", directory);
        }
        command.args(["-sdk", "macosx"]);
        command
    };
    let air = library.with_extension("air");
    let compiled = xcrun()
        .arg("metal")
        .args(flags)
        .arg("-c")
        .arg(format!("src/qwen3_asr/{source}"))
        .arg("-o")
        .arg(&air)
        .status()
        .expect("run Metal compiler")
        .success();
    compiled
        && xcrun()
            .arg("metallib")
            .arg(air)
            .arg("-o")
            .arg(library)
            .status()
            .expect("run metallib linker")
            .success()
}
