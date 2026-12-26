fn main() {
    embed_manifest();
    println!("cargo:rerun-if-env-changed=CUDACXX");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=PROFILE");
    println!("cargo:rerun-if-env-changed=SYNAPSE_CUDA_STATIC_LIBSTDCXX");

    for source in [
        "src/port/cuda_family_common.cuh",
        "src/port/plan_room.h",
        "src/port/cuda_runtime_support.cu",
        "src/port/cuda_modernbert.cu",
        "src/port/cuda_qwen3.cu",
        "src/port/cuda_qwen3_bundle.cu",
        "src/port/cuda_qwen3_asr.cuh",
        "src/port/cuda_qwen3_asr_ops.cuh",
        "src/port/cuda_qwen3_asr_encoder.cuh",
        "src/port/cuda_qwen3_asr_decoder.cuh",
        "src/port/cuda_parakeet.cu",
        "src/port/parakeet_allocation_meter.h",
        "src/cublas_linux.cpp",
    ] {
        println!("cargo:rerun-if-changed={source}");
    }

    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        println!("cargo:warning=owned CUDA is disabled on macOS");
        return;
    }

    let cuda_root = std::env::var_os("CUDA_HOME")
        .or_else(|| std::env::var_os("CUDA_PATH"))
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::path::PathBuf::from("/usr/local/cuda"));
    let include = cuda_root.join("include");

    // CUDACXX names the compiler outright (cross/toolchain installs); otherwise
    // resolve nvcc under the toolkit root. Windows needs the .exe suffix:
    // `bin/nvcc` does not exist there and cc::Build reports it as a missing
    // compiler rather than falling back to the host C++ compiler.
    let nvcc = std::env::var_os("CUDACXX")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            let name = if target_os == "windows" {
                "nvcc.exe"
            } else {
                "nvcc"
            };
            cuda_root.join("bin").join(name)
        });

    let mut build = cc::Build::new();
    // Ready-made code for every GPU generation: code for x.0 runs on all of x.
    // A driver translates PTX only from a toolkit no newer than itself, so with
    // PTX alone a CUDA 13.0 driver would refuse kernels built with toolkit 13.2.
    for generation in ["75", "80", "90", "100", "110", "120"] {
        build.flag(format!(
            "-gencode=arch=compute_{generation},code=sm_{generation}"
        ));
    }
    build
        .compiler(&nvcc)
        .cpp(true)
        .no_default_flags(true)
        .warnings(false)
        .extra_warnings(false)
        .include("src/port")
        .include(&include)
        // PTX for GPUs newer than this toolkit. Their drivers are newer too.
        .flag("-gencode=arch=compute_75,code=compute_75")
        .flag("-O3")
        .flag("--threads=4")
        .flag("-Wno-deprecated-gpu-targets")
        .file("src/port/cuda_runtime_support.cu")
        .file("src/port/cuda_modernbert.cu")
        .file("src/port/cuda_qwen3_bundle.cu");
    build.file("src/port/cuda_parakeet.cu");
    // Position-independent host code is an ELF concern. Forwarded to MSVC it is
    // an unknown-option error out of cl, which nvcc surfaces as a build failure,
    // so the flag is applied only where the host toolchain accepts it.
    if target_os != "windows" {
        build.flag("-Xcompiler=-fPIC");
    } else if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
        && std::env::var("CARGO_CFG_TARGET_FEATURE")
            .is_ok_and(|features| features.split(',').any(|feature| feature == "crt-static"))
    {
        // The nvcc invocation bypasses cc-rs's default MSVC runtime flags.
        build.flag("-Xcompiler=/MT");
    }
    if std::env::var("PROFILE").as_deref() == Ok("release") {
        build.flag("-lineinfo");
    }
    if target_os == "linux" {
        // Defines the cuBLAS functions the kernels call, so the worker has no
        // link-time dependency on cuBLAS and starts without it.
        build.file("src/cublas_linux.cpp");
        if let Some(dir) = std::env::var_os("SYNAPSE_CUDA_STATIC_LIBSTDCXX") {
            // Use the archive from the same GCC as nvcc's host objects, not
            // whatever libstdc++ is installed on the deployment machine.
            println!(
                "cargo:rustc-link-search=native={}",
                std::path::Path::new(&dir).display()
            );
            build.cpp_link_stdlib_static(true);
        }
    }
    build.compile("synapse_owned_cuda");

    let lib_dir = if target_os == "windows" {
        cuda_root.join("lib/x64")
    } else {
        cuda_root.join("lib64")
    };
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    if target_os == "windows" {
        // CUDA 13's redist archives place cublas's import library beside its
        // DLL in bin/x64 (the 12.x layout keeps it under lib/x64). Search
        // both so cublas/cublasLt resolve on either toolkit line; duplicated
        // search paths are harmless to link.exe.
        println!(
            "cargo:rustc-link-search=native={}",
            cuda_root.join("bin/x64").display()
        );
        println!(
            "cargo:rustc-link-search=native={}",
            cuda_root.join("bin").display()
        );
    }

    if target_os == "linux" {
        // nvcc registers the kernels from static constructors, so the CUDA
        // runtime must be present at program start. The static runtime starts
        // without a driver and loads libcuda.so.1 on first use.
        println!("cargo:rustc-link-lib=static=cudart_static");
        for system in ["dl", "pthread", "rt"] {
            println!("cargo:rustc-link-lib={system}");
        }
    } else {
        println!("cargo:rustc-link-lib=cublasLt");
        println!("cargo:rustc-link-lib=cublas");
        println!("cargo:rustc-link-lib=cudart");
    }
}

fn embed_manifest() {
    use sha2::{Digest, Sha256};
    let path = "../../bench/parity/models.json";
    println!("cargo:rerun-if-changed={path}");
    let manifest: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("read model manifest"))
            .expect("parse model manifest");
    fn canonical(value: &serde_json::Value, out: &mut Vec<u8>) {
        use serde_json::Value;
        match value {
            Value::Object(map) => {
                let mut keys: Vec<_> = map.keys().collect();
                keys.sort();
                out.push(b'{');
                for (i, key) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    out.extend(serde_json::to_vec(key).unwrap());
                    out.push(b':');
                    canonical(&map[key], out);
                }
                out.push(b'}');
            }
            Value::Array(items) => {
                out.push(b'[');
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(b',');
                    }
                    canonical(v, out);
                }
                out.push(b']');
            }
            scalar => out.extend(serde_json::to_vec(scalar).unwrap()),
        }
    }
    let mut bytes = Vec::new();
    canonical(&manifest, &mut bytes);
    println!(
        "cargo:rustc-env=SYNAPSE_CUDA_MANIFEST_DIGEST={:x}",
        Sha256::digest(&bytes)
    );
    std::fs::write(
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("models.json"),
        bytes,
    )
    .expect("write canonical manifest");
}
