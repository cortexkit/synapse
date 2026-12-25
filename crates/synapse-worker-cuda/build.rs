fn main() {
    // This also watches build.rs, which keeps Cargo from falling back to watching
    // every file in this package where the script has no other inputs.
    cortexkit_windows_program_info::embed(&cortexkit_windows_program_info::Program {
        file: "ck-synapse-worker-cuda",
        description: "Local AI Engine (NVIDIA)",
        version: env!("CARGO_PKG_VERSION"),
    });
    if std::env::var_os("CARGO_FEATURE_CUDA").is_some()
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
    {
        let cuda_root = std::env::var_os("CUDA_HOME")
            .or_else(|| std::env::var_os("CUDA_PATH"))
            .map(std::path::PathBuf::from)
            .expect("Windows owned-CUDA packaging requires CUDA_HOME or CUDA_PATH");
        let header = cuda_root.join("include/cuda.h");
        println!("cargo:rerun-if-env-changed=CUDA_HOME");
        println!("cargo:rerun-if-env-changed=CUDA_PATH");
        println!("cargo:rerun-if-changed={}", header.display());
        let contents =
            std::fs::read_to_string(&header).expect("cannot read CUDA toolkit include/cuda.h");
        let version = contents.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            (fields.next() == Some("#define") && fields.next() == Some("CUDA_VERSION"))
                .then(|| fields.next()?.parse::<u32>().ok())
                .flatten()
        });
        assert!(
            version.is_some_and(|version| version / 1000 == 13),
            "Windows owned-CUDA packaging requires CUDA 13; CUDA 12 DLL names are incompatible"
        );
        // Link arguments on the engine rlib do not propagate to this executable.
        println!("cargo:rustc-link-lib=delayimp");
        // Delay runtime imports so --probe-floor can report missing libraries
        // as typed refusals instead of the OS loader exiting before main.
        for name in ["cublasLt64_13.dll", "cublas64_13.dll", "cudart64_13.dll"] {
            println!("cargo:rustc-link-arg=/DELAYLOAD:{name}");
        }
    }
}
