fn main() {
    // This also keeps Cargo from running the script again when an unrelated test or
    // doc changes. Cargo supplies the backend selection.
    cortexkit_windows_program_info::embed(&cortexkit_windows_program_info::Program {
        file: "ck-synapse-worker-llama",
        description: "Local AI Engine (text generation)",
        version: env!("CARGO_PKG_VERSION"),
    });
    let backends = [
        ("cpu", std::env::var_os("CARGO_FEATURE_CPU").is_some()),
        ("cuda", std::env::var_os("CARGO_FEATURE_CUDA").is_some()),
        ("vulkan", std::env::var_os("CARGO_FEATURE_VULKAN").is_some()),
    ];
    let enabled: Vec<_> = backends
        .iter()
        .filter_map(|(name, enabled)| enabled.then_some(*name))
        .collect();
    if enabled.len() != 1 {
        panic!(
            "ck-synapse-worker-llama requires exactly one backend feature (got {})",
            if enabled.is_empty() {
                "none".to_string()
            } else {
                enabled.join(", ")
            }
        );
    }
    if backends[2].1 {
        load_vulkan_at_run_time();
    }
}

/// `llama-cpp-sys-2` links the Vulkan loader, which servers, containers and
/// computers without a graphics driver don't have. Keep it out of the libraries
/// the operating system must find before the worker can start.
fn load_vulkan_at_run_time() {
    if std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc") {
        println!("cargo:rustc-link-lib=delayimp");
        println!("cargo:rustc-link-arg=/DELAYLOAD:vulkan-1.dll");
    } else if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rerun-if-changed=src/vulkan_linux.c");
        println!("cargo:rerun-if-env-changed=VULKAN_SDK");
        let mut build = cc::Build::new();
        build.file("src/vulkan_linux.c").cargo_metadata(false);
        if let Some(sdk) = std::env::var_os("VULKAN_SDK") {
            build.include(std::path::Path::new(&sdk).join("include"));
        }
        build.compile("synapse_vulkan_forwarders");
        println!(
            "cargo:rustc-link-search=native={}",
            std::env::var("OUT_DIR").expect("Cargo sets OUT_DIR")
        );
        // The whole archive goes in ahead of llama's own link flags. The
        // functions are then already defined when the linker reaches
        // libvulkan, and --as-needed drops it.
        println!("cargo:rustc-link-lib=static:+whole-archive=synapse_vulkan_forwarders");
    }
}
