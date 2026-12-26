use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::Parser;
use synapse_worker_vulkan::{
    admission::{
        model_requirements, probe, probe_backend, requirements, search_requirements, Probe,
        Required,
    },
    protocol, KERNEL_REVISION, MANIFEST_DIGEST, SHADER_SET,
};

#[derive(Parser)]
#[command(name = "ck-synapse-worker-vulkan")]
struct Args {
    #[arg(long)]
    socket: Option<PathBuf>,
    #[cfg(windows)]
    #[arg(long)]
    pipe: Option<String>,
    #[arg(long)]
    nonce: Option<String>,
    #[arg(long)]
    probe_floor: bool,
    #[arg(long)]
    model: Option<String>,
    #[cfg(feature = "vulkan")]
    #[arg(long)]
    asr_revision: bool,
    #[cfg(feature = "vulkan")]
    #[arg(long)]
    asr_load_manifest: bool,
    #[cfg(all(target_os = "macos", feature = "moltenvk-diagnostic"))]
    #[arg(long)]
    moltenvk_asr_loader: Option<PathBuf>,
}

fn main() -> Result<()> {
    synapse_core::thread_guard::protect_current_thread_or_abort();
    if std::env::args().skip(1).any(|a| a == "--version") {
        println!(
            "ck-synapse-worker-vulkan {} features={} manifest_digest={} kernel_revision={} shader_set={}",
            env!("CARGO_PKG_VERSION"),
            if cfg!(feature = "vulkan") {
                "vulkan"
            } else {
                "none (vulkan disabled)"
            },
            MANIFEST_DIGEST,
            KERNEL_REVISION,
            SHADER_SET
        );
        return Ok(());
    }
    let args = Args::parse();
    #[cfg(feature = "vulkan")]
    if args.asr_revision {
        println!("{}", synapse_worker_vulkan::ASR_REVISION);
        return Ok(());
    }
    #[cfg(feature = "vulkan")]
    if args.asr_load_manifest {
        use std::io::Write;
        std::io::stdout().write_all(&serde_json::to_vec(
            &synapse_worker_vulkan::asr_load_manifest(),
        )?)?;
        return Ok(());
    }
    if args.probe_floor {
        let manifest = synapse_worker_vulkan::manifest();
        let result = match args.model.as_deref() {
            Some(model) => requirements(manifest, model)
                .map(|required| probe(required, synapse_worker_vulkan::enumerate)),
            None => search_requirements(manifest).and_then(|required| {
                let models = model_requirements(manifest)?;
                Ok(probe_backend(
                    required,
                    models,
                    synapse_worker_vulkan::enumerate,
                ))
            }),
        }
        .unwrap_or_else(|code| Probe {
            status: "refused",
            code: Some(code),
            required: Required {
                min_storage_buffer_range: 0,
                min_device_local_bytes: 0,
            },
            observed: None,
            models: Default::default(),
        });
        println!("{}", serde_json::to_string(&result)?);
        std::process::exit(result.exit_code());
    }
    let nonce = args.nonce.context("worker requires --nonce")?;
    #[cfg(unix)]
    {
        let socket = args.socket.context("worker requires --socket")?;
        let mut stream = std::os::unix::net::UnixStream::connect(&socket)
            .with_context(|| format!("connect {}", socket.display()))?;
        #[cfg(all(target_os = "macos", feature = "moltenvk-diagnostic"))]
        if let Some(loader) = args.moltenvk_asr_loader.as_deref() {
            return protocol::session_moltenvk_asr(&mut stream, &nonce, loader);
        }
        protocol::session(&mut stream, &nonce, synapse_worker_vulkan::enumerate)
    }
    #[cfg(windows)]
    {
        let pipe = args.pipe.context("worker requires --pipe")?;
        let hello = protocol::hello(&nonce);
        let (mut stream, max_frame) =
            synapse_core::worker_transport::windows_client::connect_and_handshake(
                &pipe,
                &hello,
                synapse_core::DEFAULT_MAX_FRAME_BYTES,
            )?;
        protocol::request_loop(&mut stream, max_frame, synapse_worker_vulkan::enumerate)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = nonce;
        anyhow::bail!("unsupported worker transport")
    }
}
