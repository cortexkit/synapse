#![cfg(test)]

use std::fs;
use std::process::Command;
use std::sync::mpsc;
use std::time::Duration;

use anyhow::{ensure, Context, Result};

const MIB: u64 = 1024 * 1024;

pub(super) struct Sample {
    pub host: u64,
    pub device: u64,
}

fn nvidia_smi(query: &str) -> Result<String> {
    let output = Command::new("nvidia-smi")
        .args([query, "--format=csv,noheader,nounits"])
        .output()?;
    ensure!(
        output.status.success(),
        "nvidia-smi failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    Ok(String::from_utf8(output.stdout)?)
}

/// Host memory of the worker and the GPU memory it uses. In a container,
/// `nvidia-smi` may list processes by the host's ids or not at all; the memory
/// in use on the whole GPU then stands in for it, which can only be too high.
pub(super) fn sample(pid: u32) -> Result<Sample> {
    let status = fs::read_to_string(format!("/proc/{pid}/status"))?;
    let host = status
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:"))
        .and_then(|line| line.split_whitespace().next())
        .context("worker VmRSS missing from /proc")?
        .parse::<u64>()?
        * 1024;
    let apps = nvidia_smi("--query-compute-apps=pid,used_gpu_memory")?;
    let mut device = 0;
    for (app, mib) in apps.lines().filter_map(|line| line.split_once(',')) {
        if app.trim().parse::<u32>() == Ok(pid) {
            device += mib
                .trim()
                .parse::<u64>()
                .context("NVIDIA process memory is unavailable")?
                * MIB;
        }
    }
    if device == 0 {
        device = nvidia_smi("--query-gpu=memory.used")?
            .trim()
            .parse::<u64>()
            .context("the memory gate needs a computer with one NVIDIA GPU")?
            * MIB;
    }
    ensure!(
        device > 0 && host > 0,
        "missing resident memory for CUDA worker pid {pid}"
    );
    Ok(Sample { host, device })
}

pub(super) fn measure<T>(pid: u32, work: impl FnOnce() -> Result<T>) -> Result<(T, Sample, usize)> {
    let mut peak = sample(pid)?;
    let (done, sampling) = mpsc::channel::<()>();
    let sampler = std::thread::spawn(move || -> Result<_> {
        let mut count = 1;
        while let Err(mpsc::RecvTimeoutError::Timeout) =
            sampling.recv_timeout(Duration::from_millis(50))
        {
            let current = sample(pid)?;
            peak.host = peak.host.max(current.host);
            peak.device = peak.device.max(current.device);
            count += 1;
        }
        Ok((peak, count))
    });
    let result = work();
    drop(done);
    let (peak, count) = sampler
        .join()
        .map_err(|_| anyhow::anyhow!("CUDA memory sampler panicked"))??;
    ensure!(count > 1, "no CUDA memory sample taken during the request");
    Ok((result?, peak, count))
}

pub(super) fn check_limit(which: &str, measured: u64) -> Result<()> {
    match std::env::var(format!("SYNAPSE_CUDA_ASR_{which}_LIMIT")) {
        Ok(limit) => ensure!(
            measured <= limit.parse::<u64>()?,
            "{which} device memory exceeds {limit} bytes: {measured}"
        ),
        Err(std::env::VarError::NotPresent) => {
            println!("{which} limit not supplied; reported measurement only")
        }
        Err(error) => return Err(error.into()),
    }
    Ok(())
}
