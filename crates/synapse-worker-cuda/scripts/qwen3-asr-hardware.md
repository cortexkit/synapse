# Qwen3-ASR CUDA worker verification

Run this gate on Linux with an otherwise idle NVIDIA GPU, CUDA 13.2, and the
pinned **public** artifacts from the [CUDA engine hardware gate](../../synapse-engine-cuda/QWEN3-ASR-HARDWARE.md).
`TEACHER` is the accepted bundle's `generated/teacher` directory; `TENSORS` is
the external mirror containing `qwen3-asr-1.7b/`; `WEIGHTS` contains
`weights.q8_0`, `lineage.json`, and `remaining.f16.safetensors`.

```sh
cargo clippy --locked -p synapse-worker-cuda --features cuda --all-targets -- -D warnings
cargo test --locked -p synapse-worker-cuda --features cuda asr
python3 crates/synapse-worker-cuda/scripts/qwen3-asr-hardware.py \
  --teacher "$TEACHER" --tensors "$TENSORS" --weights "$WEIGHTS"
```

Record `nvcc --version`, the script output, and the worker commit. The script
builds the worker and drives protocol v4 over its Unix socket. It checks a forced
trace with zero supplied IDs, a real no-stop generation at a cap of one, free
decode of the 9.5-minute public clip with the bias list in its hash-pinned prompt,
and the 600-second forced request. The latter preserves the list and extends the
public mel clip to the maximum duration for measurement. Progress must match the
engine's completed-work counts and precede the observation. The final request pauses the
spawned worker after its first prefill chunk and requires a no-progress timeout.
The injected-stall check uses a two-second window, not the normal 120-second
inference watchdog. The harness kills and joins only the worker it spawned.

Post-LOAD host RSS comes from `/proc/<pid>/status`; device residency and the
sampled request peak come from `nvidia-smi` process accounting (MiB resolution).
The gate reports host RSS peak separately. Without limits the report contains
measurements only. To check declared device limits, append
`--resident-limit <bytes> --peak-limit <bytes>`; each compares the measured
device value to its stated bound. Sampling is not an allocation high-water mark;
retain the sample count and allow headroom in the declared peak.

The CUDA worker's Qwen3-ASR LOAD uses format `qwen3-asr`, profile
`qwen3-asr-1.7b.owned-cuda`, operation `transcribe`, revision `qwen3-asr-cuda-v1`,
and `max_duration_ms` no greater than `600000`. Write the manifest beside the
three artifacts using compact `serde_json::to_vec(&AsrLoadManifest)` with the
relative filenames above, `sha256:`-prefixed digests, and no trailing newline.
LOAD's digest is the SHA-256 of those exact bytes. The worker also verifies all
three files, before returning `LOADED` with the ASR revision.
