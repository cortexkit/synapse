# Qwen3-ASR CUDA engine gate

Use a real NVIDIA GPU (compute capability 7.5 or later) with a compatible
driver, CUDA 13.2 toolkit and runtime libraries, Rust 1.89 or later, and Python 3.
On Windows, run from a native Visual Studio developer shell and add the CUDA DLL
directory to `PATH`; on Linux, put the CUDA shared libraries on the loader path.
Set `CUDA_HOME` or `CUDA_PATH` to the toolkit if it isn't at the platform default.
Run with the device otherwise idle. Save `nvidia-smi`, `nvcc --version`, the
checkout SHA, and the test output. A driverless build is not a GPU run.

From a clean checkout, stage these **public** inputs (they are not in Git):

1. The three pinned model artifacts under one directory: `weights.q8_0`,
   `lineage.json` and `remaining.f16.safetensors`. Reuse the object from the public
   Q8 run described in `bench/parity/reference/QUANT-GATE-RUN.md` if it matches
   the derived digests in `bench/parity/models.json`, or download the pinned checkpoint
   using `bench/parity/reference/qwen3_asr_reference.py`'s `fetch_model` and
   produce the object as in `bench/parity/reference/QUANT-GATE-RUN.md`:

   ```sh
   cargo run --locked --release --manifest-path bench/parity/Cargo.toml --no-default-features --features q8-derive --bin q8-derive -- qwen3-asr-1.7b <model-directory> <derived-cache>
   ```

   Use the generated `<derived-cache>/owned-decode-q8/<key>` directory. The
   engine verifies Q8/f16 hashes and the exact lineage inventory before upload.
2. The public Q8 bundle's `generated/teacher` directory (6,559 JSON files).
   Use the final accepted bundle identified by the checked-in quantization
   profile, not a pilot run, an FP32 trace, or an earlier 30-name candidate.
3. The FP32 reference's external tensor mirror, whose child directory is
   `qwen3-asr-1.7b/`. Its `.f32le` files contain mel and post-projection encoder
   output, named by SHA-256. Stage the mirror described in
   `bench/parity/reference/QWEN3-ASR.md`. Do not regenerate or re-pin tensors on
   the CUDA host. No private inputs or private aggregate are needed.

One command runs the engine gate on Linux and Windows (replace the paths):

```sh
python crates/synapse-engine-cuda/tests/qwen3_asr_hardware.py --teacher <generated/teacher> --tensors <tensor-mirror> --weights <derived-object-directory>
```

The command binds the complete teacher inventory to `teacher_sha256` from the
checked-in `bench/parity/reference/qwen3-asr-quant-profile.json`,
checks the teacher's FP32 trace hash, verifies each tensor before use, and
requires every in-limit fixture to pass. It compares all 2,048-wide encoder rows
at cosine ≥0.999 and all teacher-forced top-1 predictions where the Q8 teacher
margin is strictly above that profile's calibrated τ. It checks completed-work progress and
the 60,001-frame refusal separately. It stops at the first discrepancy and names
the fixture and failing encoder frame or decoder position.

For bring-up, append `--smoke` to run the three frontend edges (`frontend-short`,
`frontend-sub-100-remainder`, `frontend-over-30s`), `earnings22-0002-global`,
`near-silence-00`, `noise-00`, `single-name-1188-133604-0028` and the listed
120-, 300- and 570-second long-form clips. A smoke run does not replace the
complete fixture gate. For the existing lanes, run `tests/shape_plan_hardware.rs`
and the Parakeet instructions in `../synapse-worker-cuda/scripts/transcribe-certify.md`
on the same GPU. Keep their artifacts, profiles and fingerprint inputs fixed.
