# Qwen3-ASR on Vulkan

This tests the worker directly over protocol v4. It does not start the module,
run the Parakeet companion, or use private recordings. The runner needs Python
3.10+ and NumPy (`numpy==2.2.6` is the reference version).

Inputs, all outside git:

- `TEACHER`: the `generated/teacher` directory produced by the public
  [Q8_0 quantization gate](../../bench/parity/reference/QUANT-GATE.md). The runner
  verifies the aggregate teacher hash even for smoke runs.
- `TENSORS`: the FP32 external tensor cache root (containing `qwen3-asr-1.7b/`).
  Mel and encoder bytes are checked against the pinned FP32 traces on each case.
- `WEIGHTS`: the derived directory containing `weights.q8_0`, `lineage.json`,
  and `remaining.f16.safetensors`. The worker writes the canonical LOAD manifest
  using `--asr-load-manifest` and independently hashes it and all three files.

## MoltenVK smoke

Use the real SDK 1.4.357.0 and set the input paths above. From the repository root:

```sh
export VK_ICD_FILENAMES="$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json"
cargo build --locked --release -p synapse-worker-vulkan --features moltenvk-diagnostic
python3 crates/synapse-worker-vulkan/scripts/qwen3_asr_gate.py \
  --worker target/release/ck-synapse-worker-vulkan \
  --moltenvk-loader "$VULKAN_SDK/lib/libvulkan.1.dylib" \
  --teacher "$TEACHER" --tensors "$TENSORS" --weights "$WEIGHTS" \
  --smoke --output "$OUT"
```

The named cases are `frontend-short`, `frontend-sub-100-remainder`,
`frontend-over-30s`, `librispeech-test-clean-1089-134686-0001`,
`single-name-8555-292519-0002`, `near-silence-00`, `noise-00`,
`long-form-120-list`, `long-form-570-list`, and `over-limit`. Use `--case ID` for
a focused diagnosis; it is not acceptance coverage. MoltenVK is a smoke run,
not a release-validation run. It reports RSS and Vulkan driver allocation requirements;
Apple's unified memory is not NVIDIA VRAM.

## Linux NVIDIA full-corpus gate

On a Linux host with a physical NVIDIA GPU and the pinned SDK:

```sh
cargo build --locked --release -p synapse-worker-vulkan --features vulkan
python3 crates/synapse-worker-vulkan/scripts/qwen3_asr_gate.py \
  --worker target/release/ck-synapse-worker-vulkan \
  --teacher "$TEACHER" --tensors "$TENSORS" --weights "$WEIGHTS" \
  --nvidia --peak-check --stall-check --output "$OUT"
```

The runner grades every encoder row at cosine ≥ 0.999 and every teacher-forced
position where the teacher's top-two logit gap exceeds the threshold τ in the
[sealed quantization profile](../../bench/parity/reference/qwen3-asr-quant-profile.json).
The runner checks observed frame sizes, counts completed encoder groups, prefill
chunks and decode groups, and rejects `PROGRESS` after `ASR_ENCODER_OUTPUT`.
The production phase timeout is 120 seconds without progress,
not 120 seconds total. The stall check pauses only the worker this runner spawned
after its first completed prefill chunk; the long 9.5-minute case must complete
without pause. A separate one-token budget request uses a public fixture whose
first prediction is not a stop id and must return `decode_limit_reached`.

Encoder weights stay f16 on device, while activations and reductions through
the final projection are f32. The encoder observation reads that f32 output;
inserting it into the decoder's audio span rounds to f16.

`load.json` records post-LOAD RSS and NVIDIA device residency. `worker.stderr`
records actual driver allocation requirements for the resident weight arenas and
request arenas. `cases.jsonl` reports cosine, disagreements, progress and sampled
peaks; `--peak-check` extends the 9.5-minute full-list prompt to the 600-second
limit and reserves its full generation budget. Use `--resident-limit BYTES` and
`--peak-limit BYTES` to compare observed memory with the declared bounds. A sampled peak
is not an exhaustive driver trace; record it alongside arena sizes and any
platform-tool peak measurement used for certification. No measurement or parity
result is implied by a portable shader test.

## Where the time goes

Every graded row in `cases.jsonl` has a `timing` object: seconds for the encoder,
the prefill and the decoding, and `decode_windows`, the milliseconds per word piece
at up to three numbers of keys. The slope between the windows is the cost of
attention; what remains at zero keys is the cost of the projections and the driver.
The script takes this from the arrival of progress frames, so it also times a worker
from an older build or a release. If that worker prefills in chunks of another size
than this checkout, pass its size with `--prefill-chunk`.

For each request `worker.stderr` adds one line per phase with the time spent waiting
for the GPU, the number of submissions, and the longest one. On Windows the longest
submission must stay well below the two seconds after which the system resets the GPU.

## Reproduce the pinned derived lineage

With `CHECKPOINT` pointing at all the pinned original source files and a writable
temporary filesystem with room for both derived artifacts:

```sh
cargo build --locked --release --manifest-path bench/parity/Cargo.toml \
  --no-default-features --features q8-derive --bin q8-derive
SYNAPSE_ASR_CHECKPOINT="$CHECKPOINT" SYNAPSE_ASR_Q8_DERIVE="$DERIVE_BINARY" \
  cargo test --locked -p synapse-worker-vulkan --features vulkan --lib \
  asr_real_quantizer_reproduces_embedded_lineage_pin -- --ignored --nocapture
```

`DERIVE_BINARY` is the `q8-derive` executable from the preceding build. The test
derives into an empty cache, checks the prefixed checkpoint digest, and verifies
the result using the same pinned manifest, lineage and inventory checks as LOAD.
