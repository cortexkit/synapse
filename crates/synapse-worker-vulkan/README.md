# Owned Vulkan worker

`ck-synapse-worker-vulkan` serves the embedding, reranking and Parakeet transcription profiles over
worker protocol v4. The default build needs neither a Vulkan SDK nor a loader;
HELLO and PING do not attempt loader discovery.

Transcription uses GPU subsampling, the full Conformer encoder and encoder
projection, then the shared speech crate's greedy loop over a worker-local
host predictor/joint. Parakeet uses only F32 weights and fp32 arithmetic; the
strict reference gates are unchanged. Its LOAD revision is separate from the existing kernel
binding. See [the transcription hardware kit](scripts/transcribe-certify.md)
for required numerical/observation/progress checks and the explicit MoltenVK
diagnostic. The profile's 600-second target and allocation floors are not
hardware certification until the complete native runs pass.

The f32 host decoder selects AVX (x86_64), NEON (aarch64), or a scalar GEMV
once at load. The four LSTM gates stay contiguous; only the f32 reduction order
changes. Encoder linears use a dedicated 32×32×64 shared-memory GEMM with 4×4
register outputs per thread, leaving other speech ops free of that shared-memory
reservation. Speech dispatches retain immutable descriptor sets and submit at
subsampling-tile/layer/projection boundaries, bounded to 128 dispatches. Inputs
whose padded frame count exceeds 1024 instead submit each dispatch separately
to avoid combining long-running GPU work near the Windows GPU timeout. Layer
progress is emitted only after its work has completed.
The encoder's supported padded frame-count buckets, manifest digest, speech
decode rule and embedding/reranking shader-set hash are unchanged. The new
speech revision still requires full hardware certification. Its catalog entry
must then be regenerated to bind the certified model/profile to the new kernel
revision.

Enable the GPU build with Vulkan SDK **1.4.357.0**, setting `VULKAN_SDK` to its
platform directory (containing `bin/glslc`, or `Bin/glslc.exe` on Windows):

```sh
cargo build -p synapse-worker-vulkan --features vulkan
ck-synapse-worker-vulkan --version
ck-synapse-worker-vulkan --probe-floor
ck-synapse-worker-vulkan --probe-floor --model qwen3-embedding-0.6b
```

`--probe-floor` names one GPU for the whole computer and, under `models`, the GPU
that each model would load on, with that model's needs.

The build checks the SDK path and compiler version. All owned shaders use
`-O` and a fixed target environment: Vulkan 1.2 for plain and attention kernels,
Vulkan 1.3 for cooperative matrices; speech uses Vulkan 1.2. Embedded SPIR-V is checked for source/debug
instructions. The kernel revision hashes the plain, cooperative and attention
binaries in that order;
the feature-disabled worker hashes an empty shader set. The manifest binding
hashes its embedded canonical JSON, not the pretty-printed source file.

LOAD takes `runtime_config.profile`, `runtime_config.operation` and the pinned
converted-package digest. Its artifact is a canonical safetensors file, or a
directory containing `model.safetensors`; no `config.json` is consulted. Profile,
operation and claimed digest checks precede device discovery. Device admission
precedes artifact opening; required head keys are checked from the header before
reading tensor data. A replacement LOAD releases the previous model arena first.

All transformer and readout stages run in owned GLSL. ModernBERT uses LayerNorm,
global/local RoPE and GEGLU; Qwen3 uses RMSNorm, per-head Q/K normalization,
causal grouped-query attention and SwiGLU. Attention has its own pipeline: a
workgroup owns a tile of query positions for one head, stages each key/value
tile in shared memory once for all of them and keeps an online softmax, so no
sequence-squared buffer exists. Keeping it out of the plain shader keeps its
24 KiB of shared memory from lowering every other kernel's occupancy. GTE rerank returns the classifier sigmoid; Qwen3 reads
only the manifest's yes/no rows. No request is truncated or given extra tokens.

One device-local arena contains the weights, reusable activations and results.
The shared floor function rounds each slice to 256 bytes. The worker processes
one sequence per sub-batch, retaining the original request's batch-longest
right-padding, and reuses that arena across all 256 sequences. Host transfers
use mapped coherent arena memory when available, otherwise non-device-local
staging memory. A JSON load report on stderr records the requested arena size,
driver `VkMemoryRequirements.size`, allocation count and selected heap. Driver
allocation padding is visible in that report rather than hidden in payload
accounting.

Cooperative GEMM requires API 1.3, `VK_KHR_cooperative_matrix`, its enabled feature,
the Vulkan memory-model feature and the supported subgroup 16×16×16
f16-input/f32-accumulator shape. Other devices
and other projection shapes use the plain kernel. Neither kernel is a wrapper
around another inference runtime.

Hosted protocol/floor tests need no GPU. Model-output parity, performance and
physical-allocation evidence still require certification on AMD/NVIDIA hardware;
a successful hosted smoke test is not evidence of model-output parity.

## Development-only GPU parity

`moltenvk-diagnostic` is non-default and exposes an explicit macOS-only test
constructor, not a production LOAD/probe override. It opens the SDK's real dylib,
enables portability enumeration/subset and uses the plain shader on Apple GPUs.
Default and `vulkan` builds cannot import that constructor (compile-fail doctest).

After verifying and converting the manifest-pinned checkpoints with
`bench/parity`'s `parity-manifest convert` command, run:

```sh
export VULKAN_SDK="$PWD/target/vulkan-sdk/1.4.357.0/macOS"
VK_ICD_FILENAMES="$VULKAN_SDK/share/vulkan/icd.d/MoltenVK_icd.json" \
SYNAPSE_MOLTENVK_LOADER="$VULKAN_SDK/lib/libvulkan.1.dylib" \
SYNAPSE_VULKAN_TEST_PACKAGES="$PWD/target/gpu-parity/packages" \
cargo test -p synapse-worker-vulkan --features moltenvk-diagnostic \
  --test gpu_parity -- --ignored --nocapture
```

The ignored test executes the production Engine and shaders against CPU-fp32
fixtures, including 129/200-token rows, batch-longest padding and a ten-candidate
pool, then runs the remaining 127-513-token boundary rows and the 8192-token row
one per request. Setting `SYNAPSE_VULKAN_PARITY_OUTPUTS=<file>` also writes every
output vector, so two kernel revisions can be compared element by element.
It requires cosine >= 0.999, unit norm within 1e-3, fp16 score error <= 0.02,
gap-gated top-10 order and Kendall tau >= 0.99. Package directories must not
contain config.json. AMD/NVIDIA release certification remains separate.

Measured on MoltenVK plain compute (API 1.3; float16, 16-bit storage and subgroup
arithmetic supported; cooperative matrices unavailable):

```text
GPU_PARITY gte-modernbert-base min_cosine=0.999997855 rows=11 padded_width=200
GPU_PARITY gte-modernbert-base long-8192 tokens=8192 cosine=0.999999949
GPU_PARITY gte-reranker-modernbert-base max_score_error=0.001288861 min_kendall_tau=1.000000000 rows=19
GPU_PARITY gte-reranker-modernbert-base long-8192 tokens=8192 score_error=0.000060856
GPU_PARITY qwen3-embedding-0.6b min_cosine=0.999999755 rows=11 padded_width=200
GPU_PARITY qwen3-embedding-0.6b long-8192 tokens=8192 cosine=0.999999884
GPU_PARITY qwen3-reranker-0.6b max_score_error=0.000005623 min_kendall_tau=1.000000000 rows=19
GPU_PARITY qwen3-reranker-0.6b long-8192 tokens=8192 score_error=0.000013232
```

The attention kernel shares tiled key/value loads across queries and preserves
causal and local-window masking. Kernel changes must pass the independent
fixture parity checks; a successful shader build alone is not numerical proof.

As a hardware regression control, disabling the shader's local-attention window
lowered the GTE embedding minimum cosine to `0.952105393` (`0.952105542` with the
tiled attention kernel); the named GPU parity test failed against the `0.999`
gate. Ignoring the causal mask lowered the Qwen3 embedding minimum cosine to
`0.100344844`. The shader was restored before subsequent
verification. This exercises the math itself, not merely its SPIR-V digest.

Linux `x86_64-unknown-linux-gnu` all-target Clippy passes with `-D warnings` for
both default and `vulkan` feature sets. The diagnostic-API compile-fail doctest
also has a regression control: removing its non-default feature gate lets the
import compile and makes the doctest fail; restoring the gate makes it pass.
