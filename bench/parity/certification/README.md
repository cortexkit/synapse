# Qwen3-ASR release certification

Run the entry point named for the machine/backend combination, from the clean
candidate-source checkout. Use Git Bash on Windows. A release needs one record per
engine (Metal, CUDA, Vulkan), and that record counts until the engine's code
changes; see [when hardware is needed again](../../../docs/backend-certification.md#when-hardware-is-needed-again).
MoltenVK can be run with the worker smoke test but never creates a release record.

```sh
bash bench/parity/certification/metal-m5.sh
# Or: cuda-linux-nvidia.sh, vulkan-linux-nvidia.sh, cuda-windows-nvidia.sh,
# vulkan-windows-nvidia.sh, vulkan-linux-amd.sh, vulkan-windows-amd.sh.
```

Set these absolute paths before running a cell:

| Environment variable | Contents |
| --- | --- |
| `SYNAPSE_CERTIFY_RUNNER` | Native `ckdev-synapse-certify` built from the same **clean** source commit as the candidate. |
| `SYNAPSE_CERTIFY_CHECKOUT` | Candidate-source checkout root. |
| `SYNAPSE_CERTIFY_ASSETS` | Root of the extracted candidate release assets, including workers and Windows runtime DLLs where applicable. Keep this on the same filesystem as the checkout for hard-linking. Do not copy or rebuild the executables being certified. |
| `SYNAPSE_CERTIFY_MIRROR` | Loopback mirror directory. This certification does not need a Parakeet checkpoint. |
| `SYNAPSE_ASR_CHECKPOINT` | All ten unmodified Qwen3-ASR checkpoint files at Hugging Face revision `7278e1e70fe206f11671096ffdd38061171dd6e5`. The candidate downloads them through loopback and derives/verifies the quantized artifacts itself. |
| `SYNAPSE_ASR_PUBLIC_TEACHER` | `q8/` from the [sealed windowed reference](../reference/QWEN3-ASR.md). |
| `SYNAPSE_ASR_TENSOR_MIRROR` | External FP32 tensor mirror root containing `qwen3-asr-1.7b/`. |
| `SYNAPSE_ASR_PUBLIC_AUDIO_CACHE` | Public reference cache root containing `audio/` with the original content-addressed corpus members. |
| `SYNAPSE_ASR_PYTHON` | Optional interpreter path. Use the pinned public reference environment ([requirements](../reference/requirements-qwen3-asr.txt)); default `python3`, or `python` on Windows. |

Use the native candidate prerequisites (including the CUDA toolkit/driver or
the Vulkan SDK and a physical adapter). Run with an otherwise idle GPU. The
runner enables `certify_observation` on the extracted candidate to access
the observations normally unavailable to callers. It uses the same hard-link
mechanism as other release lanes. The served pass uses normal media jobs
without requesting word timings, so Qwen3-ASR transcribes alone. The 185 cases
include one over-limit refusal. The separately forced pass feeds token prefixes
from the hash-verified Q8 CPU reference. Device bytes on workers are engine-owned allocations, not sampled
device-wide usage. Metal samples its device allocation counter during the
maximum-duration request, including at engine progress points. Host RSS is the current process's measurement at LOAD, before its
first request. The 600-second peak request renders a full 30-name serving list.

The runner writes `docs/evidence/certification/<source>/<row>/qwen3-asr-1.7b.json`
only after validation succeeds. It refuses to overwrite an existing record.
Scratch under `crates/synapse-certify-runner/.live/` can contain public WAVs and
transcripts and unapproved aggregate measurements; no per-clip output belongs
in the release record. `ck-synapse certify validate <checkout-root>` checks all
records together.
