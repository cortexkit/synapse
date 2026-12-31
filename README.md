# Local AI Engine (Synapse)

> [!WARNING]
> **Alpha.** The Local AI Engine is part of the CortexKit alpha, which is open to
> everybody. It works, but expect rough edges and changes between versions.

The Local AI Engine is the part of [CortexKit](https://cortexkit.io) that runs AI
models on your own computer's GPU, with Metal, CUDA or Vulkan on macOS, Linux and
Windows. It turns text into vectors and ranks passages, so that other modules can
search by meaning, and it transcribes recordings. Your texts and recordings don't
leave the computer for that. A model is downloaded only when you ask for it, and
without a supported GPU the engine says so instead of falling back to the CPU.

CortexKit installs it for you: run `ck setup`, or `ck upgrade` if you already have
CortexKit. [What it does and how to use it](https://docs.cortexkit.io/synapse/) is on
the docs site; the rest of this page is for people who work on the code.

In the code, the engine is the `synapse` module of the CortexKit service, and its
program is `ck-synapse`. Engines run inside it or in supervised worker processes.
Modules that need a hosted model call its provider themselves.

## Workspace crates

Production and supporting workspace members live under `crates/`. A worker's
presence in source does not imply that a release ships it; the catalog and release
matrix determine supported backends and published assets.

| Member under `crates/` | Responsibility |
|---|---|
| `synapse-build-stamp` | Shared clean/dirty Git build provenance. |
| `synapse-core` | Protocol, errors, fingerprints, tokenizer, cache and scheduler types. |
| `synapse-speech` | Portable WAV validation, resampling, Parakeet log-mel frontend, TDT greedy decoding and word timing. |
| `synapse-native-probe` | Safe native platform-profile probes. |
| `synapse-certify` | Schema-3 certification records, self-checks and offline validation. |
| `synapse-certify-runner` | Non-shipped hardware evidence producer with isolated run state. |
| `synapse-engine-owned` | Owned Metal embedding, reranking and transcription. |
| `synapse-engine-cuda` | Owned CUDA engine and hardware-floor checks. |
| `synapse-engine-cpu` | Embedding of one small model on the processor, in plain Rust. |
| `synapse-module` | Management operations, model cache and durable-job orchestration; `ck-synapse`. |
| `synapse-quant` | Deterministic Q8 artifact conversion and verification. |
| `synapse-store` | SQLite persistence, migrations, durable jobs, certification and event-outbox rows. |
| `synapse-worker-host` | Supervised worker processes, transcription exchange and ANE residency. |
| `synapse-opctl` | Command tree and client for `ck synapse`. |
| `synapse-worker-llama` | Supervised GGUF worker. |
| `synapse-llama-log` | Keeps llama.cpp's log to warnings and errors. |
| `synapse-worker-ane-direct` | Direct Neural Engine compilation, admission and inference worker. |
| `synapse-worker-cuda` | Owned CUDA worker. |
| `synapse-worker-vulkan` | Owned Vulkan embedding/reranking worker. |

## Manage local models

With the engine running, use `ck synapse` on Linux, macOS, or Windows:

```sh
ck synapse models list
ck synapse models download CATALOG_ID
ck synapse models remove CATALOG_ID
```

`models list` shows the registered model lanes and their states. Use a catalog
ID, not a lane ID, with `download` and `remove`. Synapse downloads models only
on request. `download` shows progress and reports the installed lanes on
success, including when the model was already installed. Ctrl-C stops watching
without cancelling the download. Rerun the same command against the same daemon
to resume watching. Use `--json` to get only the final reply on standard output.

`remove` uninstalls the catalog model and reports the bytes freed. Synapse
refuses removal while the model is in use.

## Build and test

Use the committed `Cargo.lock`. The workspace requires Rust 1.89 or newer and
native tools appropriate to the selected package. Apple Metal builds need full
Xcode, not only Command Line Tools; verify `xcrun --find metal` on macOS.

From the repository root:

```sh
cargo build --locked -p synapse-module
cargo build --locked --no-default-features -p synapse-worker-cuda -p synapse-worker-vulkan
cargo check --locked -p synapse-module --features test-support
cargo test --locked -p synapse-module --features test-support,e2e --lib --test it --test skeleton_e2e --test wire_contract
cargo test --locked -p synapse-certify --lib --test records
cargo fmt --all --check
bash scripts/public-banlist-check.sh
bash scripts/check-cortexkit-layout.sh
```

The feature-off GPU workers above are test fixtures, not GPU certification.
Hardware and checkpoint-dependent tests are separate from portable tests; a skip
is not a hardware pass. See [development verification](docs/development.md) and
[backend certification](docs/backend-certification.md) for those boundaries.

## Documentation

- [Installation support check](docs/installation.md) for macOS, Linux, and Windows.
- [Architecture](docs/architecture.md) and [configuration](docs/configuration.md).
- [Wire contract](docs/wire-contract-v1.md) and [worker protocol](docs/worker-protocol.md).
- [Direct ANE serving](docs/ane-serving.md).
- [Reference generation](docs/reference-generation.md) and [token identity](docs/catalog-token-identity.md).
- [Contributing](CONTRIBUTING.md), [security reporting](SECURITY.md), and [third-party notices](THIRD-PARTY-NOTICES.md).

`ARCHITECTURE.md` and `STRUCTURE.md` remain root code/session maps. Public
certification artifacts are tracked because release tooling reads them; internal
research and operational records are not part of the public documentation set.
