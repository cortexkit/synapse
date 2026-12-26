# Generate the windowed public Qwen3-ASR reference

Use the reviewed generation checkout on one dedicated x86-64 Linux host with Python 3.11–3.13,
Rust 1.89 or newer, and access to Hugging Face, PyPI, PyTorch's CPU wheel index
and Cargo dependencies. All reference computations use the CPU even on a host
with an accelerator.

```sh
bash bench/parity/reference/setup_qwen3_asr_windows.sh "$PWD/qwen-windowed-work"
bash bench/parity/reference/run_qwen3_asr_windows.sh "$PWD/qwen-windowed-work" 8
```

Setup downloads and verifies public audio and the pinned model, installs a CPU
Python environment, and derives the Q8 weights with the repository's Rust
quantizer. The second command takes the number of simultaneous single-threaded
processes; FP32 and Q8 use separate pools so a process need not hold both models.
Choose a process count based on available RAM as well as cores: each process has
its own model and SDPA on the longest recordings needs extra memory. If the
host runs out of memory, decrease the process count.

Resume on the same host by repeating the second command with the same work
directory. A completed case has an atomically published file; both tensor content
and trace lineage are checked before it is skipped. Longest unfinished recordings
are assigned first for each teacher. The last check prints `complete`, or lists
each missing or invalid receipt. The completion record does not certify any GPU.

Copy back **only `qwen-windowed-work/result/`**, including `external/`, the
per-case traces and timings, `corpus.json`, `run.json`, `short-window-proof.json`
and `complete.json`. The environment, audio cache, Rust build and weights are not
part of the transfer. Reused FP32 traces stay in the checkout. The single-window
proof compares a regenerated trace to the historical trace; if the host yields
different historical bytes, it records that fact and verifies equality between
the patched and original single-window paths on this host.

## Stage a seal for review

Run the sealer with the returned folder in `RESULT` and a new staging folder in
`STAGE`. Error counts use the same Rust scorer as the release runner. Only the
text request and its report need to go to and from the Linux build host:

```sh
python3 bench/parity/reference/seal_qwen3_asr_windows.py --result "$RESULT" --output "$STAGE" --error-input "$SCORING/request.json"
cargo run --locked --manifest-path bench/parity/Cargo.toml --no-default-features --bin qwen-asr-wer < "$SCORING/request.json" > "$SCORING/report.json"
python3 bench/parity/reference/seal_qwen3_asr_windows.py --result "$RESULT" --output "$STAGE" --error-report "$SCORING/report.json"
```

The sealer checks campaign identity, exact case coverage, copied trace seals,
new tensor bytes and the Q8-to-FP32 links before staging the index, corpus,
profile and traces. Merge the returned `external/qwen3-asr-1.7b/` into the FP32
tensor mirror without dropping the historical short tensors. The `q8/` directory
is the public teacher input to the certification runner. Neither directory is
committed to Git.
