# Worker build and test guidance

Work from the repository root and use `Cargo.lock` with `--locked`. Keep changes
package-scoped while iterating; run only one heavy native build at a time.
Rust 1.89 or newer is required. Apple Metal crates need the full Xcode toolchain;
Command Line Tools alone do not supply `metal`/`metallib`. Hardware tests need their
actual platform, pinned model files and any explicit opt-in described by the test.
A portable test pass or a skipped hardware case is not hardware certification.

## Source file sizes

- Don't grow a file listed as a size exception; put new code in a new module, split by area.
- Keep new hand-written source files under 5,000 lines.
- Keep large test suites out of the library crate.

## What to run for a change

While iterating, run only the filtered tests for the code you touched,
plus `cargo fmt --all --check` and Clippy for the touched crates, on the build
server (`runon: "linux,4c"`). For a bug fix, add one ordinary test that fails
without the fix, and show that once: revert only the fix, run that test, see it
fail. Do not write mutation rows, break proofs or deliberate-break controls
(edits that break production code on purpose to prove some test notices), and
do not repeat runs to prove stability. That filtered check is the whole worker
gate: the head integrates deliveries, and CI runs the full suites before
master.

## Standing pre-approvals

Routine verification repairs do not need a question or permission pause:

- Refresh path-dependent standalone lockfiles whenever their dependencies move.
  `scripts/check-path-deps.py` discovers standalone workspaces as well as the
  root; use its diagnostics to identify the affected lockfiles, regenerate only
  those files on a build server, and retain `--locked` in verification.
- Regenerate a pinned golden when the output differs only by the stated cause.
  Explain that cause and inspect the diff; unrelated output changes still need
  investigation rather than a blanket re-pin.
- Feature-list corrections and test-only seam fixes are pre-approved. Keep them
  scoped and verify the affected feature/test configuration.
- Submit build/test jobs to the build servers without asking. Never compile on
  the Mac: a person works on it. The macOS build servers have no Xcode, so they
  can't build the Metal and Neural Engine crates. CI's `macos-checks` job
  compiles and lints that code when a change lands. If you touched
  code that only macOS compiles, say in your report that it hasn't been
  compiled. If your task is mostly such code, ask the head how to check it
  before you start.

## Landing execution location

Run portable Cargo checks, Clippy, tests and Nextest on the Linux build server,
not on the Mac. With the agent shell use `runon: "linux,4c"`. From a shell use
`ck motor run --vcpus 4 --cwd "$PWD" -- COMMAND...`; it snapshots the current
checkout, including dirty source. Native Windows checks use the Windows build
server, not Linux GNU cross-compilation. macOS-only code is compiled by CI's
`macos-checks` job. Hardware execution still needs the hardware owner's arrangement and explicit opt-ins below.

A landing runs only guards that build nothing (`scripts/train-push.local.sh`). CI
then compiles and tests on Linux, Windows and macOS and stops at its first
failure. Nothing repeats CI's suites on the build servers.

The tests of the workflow layout need Python with PyYAML:

```sh
python3 -m unittest scripts.test_ci_parallel -v
```

## Portable module gates

These are the module's gate commands; pick the ones that cover what you touched
and filter the tests to it.

```sh
cargo --version
rustc --version
cargo build --locked --no-default-features -p synapse-worker-cuda -p synapse-worker-vulkan
cargo check --locked -p synapse-module --features test-support
cargo test --locked -p synapse-module --features test-support,e2e --lib --test it --test skeleton_e2e --test wire_contract
cargo fmt --all --check
bash scripts/public-banlist-check.sh
bash scripts/check-cortexkit-layout.sh
```

Feature-off GPU worker builds are required refusal fixtures for the module
library tests; they do not exercise GPU hardware.
`cargo fmt --all --check` is silent on success; record its version and exit status.

## Documentation, release and helper gates

```sh
cargo test --locked -p synapse-certify --lib --test records
cargo test --locked -p synapse-core --test dev_binary_guard --test child_process
cargo test --locked -p synapse-quant
python3 -m unittest discover -s crates/synapse-release-checks -v
python3 scripts/check-release-candidate.py --self-test
python3 -m unittest discover -s bench/harness -p test_release_matrix.py -v
bash bench/campaign/ane-direct-embed-harness.sh --self-test .
bash scripts/train-push.test.sh
```

Doc changes can affect include_str! and release inputs.
`bench/campaign/ane-direct-embed-pack.jsonc` selects excerpts by literal path and
line range, including the probe under `bench/campaign/ane-direct-probe/`. Update
those paths or ranges when the referenced text moves.
Keep every live reader's required files tracked. Public docs are
flat topic guides/contracts; canonical certification JSON remains at the paths
consumed by validators. Internal originals and operational records are ignored.

## Native and evidence boundaries

On macOS, verify `xcrun --find metal` before a Metal build. For direct-ANE hardware
work, arrange exclusive Neural Engine access with the hardware owner, preserve
the cross-process lane lock and unset a custom `TMPDIR`. Do not stop unrelated
processes to obtain hardware. Release
certification executes extracted candidate assets through same-filesystem hard
links under development names; never rebuild or copy the attested binaries.

Before committing, inspect the diff and run the filtered tests and formatting for
what you touched. Use
[development verification](../docs/development.md) and
[backend certification](../docs/backend-certification.md) for exact procedures.
