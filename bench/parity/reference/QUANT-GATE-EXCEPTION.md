# Complete and seal the frozen public run with an explicit ruling

The recorded Greek result is 651 Q8 edits versus 637 fp32 edits over 2,386
words: **+0.586756 WER points**, above the unchanged +0.5-point rule. Ufuk
ruled: "Accept the 8-bit model with the Greek result on record."
The audit reference is `ask_dc0306d6cbb889b7`. Acceptance is explicit input,
not a Greek special case in the numerical or quality gates.

`qwen3_asr_quant_exception.py` is a separate collector/verifier/sealer. The
original runner, gate, private checker and sealer remain byte-identical. Every
command loads the **separately extracted original kit** and recomputes its
identity with its own code, requiring exactly:

`97420935b5059a2a371ae60e0ac8dde26da4fd33f80c517576ac9b0fead5b952`

Adding files to the current checkout changes that checkout's kit identity; it
does not change the separately extracted original kit. Never put this new tool,
new tests, downloaded caches or updated source files into the frozen directory.
No allowlist or alternative identity calculation is used.

## Remaining steps

1. Finish the remaining public cases on the VM. Preserve all case archives,
   `plan.json`, historical failures and logs. A changed shard assignment is
   allowed; identity and entries must remain unchanged.
2. Copy the complete run to
   `~/Work/Projects/CortexKit-scratch/q8-gate-gcp/run/`. The exception-aware
   collector can run **on this Mac**, using that copied state and a native WER
   helper, so the VM does not need another collection or sealing job.
3. Before deleting the VM, copy its **public** model/derived files if the Mac
   does not already have them. Only the public weights move toward the Mac;
   private recordings, manifests and resulting transcripts never leave it.
4. Collect and verify the exception-aware public bundle locally.
5. Run the unchanged private checker locally on Ufuk's recordings; save only
   its aggregate JSON. A public exception cannot waive a failing private check.
6. Seal locally. The frozen sealer recomputes canonical WER and every aggregate;
   the adapter accepts exactly the explicitly named failures and nothing else.

Do not treat the partial copy as complete. Collection requires all **6,559**
verified case archives. An additional public failure or an exception that did
not actually occur refuses both collection and sealing.

## Prepare paths and extract the original kit on the Mac

Start in the updated repository root containing the new exception tool:

```sh
REPO="$PWD"
LOCAL="$HOME/Work/Projects/CortexKit-scratch/q8-gate-gcp"
RUN="$LOCAL/run"
FROZEN="$LOCAL/frozen/quant-gate-kit"
OUT="$REPO/.cortexkit/internal-docs/investigations/quant-gate/gcp-final"
TOOL="$REPO/bench/parity/reference/qwen3_asr_quant_exception.py"
TOOL_COMMIT="$(git log -1 --format=%H -- bench/parity/reference/qwen3_asr_quant_exception.py)"
mkdir -p "$LOCAL/frozen" "$OUT"

# Use the ORIGINAL uploaded archive, not a newly packed checkout.
KIT="$REPO/.cortexkit/internal-docs/investigations/quant-gate/full-run-kit.tar.gz"
shasum -a 256 "$KIT"
# Must be c4ab08b3a5cb94b6c961094bc8a039abfdb7a779092611aaec321303cf39db99.
# Extract into a new/empty frozen destination, never over a modified tree.
test ! -e "$FROZEN"
tar -xzf "$KIT" -C "$LOCAL/frozen"

# This native helper is built by the operator on the Mac, not on the VM.
cargo build --locked --release --manifest-path bench/parity/Cargo.toml --bin qwen-asr-wer
WER="${CARGO_TARGET_DIR:-$REPO/bench/parity/target}/release/qwen-asr-wer"

cat >"$OUT/accepted-greek.json" <<'JSON'
{
  "gate": "wer-delta",
  "split": "fleurs-el-test",
  "arm": "none",
  "tier": null,
  "ruling": "ask_dc0306d6cbb889b7"
}
JSON
```

If the original archive is stored elsewhere, set `KIT` to that archive with the
same SHA-256. If the frozen directory was already extracted and verified, skip
the extraction block rather than writing into it again.

## VM-to-Mac copy, before shutting down the VM

The VM's SSH destination and actual work directory are operator-specific. Set
`VM` and `VM_WORK` to those existing values; do not infer them from the old
vast.ai cache path in a copied plan. After all shard workers finish:

```sh
: "${VM:?Set the current GCP SSH destination}"
: "${VM_WORK:?Set the VM directory containing run/ and cache/}"
mkdir -p "$RUN" "$LOCAL/public-cache"
rsync -a "$VM:$VM_WORK/run/" "$RUN/"

# Skip these if identical public model/derived files are already on this Mac.
rsync -a "$VM:$VM_WORK/cache/model/" "$LOCAL/public-cache/model/"
rsync -a "$VM:$VM_WORK/cache/quant-derived/" "$LOCAL/public-cache/quant-derived/"
rsync -a "$VM:$VM_WORK/cache/prepared.json" "$LOCAL/public-cache/prepared.json"
```

No new tool needs uploading to the VM with this local-collection sequence. If
collection is instead run on the VM, copy only the new tool **outside** its
frozen kit, supply `--tool-commit "$TOOL_COMMIT"`, and use the same commands with
that VM's run/kit/native-helper paths. Without Git metadata, the tool records
the supplied source-commit reference as operator-supplied alongside its actual
file SHA-256. In a checkout, it verifies the source bytes against the named Git
blob. The local seal always records its own commit/hash as well.

## Collect and verify the public bundle on the Mac

Run only after confirming that the local run copy is complete:

```sh
python3 "$TOOL" --frozen-kit "$FROZEN" --tool-commit "$TOOL_COMMIT" \
  --accept-exception "$OUT/accepted-greek.json" collect \
  --run "$RUN" --wer-binary "$WER" --output "$OUT/q8-public-bundle.tar.gz"

# Keep the printed SHA-256/byte count with the run record.
mkdir "$OUT/public"
tar -xzf "$OUT/q8-public-bundle.tar.gz" -C "$OUT/public"
GENERATED="$OUT/public/generated"
python3 "$TOOL" --frozen-kit "$FROZEN" --tool-commit "$TOOL_COMMIT" \
  --accept-exception "$OUT/accepted-greek.json" verify-bundle --generated "$GENERATED"
```

Collection validates the frozen identity and exact plan entries, then uses the
frozen runner's archive reader and public aggregate evaluator. It does not
trust a set-aside failure record as a substitute for recomputation. The bundle
contains only teacher/profile JSON, the original public failure report, plan
and hashes/provenance; no raw tensors, public weights/audio or private data.
The original 3 GiB transport bound still applies. Collection never admits
engines, even when the named public exception matches.

## Local private aggregate, unchanged checker

Set `PRIVATE_MANIFEST` to the existing local manifest for Ufuk's recordings;
its rows contain relative audio paths, expected names, terms and reference
text as documented in `QUANT-GATE.md`. Do not copy it to the VM. Install/reuse
the pinned local CPU environment, then invoke the **frozen** unchanged checker:

```sh
: "${PRIVATE_MANIFEST:?Set the manifest path on this Mac only}"
python3 -m venv "$LOCAL/private-venv"
PY="$LOCAL/private-venv/bin/python"
"$PY" -m pip install -r "$FROZEN/bench/parity/reference/requirements-qwen3-asr.txt"
# On macOS, the pinned PyPI Torch wheel is CPU-only; do not use a CUDA wheel.
MODEL="$LOCAL/public-cache/model/qwen3-asr-1.7b"
ARTIFACTS="$(python3 -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p/json.loads((p/"prepared.json").read_text())["artifacts"])' "$LOCAL/public-cache")"
PRIVATE_AGGREGATE="$OUT/private-aggregate.json"
"$PY" "$FROZEN/bench/parity/reference/run_qwen3_asr_private_quant.py" \
  --manifest "$PRIVATE_MANIFEST" --model "$MODEL" --artifacts "$ARTIFACTS" \
  >"$PRIVATE_AGGREGATE"
```

Use the operator's existing pinned environment/public-cache paths instead if
already prepared. The checker performs no download, suppresses diagnostics
containing private details and prints aggregate counts only. Stop if it exits
nonzero; do not treat an error JSON as a passing aggregate.

## Seal locally with the exact exception

```sh
python3 "$TOOL" --frozen-kit "$FROZEN" --tool-commit "$TOOL_COMMIT" \
  --accept-exception "$OUT/accepted-greek.json" seal \
  --generated "$GENERATED" --private-aggregate "$PRIVATE_AGGREGATE" \
  --wer-binary "$WER" --output "$OUT/sealed-profile.json"
```

Each accepted-exception input contains exactly `gate`, `split`, `arm`, `tier`
and a nonempty `ruling`. Repeat the flag only for separately approved
exceptions. Duplicate names refuse. The recomputed failure multiset must
exactly match those names: extra failures and unused names refuse. The
original +0.5 WER rule is never changed, and neither Greek nor the ruling is
hard-coded into the tool.

For one frozen `seal_profile` call, the adapter first calls each untouched
calibration/quality function and saves its exact report, then flips **only**
`accepted` if every failure in that report is named. Both wrappers are always
restored in `finally`. The frozen sealer still decides private validity and
provisional list-limit eligibility; failure there refuses. Afterward the
original unflipped reports are restored in the output, beside accepted
exceptions with their full measured numbers and ruling references. The sealed
record includes the exact frozen-kit identity plus the separate exception
tool's source commit and SHA-256, so evaluation code and acceptance tooling are
distinct and auditable.

The sole portable regression test is:

```sh
PYTHONPATH=bench/parity/reference python3 -m unittest -v test_qwen3_asr_quant_exception.AcceptedException.test_exact_exception_seals_but_extra_unused_or_private_failure_refuses
```
