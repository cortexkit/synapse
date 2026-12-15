# Complete and seal the frozen public run with an explicit ruling

**Final ruling:** use [Final private voice-set acceptance](#final-private-voice-set-acceptance)
for the final seal, after the [30-name public collection](#final-30-name-policy-and-three-acceptances).
The Greek-only command examples in
the earlier sections document the first ruling and are not sufficient for the
completed run's two additional accepted model limits. The common path, original
kit extraction and local private-check setup still apply.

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

## Final 30-name policy and three acceptances

On 15 December 2026, the model's operator and hardware owner, Ufuk, ruled:
**"Set the limit to 30 names and record both
results"**, audit reference `ask_f622dfd23c5a1695`. The final record carries
`bias_limit: 30` and **`bias_limit_unit: "names"`**. This is a ruling-derived
name-count limit, not a passing tier and not the earlier provisional token
budget. The frozen report's `provisional_bias_limit` remains **null**, and its
30-term tier remains **`passed: false`**.

The serving obligation is to keep the highest-ranked 30 names when a longer
list arrives and report **every dropped term**; this benchmark seal records the
obligation, not an already-implemented engine feature. No serving-engine or
media-wire implementation changes are made here. The current wire contract's
unsupported-bias behavior must be updated by its own implementation slice.

Both name-list results are accepted **known model limits**, not passes:

| Check | Q8 result | Full model (FP32) result | Acceptance |
|---|---|---|---|
| Greek, fp32-to-Q8 WER | 651 vs 637 edits / 2,386 words: +0.586756 points | fp32 baseline: 637 edits | `ask_dc0306d6cbb889b7` |
| 30-name trimmed vs whole list | false names 48 → 74 (+26); retained-name hits 260 → 256 / 316 | false names 49 → 76 (+27); hits 261 → 254 / 316 | known model limit, `ask_f622dfd23c5a1695` |
| Unrelated 30-name list, hard English (`control-30-2`, LibriSpeech test-other) | 145 → 161 edits / 3,002 words: +0.532978 points | 145 → 162 edits / 3,002 words: +0.566289 points | known model limit, `ask_f622dfd23c5a1695` |

The public source is
`~/Work/Projects/CortexKit-scratch/q8-gate-gcp/analysis/fp32_tier_check.py` and its
`fp32-vs-q8-tier.json`. These are public-data files in the operator's external
run-evidence directory, not repository files; request them from the run owner
when reproducing this record on another machine. The quoted decisions above
state the ruling substance; the ask identifiers are retained as audit labels,
not assumed to be public links. Collection and sealing recompute the FP32 comparison
using the **unchanged frozen quality and Rust WER code**, require that both Q8
and FP32 failure reports reproduce the analysis JSON exactly, and retain the
script/results SHA-256 values with the full-model numbers. The JSON is not
trusted as a replacement gate evaluation. An extra failure or unused exception
still refuses. Passing the name policy does not excuse a private failure.

After the complete run is copied locally, from the updated repository root:

```sh
REPO="$PWD"
LOCAL="$HOME/Work/Projects/CortexKit-scratch/q8-gate-gcp"
RUN="$LOCAL/run"
FROZEN="$LOCAL/frozen/quant-gate-kit"
OUT="$REPO/.cortexkit/internal-docs/investigations/quant-gate/gcp-final-30-names"
TOOL="$REPO/bench/parity/reference/qwen3_asr_quant_exception.py"
TOOL_COMMIT="$(git log -1 --format=%H -- bench/parity/reference/qwen3_asr_quant_exception.py)"
POLICY="$REPO/bench/parity/reference/qwen3-asr-accepted-name-policy.json"
EVIDENCE="$LOCAL/analysis/fp32-vs-q8-tier.json"
mkdir -p "$OUT"

# Native WER helper from the completed public analysis. No build is needed if
# this already exists, as it did for fp32_tier_check.py.
WER="$LOCAL/wer-target/release/qwen-asr-wer"
test -x "$WER"
python3 - "$OUT" "$POLICY" <<'PY'
import json, sys
from pathlib import Path
out, policy = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
greek = dict(gate="wer-delta", split="fleurs-el-test", arm="none", tier=None,
             ruling="ask_dc0306d6cbb889b7")
(out/"accepted-greek.json").write_text(json.dumps(greek)+"\n")
for name, limit in zip(("accepted-trimmed-list.json", "accepted-unrelated-list.json"),
                       policy["known_model_limits"]):
    (out/name).write_text(json.dumps(dict(limit, ruling=policy["ruling"]))+"\n")
PY

quant_accept() {
  python3 "$TOOL" --frozen-kit "$FROZEN" --tool-commit "$TOOL_COMMIT" \
    --accept-exception "$OUT/accepted-greek.json" \
    --accept-exception "$OUT/accepted-trimmed-list.json" \
    --accept-exception "$OUT/accepted-unrelated-list.json" \
    --model-limit-policy "$POLICY" --fp32-tier-evidence "$EVIDENCE" "$@"
}

quant_accept collect --run "$RUN" --wer-binary "$WER" \
  --output "$OUT/q8-public-bundle.tar.gz"
mkdir "$OUT/public"
tar -xzf "$OUT/q8-public-bundle.tar.gz" -C "$OUT/public"
GENERATED="$OUT/public/generated"
quant_accept verify-bundle --generated "$GENERATED"
```

The private manifest exists locally, but its contents were not read by the
worker. Run the unchanged checker in the operator's shell; only the aggregate
may be shared. The existing pinned local venv/public cache paths are:

```sh
PY="$LOCAL/private-venv/bin/python"
PRIVATE_MANIFEST="$LOCAL/private/manifest.json"
MODEL="$LOCAL/public-cache/model/qwen3-asr-1.7b"
ARTIFACTS="$(python3 -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); print(p/json.loads((p/"prepared.json").read_text())["artifacts"])' "$LOCAL/public-cache")"
PRIVATE_AGGREGATE="$OUT/private-aggregate.json"
"$PY" "$FROZEN/bench/parity/reference/run_qwen3_asr_private_quant.py" \
  --manifest "$PRIVATE_MANIFEST" --model "$MODEL" --artifacts "$ARTIFACTS" \
  >"$PRIVATE_AGGREGATE"
# Stop on a nonzero exit; do not seal with an error or failed aggregate.
```

After the private checker exits 0 (and not before), in that same shell:

```sh
quant_accept seal --generated "$GENERATED" --private-aggregate "$PRIVATE_AGGREGATE" \
  --wer-binary "$WER" --output "$OUT/sealed-profile.json"
```

For the one frozen sealer call only, an explicit, independently verified names
policy supplies **nonnumeric eligibility**, because the frozen predicate tests
only whether a provisional tier value is non-null. No value 30 is written into
a token-budget field. The adapter restores the original null-token-budget
report in the output, records `origin: "operator-ruling-not-a-passing-tier"`,
the 30-name policy and both known-model-limit comparisons, and leaves the
frozen private predicate in control. A below-90% private aggregate still
refuses. Wrapper restoration and original-report preservation remain mandatory.

The two focused tests (no inference) are:

```sh
PYTHONPATH=bench/parity/reference python3 -m unittest -v test_qwen3_asr_quant_exception
```

## Final private voice-set acceptance

The operator ran the private Q8 checker locally, then a full-precision control
using the same frozen scorer and decode (`QuantReference` without
`install_weights`). **Both scored 30/34 names over 20 clips, with zero false
names: 88.235294%**, below the unchanged 90% private threshold. On 15 December
2026, the model's operator and hardware owner, Ufuk, ruled: **"Accept 88% on
record and start the engine work"**, audit reference `ask_177a9793c64b88f9`.

This is the fourth explicit acceptance, classified `known_model_limit`, not a
passing private gate. The original aggregate remains `passed: false` in the
sealed output. The checked-in `qwen3-asr-accepted-private-exception.json` names
the exact integer counts (correct30, total34, clips20, false0), records the
operator's identical FP32 aggregate and pins the control script SHA-256:

`0a4283855cdc0b3a35c9f7028f4ef706558338399a962a4673bdfe1b4b24fa4b`.

The local control script is
`~/Work/Projects/CortexKit-scratch/q8-gate-gcp/analysis/private_fp32_control.py`.
It is **hashed only**, never executed by the sealer; the aggregate comes from
the operator's completed local run. No private manifest, name, recording or
transcript is embedded in the exception or seal. A changed Q8 count, changed
FP32 count, nonzero false-name count or mismatched script hash refuses. The
exception applies only to the seal; the already-collected three-exception
public bundle does not need recollection.

From the updated repository root, with the existing public bundle extracted:

```sh
REPO="$PWD"
LOCAL="$HOME/Work/Projects/CortexKit-scratch/q8-gate-gcp"
OUT="$REPO/.cortexkit/internal-docs/investigations/quant-gate/gcp-final-30-names"
TOOL="$REPO/bench/parity/reference/qwen3_asr_quant_exception.py"
TOOL_COMMIT="$(git log -1 --format=%H -- bench/parity/reference/qwen3_asr_quant_exception.py)"

python3 "$TOOL" \
  --frozen-kit "$LOCAL/frozen/quant-gate-kit" --tool-commit "$TOOL_COMMIT" \
  --accept-exception "$OUT/accepted-greek.json" \
  --accept-exception "$OUT/accepted-trimmed-list.json" \
  --accept-exception "$OUT/accepted-unrelated-list.json" \
  --accept-exception "$REPO/bench/parity/reference/qwen3-asr-accepted-private-exception.json" \
  --model-limit-policy "$REPO/bench/parity/reference/qwen3-asr-accepted-name-policy.json" \
  --fp32-tier-evidence "$LOCAL/analysis/fp32-vs-q8-tier.json" \
  --private-fp32-control-script "$LOCAL/analysis/private_fp32_control.py" \
  seal --generated "$OUT/public/generated" \
  --private-aggregate "$OUT/private-aggregate.json" \
  --wer-binary "$LOCAL/wer-target/release/qwen-asr-wer" \
  --output "$OUT/sealed-profile-four-acceptances.json"
```

The output must be new. No private inference is rerun. The frozen kit's own
identity check still requires the exact original fingerprint, all three public
failures are recomputed, and the original public/private reports stay visible.

The frozen private predicate itself is unchanged and evaluates the actual
30/34 aggregate first. The adapter may accept that refusal **only after a
second frozen `seal_profile` call, with all other inputs identical and an
in-memory passing private control, seals successfully**. That constructed
control is neither written nor reported. If the second call refuses anything
else, acceptance refuses. The real failed aggregate and the explicit
acceptance (including Q8/FP32 counts, script hash, classification and ruling)
are retained; the seal records how sole-private-refusal was established.

The additional focused test is:

```sh
PYTHONPATH=bench/parity/reference python3 -m unittest -v test_qwen3_asr_quant_exception.AcceptedException.test_exact_private_acceptance_requires_sole_refusal_and_rejects_changed_counts_or_false_names
```
