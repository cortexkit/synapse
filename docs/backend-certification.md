# Backend certification

Certification compares an engine's results on real hardware with the original
model's. Each engine is tested once per hardware row, and the result counts for
every later release until that engine's code changes. A worker build or hosted
protocol smoke is not a numerical hardware certification. Source records and
offline validation live in `synapse-certify`; the non-shipped
`ckdev-synapse-certify` runner produces hardware evidence using an isolated
daemon and extracted release-candidate assets.

## When hardware is needed again

The catalog pins a fingerprint per lane. It covers the model, its quantization,
the engine and the engine's revision, so it changes when the code that computes
results changes. A record counts while its fingerprint equals the catalog's.

- **New or changed engine code:** raise the engine's revision, and test each
  hardware row of that engine once more before the next release.
- **Faster engine code with the same results:** compare the old and the new code's
  output on a real card, for each model and for short and long texts. If every bit
  is the same, the revision stays and the existing records count.
- **Everything else** (packaging, settings, memory handling, a dependency): the
  existing records count. Instead, install the final packages on the computers at
  hand and send each model one request. Its first load runs the self-check
  against reference results, and `ck synapse models list` shows the outcome.
- **The speech model with name lists** (`qwen3-asr-1.7b`) takes hours for its full
  test. One row per engine proves it. The other rows of that engine need only the
  short comparison: a handful of recordings, including one of 9.5 minutes with a
  name list. It has passed for CUDA on Windows with NVIDIA, and for Vulkan on
  Windows with NVIDIA and on Linux and Windows with AMD (22 December 2026).

## 1. Prepare a matching candidate and runner

The `release-candidate` workflow uploads `release-manifest.json` last, once all
builds have passed and the pinned checkpoints still convert to the same packages.
A draft without that file can't be released.

Obtain the immutable release-candidate assets and extract their platform archives
under one aggregate root, using their published digests. Work from the exact
candidate source commit in a clean checkout; do not rebuild the extracted assets.
Build only the runner:

```sh
cargo build --release --locked -p synapse-certify-runner
```

Keep assets and scratch state on one filesystem: execution uses development-named
hard links, and a cross-filesystem copy would no longer execute the attested file.
Only the engine on macOS runs through a symlink, because it belongs to an app.
The candidate's `certify source` stamp must match the runner's clean source.
A candidate from a dirty tree or without git has no stamp and is refused.

Checks: `dirty_source_is_refused` in `crates/synapse-certify/src/command.rs`, and
`executed_digest_is_extracted_file_not_zip_sidecar` in
`crates/synapse-certify/tests/records.rs`. These check source binding and execution
of the exact extracted bytes, rather than a rebuilt or copied candidate.

## 2. Produce a hardware record

Set `ROW` to a hardware row declared by `ROW_BACKENDS` in `synapse-certify`
(for example `metal-m5` or `vulkan-windows-amd`), and `MODEL` to the catalog ID
reported by `models.catalog`. `ASSETS` is the aggregate directory containing
extracted platform archives. `MODEL_MIRROR` is a local directory containing the
checkpoint files at the catalog's pinned revisions and digests, laid out as
`<hf_repo>/resolve/<revision>/<file>`. Supply these inputs explicitly:

```sh
: "${ROW:?set the declared hardware row}"
: "${MODEL:?set the catalog model ID}"
: "${ASSETS:?set the aggregate extracted candidate root}"
: "${MODEL_MIRROR:?set the directory containing pinned model files}"
target/release/ckdev-synapse-certify run \
  --row "$ROW" --model "$MODEL" --assets "$ASSETS" \
  --checkout "$PWD" --mirror "$MODEL_MIRROR"
```

To try the same packages in ordinary use, with downloads, background checks and long
recordings, start them beside the installed ones. This writes no evidence:

```sh
target/release/ckdev-synapse-certify serve \
  --row "$ROW" --assets "$ASSETS" --scratch "$SCRATCH"
```

It prints the connection file for `subc_call --subc`, answers each line
`{"method", "params"}` on its standard input with one line, and stops when that
input is closed. Models are downloaded from the public server into `$SCRATCH`, and
a second start on that folder is a restart with the models still there.

Use the row's supported hardware and required native toolchain. For ANE, obtain an
exclusive slot and unset a custom `TMPDIR`; never bypass another process's lock.
The mirror layout is `<hf_repo>/resolve/<revision>/<file>`. The runner downloads
through the candidate's catalog surface, waits for committed installation, and
requires its self-check and fingerprint before grading the original fixtures.
Release certification runs on reference hardware. On user devices, catalog
lanes and profile preloads run quiet self-checks using digest-checked reference fixtures;
no manual probe is needed after an OS update.
Failed parity, admission, hardware or placement gates must not write a passing
record. Non-Apple collection uses `SYNAPSE_CERTIFY_INSTANCE_ID` as private run
metadata. Preserve an unredacted original privately and remove `machine.instance_id`
from the public record before publication. Machine UUIDs remain domain-separated
SHA-256 digests; local paths and operator identifiers are not public evidence.

For ANE, every admitted transformer-layer executable must appear in its placement
inventory, and inventory count must agree with independently observed admissions.
An omitted inventory cannot be treated as complete placement evidence.
Checks: `producer_refuses_each_failed_gate_without_writing`,
`serialized_inventory_omission_fails_placement_gate`, and
`records_with_a_raw_hardware_uuid_or_no_digest_are_refused`.

## 3. Validate the canonical evidence tree

Records belong at `docs/evidence/certification/<source>/<row>/<model>.json`, where
`<source>` is the commit they were measured at. Validation reads every commit's
folder and requires a passing record with today's fingerprint for each declared
cell. It checks the reference results against the digests compiled into the
program, so an edited fixture or fixture index in the checkout is refused, and it
checks the admission and placement claims. Records of retired lanes, of
earlier engine code and of schema 2 stay as history and count for nothing. The
runner has checked the digests of the executed programs before it wrote the
record; validation doesn't repeat that, because a later package has other digests.

For `bekko-embedding-a25m` and `mmbert-reranker-base`, one hardware row per engine
(Metal, CUDA and Vulkan) is enough. They run the same ModernBERT code as the two GTE
models, which have a result on every row.

For Qwen3-ASR, one hardware row per engine (Metal, CUDA and Vulkan) is enough.
The previous Qwen3-ASR records tested encoder attention across the entire
recording, not within the model's eight-second windows. They stay as history.
Release validation asks for one result for each current Qwen3-ASR engine revision;
existing evidence for other models is unchanged. See the [Qwen3-ASR runner](../bench/parity/certification/README.md).

Use a same-filesystem development link to the candidate executable:

```sh
: "${OS_ARCH:?set the platform directory under ASSETS}"
scratch=$(mktemp -d "$ASSETS/.validate.XXXXXX")
ln "$ASSETS/$OS_ARCH/ck-synapse" "$scratch/ckdev-synapse"
"$scratch/ckdev-synapse" certify source
"$scratch/ckdev-synapse" certify validate "$PWD"
rm "$scratch/ckdev-synapse"
rmdir "$scratch"
```

Checks: `canonical_checkout_round_trip_and_unknown_fields_rejected`,
`shipped_validate_entry_point_accepts_a_complete_synthetic_matrix`,
`a_result_counts_at_later_commits_until_the_engine_changes`,
`validator_matrix_refuses_missing_declared_cell`,
`records_of_a_retired_lane_are_passed_over`, and
`records_of_an_earlier_schema_are_history_not_evidence`.

## 4. Verify release evidence and reverse safely

Portable validator fixtures:

```sh
cargo test --locked -p synapse-certify --lib --test records
python3 -m unittest discover -s crates/synapse-release-checks -v
python3 scripts/check-release-candidate.py --self-test
python3 -m unittest discover -s bench/harness -p test_release_matrix.py -v
```

The tag gate also checks stress evidence, a benchmark report if there is one, the
artifact inventory, and which packages the tag publishes: those of the last commit that
changed anything but `docs/evidence/`. So commit the results on top of the commit whose
packages you tested, and tag that.
`test_source_is_the_last_commit_that_changes_more_than_evidence`,
`test_raw_hardware_uuid_refused` and
`test_every_stress_report_must_pass_and_one_is_required` prove these refusals.
Synthetic fixtures prove validator decisions, not a real device's parity.

To reverse an unpublished evidence attempt, remove only that attempt's records,
links and scratch state. Never relabel old evidence, keep an engine's revision
after changing its code, or lower a tolerance to make a release pass. Keep unredacted operational run records privately.
