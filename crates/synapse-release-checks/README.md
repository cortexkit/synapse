# Tag-job gates

These standard-library Python tools run on release runners without building any
code. `check.py validate` checks the checkout, the downloads' `.sha256` files, the
inventory and separate release gates, then runs the extracted Linux candidate's
`ck-synapse certify validate` over all hardware records. `smoke.py` runs on each
system and checks that the engine was built from the released commit, plus exact
refusal exits; `promote.py` rechecks the
sidecars after artifact transport and publishes the original archive bytes.

On macOS, `ck-synapse-darwin-arm64.zip` holds `Local AI Engine.app` and nothing
else at its root, with the program at `Contents/MacOS/ck-synapse` and notices at
`Contents/Resources/THIRD-PARTY-NOTICES.md`. `check.py extract` unpacks it, makes
the program executable and puts a relative `ck-synapse` symlink into the platform
folder pointing into the app, beside the extracted workers, as the installer does;
`smoke.py` starts that link and the workers beside it unchanged. Mac worker ZIPs
and all Linux and Windows ZIPs keep the bare program and root `THIRD-PARTY-NOTICES.md`.

Run fixtures with `python3 -m unittest discover -s crates/synapse-release-checks -v`.

The separate evidence formats are JSON objects with the following fields:

- Stress reports lie beside the records, at
  `docs/evidence/certification/<commit>/ane-direct-stress.json`. At least one is
  required while the catalog has Neural Engine lanes, and each must pass. A report
  uses the field names defined in
  `crates/synapse-worker-ane-direct/tests/fixtures/ane-direct-stress.schema.json`.
  Every request must complete: `completed_count == request_count`, with empty
  `request_errors` and `no_ane_resources.count == 0`. Both `reranker_pool_check`
  results (`finite` and `byte_identical_repeats`) must be `passed`. Residency
  maxima are `max_resident_per_model` (at most 4) and `max_resident_total` (at
  most 8); leased evictions and shape-not-admitted events must remain zero.
- Benchmark report, optional: a version doesn't need one, but one that is there must
  pass. `cells` contains exactly the row/model combinations derived
  from the checkout's `crates/synapse-module/src/catalog/models.json`, with `row_id`,
  `model`, `status`, `metrics`, `probe: {exit_code, stdout, stderr}` and a `cause`
  quoted verbatim from the probe for unavailable/unsupported cells. `embedding`
  entries carry `batch_size` and `request_path`; `inline_max_items` is recorded
  on the cell. Non-measured cells have null metrics. Competitor cells may repeat a
  combination. Hugging Face Text Embeddings Inference (TEI) may report hardware
  unavailable on AMD when its probe cannot run there, or measured on CUDA when
  its probe succeeds. These observations do not block release.

Hardware records may come from any commit; see
[backend certification](../../docs/backend-certification.md). The release's title
and text come from commons' `release-text` step, which stops the release while the
module's public docs page isn't online.

The CUDA boundary comes from `cuda_min_driver_api` in
`bench/parity/models.json`. Profiles for models declaring a CUDA backend must
agree, and each such model must have a CUDA record at exactly that driver
API, not merely a newer one. Qwen3-ASR is exempt, because its full run takes hours
and its code is built like that of the others. Removing a catalog backend removes its cells and
their evidence obligations.

Produce each declared cell with `ckdev-synapse-certify run --row <row> --model
<catalog_id> --assets <aggregate-dir> --checkout <root> --mirror <dir>`. The mirror
contains `<hf_repo>/resolve/<revision>/<file>` paths. The runner exercises catalog
download and first-request lane loading, then requires a passing self-check and
the catalog fingerprint throughout the fixture run. Only passed records ship.

The checkout must be the repository root and have a clean working tree. Tag the
commit that the candidate packages were built from. If that version comes with a
benchmark report, commit the report alone on top and tag that commit instead. The
candidate CLI validates numerical parity against reference outputs, admission and
placement on the Neural Engine; these scripts do not infer hardware success from
hosted no-GPU probes. A missing candidate release or any missing evidence is a
hard failure, including docs-only tags.
