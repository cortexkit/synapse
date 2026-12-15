# Campaign harnesses

## ANE direct-API embedding campaign

[`ane-direct-embed-harness.sh`](ane-direct-embed-harness.sh) builds the standalone
[`ane-direct-probe`](ane-direct-probe/) against `crates/synapse-worker-ane-direct/vendor/ane`, the binding shared
with the direct-ANE worker. The staged workspace needs no external clone or
`SYNAPSE_CAMPAIGN_ANE_BINDING` setting; the binding's `VENDORED.md` records its
license and provenance.

The objective is aggregate active-token throughput at sequence 512; sequences
1024 and 2048 are reported controls. Each row must meet the minimum cosine gate
of 0.999 against the protected in-process fp32 reference and repeat byte-identically.
Aggregate throughput weights rows by their active tokens rather than taking a
median of per-row rates. The controller reconciles reported correctness, row
identity and token accounting before accepting a speed value.

The harness pins `.cargo-checksum.json` and verifies every listed file, the
inventory and the absence of symlinks before admission and after staging,
refusing changes by file name. The binding tree, probe manifest/lockfile, rows,
comparator and gate wiring remain protected. Registration must supply matching
harness and input digests, including the vendor checksum as
`SYNAPSE_CAMPAIGN_ANE_VENDOR_SHA256`.

Run `bash bench/campaign/ane-direct-embed-harness.sh --self-test .` without model
weights to check the contract and load gate, named refusals for edited, missing,
added or symlinked binding files, checksum/dependency-path integrity, and
acceptance of the unmodified workspace and staged copy.
