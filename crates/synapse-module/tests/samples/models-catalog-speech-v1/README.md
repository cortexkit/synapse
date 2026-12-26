# Speech catalog v1 samples

These are `models.catalog` replies to `{"task":"transcribe"}` on a Mac with Metal
and Neural Engine available. In `nothing-installed` neither model is installed.
In `both-installed-with-speeds`, both have been checked, with fixed test speeds
and timestamps; Metal is the default backend for jobs that don't name one.
In `small-mac`, 8 GB of physical memory is enough for Parakeet but not Qwen3-ASR.

The focused test compares these files byte for byte with its replies. Set
`SYNAPSE_REGENERATE_MODELS_CATALOG_SPEECH_SAMPLES=<folder>` to refresh them when the
wire contract changes:

```sh
cargo test --locked -p synapse-module --features test-support,e2e --lib models_catalog_speech_samples_v1_are_current
```
