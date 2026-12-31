# Search on a Linux computer without a graphics card

`check-backend.json` is the output of `--check-backend --json` on a Linux
build host with no usable graphics card. The test binary had no Vulkan worker
beside it, so that row says `worker_missing`. `models-catalog.json` shows the
runnable embedding catalog rows; `models-list.json` shows the installed
processor lane before its first request. The catalog sample omits the host's
free disk space, and the list uses module generation 1.

To capture these again, run this on a Linux computer without a usable card:

```sh
SYNAPSE_CPU_MEASURE_DIR="$PWD/processor-samples" cargo test --release --locked \
  -p synapse-module --features test-support --lib \
  cpu_real_model_samples_and_throughput -- --ignored --nocapture
```

This installs the model from its pinned sources and checks and serves it inside
the module. To run without network access, set `SYNAPSE_CPU_MEASURE_ASSETS` to
the absolute path to the directory containing the pinned GGUF as `real-q8.gguf`
and tokenizer as `real-tokenizer.json`. The module still verifies both files before installing
them from its cache. Move the three recorded replies into this folder. The
`cpu_no_graphics_card_wire_samples_are_current` test checks the samples without
downloading the model.
