# Experimental Vulkan lane samples

Both responses come from the module handlers with a Vulkan-only fixture and the
GTE ModernBERT embedding model installed. The fixture uses the Windows Arm64
certification lookup; it does not run GPU code. The same Vulkan lane on Windows
x64 omits `experimental` and keeps the same fingerprint.

To regenerate these samples on Linux or Windows, run:

```sh
SYNAPSE_REGENERATE_EXPERIMENTAL_LANE_SAMPLES="$PWD/target/new-samples" cargo test --locked -p synapse-module --lib experimental_lane_wire_samples_keep_the_certified_lanes_fingerprint
```
