# Third-party notices

Synapse's own code is covered by [LICENSE](LICENSE). The notices below distinguish
adapted or vendored source from ordinary package dependencies. Dependency licenses
remain those declared by their distributions and lockfile; this file does not
relicense upstream work.

The llama worker uses the Rust `image` crate (MIT or Apache-2.0) and its PNG,
JPEG and WebP decoders, `minijinja` (Apache-2.0), and `tract` for ONNX page
layout. Packaged notices enumerate
their resolved dependency licenses from Cargo's lockfile and include the bundled
llama.cpp components listed in [licenses/llama.json](licenses/llama.json).

PP-DocLayoutV4 is downloaded from [PaddlePaddle/PP-DocLayoutV4_onnx](https://huggingface.co/PaddlePaddle/PP-DocLayoutV4_onnx/tree/beb3488e0d7f3a3610d5dc9c2277de8fbdf40d1c)
under Apache-2.0. The ONNX weights are not embedded. The worker's reading-order
decoder adapts the PP-DocLayoutV4 processor by the PaddlePaddle and Hugging Face teams.

## Apple Neural Engine binding (`ane`)

- Upstream: https://github.com/mutable-state-inc/siliconswarm-at-ensue-plugin
- Revision: `ec54af9501d4bfd0cf3a4b162e59022dee2118cb`.
- Upstream source directory: `ane_kernel/crates/ane`.
- Repository files: `crates/synapse-worker-ane-direct/vendor/ane/src/**`,
  `build.rs` and `Cargo.toml` in that directory; the checksum and provenance files
  document the vendored inventory and local compatibility changes.
- License: **MIT**, declared by the upstream workspace and explicitly by the
  vendored crate. That pinned revision supplies no license text; no copyright
  notice or license text is fabricated here.

See [VENDORED.md](crates/synapse-worker-ane-direct/vendor/ane/VENDORED.md) for source
provenance, platform/dependency changes, diagnostics and checksum verification.
The copy excludes upstream examples, benchmarks and model weights.

## ModernBERT residual-stream rotation reference

- Reference: https://github.com/smpanaro/ModernBERT-AppleNeuralEngine
- Revision: `d0268940c0af4ffe2bca0f9eb3842fd05984215c`.
- Related repository implementation: `bench/parity/src/hadamard.rs` and
  `bench/parity/src/convert.rs`.
- Upstream license: **not specified by a LICENSE or COPYING file at that
  revision**. This notice asserts no upstream license grant or invented copyright
  attribution.

The reference describes residual-stream centering, normalization-scale folding and
an orthogonal Hadamard basis change. Synapse's deterministic rotation construction
and byte identity are specified in its own source and manifest; attribution to the
reference method must not be mistaken for inherited parity or permission to copy
unlicensed upstream source. Review upstream licensing before importing additional
source from that project.
