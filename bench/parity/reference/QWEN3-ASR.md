# Qwen3-ASR public CPU reference

This reference is not a serving backend. `models.json` pins the original
`Qwen/Qwen3-ASR-1.7B` checkpoint at revision `7278e1e70fe206f11671096ffdd38061171dd6e5`.
The official `qwen-asr==0.0.6` Transformers implementation runs in FP32 on CPU,
with deterministic algorithms, one intra-op thread and one inter-op thread.
The loader requests eager attention on the outer config; the audio and text
towers use PyTorch SDPA, just as they did for the historical short traces.
MKLDNN is disabled. `qwen3-asr-reference.json` records the loader setting and the
numerical and front-end rules. The Python environment is separate from the
Parakeet reference's environment because their Transformers versions differ.

The official encoder computes the audio window boundaries but only passes them
to Flash Attention. `qwen3_asr_mask_fix.py` passes the official audio
tower's mask into each layer, allowing attention only within windows of 104
encoder rows (eight seconds). A single window keeps the original SDPA path.
Both teachers share this patch.

## Checkpoint identities

The model's `files` map pins both original shards, their weight map, configs,
chat template, preprocessor config and three tokenizer components. Canonical
JSON over the named shard or tokenizer digests gives the aggregate identities.
`checkpoints/qwen3-asr-1.7b/tensor-index.json` merges the two safetensors headers,
keeping offsets shard-local. The BF16 head and embedding byte ranges match and
the official loader shares their FP32 storage. The engines use the logits
matrix the loader exposes, not a second head inferred from a tensor name.

## Public corpus and reproduction

`qwen3-asr-corpus.json` is the complete 185-case plan. It stores repeated
recordings and term arrays once. Each recording has a pinned public source and
member checksum or a deterministic recipe. Selection takes the first eligible
cases by identifier and does not use teacher accuracy. See [attribution](ATTRIBUTION.md).

| Kind | Cases | Selection |
| --- | ---: | --- |
| Copied FP32 | 71 | At most 800 mel frames: 20 each LibriSpeech clean/other, two per existing supported FLEURS language, five each near-silence/noise/single-name, two short frontend edges. |
| Regenerated FP32 | 82 | Five longer clips per existing supported FLEURS language, 20 longer LibriSpeech clips, ten paired Earnings recordings with and without 30 names, paired 2/5/9.5-minute LibriSpeech joins, and the 31.37-second frontend edge. |
| New FP32 | 31 | Two clips per 14 newly supported languages, and 2/5/10-minute English FLEURS joins that change speakers at their original loudness. |
| Refusal | 1 | A public deterministic 600.01-second input. |

The Q8 teacher covers all 184 in-limit cases, including the copied FP32 cases.
The [CPU run kit](RUN-WINDOWED.md) stages pinned inputs, generates both teachers,
and checks for missing or corrupt results. `fixtures/qwen3-asr-1.7b/reference.json`
registers the traces with their byte lengths and digests. It binds the historical
short traces without rewriting them. Generated mel and encoder tensors remain
external under `qwen3-asr-1.7b/` in the certification tensor mirror,
content-addressed as row-major little-endian FP32. Older short tensors keep their
original digests and can remain where they are.

The traces include prompt IDs and the exact audio-placeholder span, parsed text
and language, generated token IDs, and a top-two logit margin at every position.
Greedy decoding uses the fixed cap `64 + ceil(25 * duration_s)` and includes the
stop ID when it occurs. A capped trace retains the exact bounded prefix, without
inventing EOS. The reference index records cap and observed speech-rate checks
independently of the chosen serving cap.

## Certification and the 8-bit decision

[Release certification](../certification/README.md) checks each encoder row at
cosine ≥ 0.999 and each forced Q8 next token where its teacher's margin is
strictly greater than **0.1**. It checks served text against the FP32 baseline
for five groups: pooled LibriSpeech, pooled FLEURS singles, long/joined speech,
and Earnings with and without names, each allowing at most a 0.5-point error-rate
increase. The counts pool characters for Chinese, Cantonese, Japanese and Thai
and words otherwise, and are also reported by language without a separate gate.
The forbidden-name probes and the over-limit refusal remain part of the gate.

The decision to use the 8-bit decoder and limit bias lists to **30 names** is
not repeated at release time. The previous FP16-boundary calibration had 42
top-1 disagreements, the largest at a Q8 teacher margin of 0.03775. The
accepted quality results were Greek at 651 Q8 versus 637 FP32 edits in 2,386
words (+0.587 points); trimming to 30 names raised false names 48→74 in Q8
and 49→76 in FP32, with retained-name hits 260→256 and 261→254 out of 316;
an unrelated 30-name list raised a hard English control from 145 edits to 161
in Q8 and 162 in FP32 out of 3,002 words. A name-recall check on 20 recordings
not distributed publicly scored 30/34 names (88.24%) with no false names in both precisions, which showed a model
limit rather than a quantization regression. None of these historical
acceptances waives a release check for the current corpus.

## First-load self-check

The three [built-in self-check cases](../fixtures/qwen3-asr-1.7b/self-check/README.md)
are single-window public recordings with separate inputs, terms, language hint
and FP32 and Q8 receipts. Generating them does not reseal the full corpus or
change any checkpoint digest, engine revision or catalog backend fingerprint.

Use x86-64 Linux, Python 3.13.5 and the pinned CPU environment above. Point
`CACHE` and `WORK` to writable locations for the model and derived weights:

```sh
cargo build --locked --release --manifest-path bench/parity/Cargo.toml --target-dir "$WORK/cargo-target" --no-default-features --features q8-derive --bin q8-derive
python bench/parity/reference/generate_qwen3_asr_self_check.py \
  --cache "$CACHE" --work "$WORK" --output "$WORK/receipts" \
  --derive-bin "$WORK/cargo-target/release/q8-derive" --revision "$(git rev-parse HEAD)"
```

Compare the regenerated WAVs and teacher receipts to their committed seals.
Keep the public corpus, teacher bundle and quantization profile unchanged.
