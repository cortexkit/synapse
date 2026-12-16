# Qwen3-ASR first-load references

`../self-check.json` binds each compiled WAV to an output receipt from the
CPU reference with Q8_0 (8-bit block-quantized) decoder weights. The
check renders the sealed terms and hint, verifies the prompt against the teacher,
then runs the engine in ordinary greedy mode without Parakeet. It compares parsed text and language for the
speech cases and rejects any listed name on near-silence. It does not compare
the engine's free-decode token sequence with the teacher's sequence.

The Q8 teacher records the difference between the two highest logits at each
greedy prediction, including the stop token.

| Input | Public origin | Expected result | Smallest Q8 margin |
| --- | --- | --- | ---: |
| `biased.wav` | LibriSpeech test-clean `8555-292519-0002` | `Venice.`; detects English with no hint | 9.813418 |
| `hinted.wav` | LibriSpeech test-clean `1188-133604-0030` | `He knows them both.`; reports the English hint | 12.679623 |
| `near-silence.wav` | Seeded `near-silence-00` recipe, no source recording | No listed name | 9.229454 |

Both speech WAVs are sample-exact PCM16 re-encodings from the [pinned clean/test
parquet](https://huggingface.co/datasets/openslr/librispeech_asr/resolve/71cacbfb7e2354c4226d01e70d77d5fca3d04ba1/clean/test/0000.parquet)
of [LibriSpeech](https://www.openslr.org/12/), by Vassil Panayotov, Guoguo Chen,
Daniel Povey and Sanjeev Khudanpur, licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
The near-silence fixture is generated float32; PCM16 would discard its noise.
The name lists are the sealed corpus lists, derived in part from [Contextual
Earnings-22 by Argmax](https://huggingface.co/datasets/argmaxinc/contextual-earnings22/tree/59d7f94771cc197984d8038e494c83abeff87282),
whose dataset card uses the [original Earnings-22 license, CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
No private recordings or private names are used.

`generation.json` records the public recording-descriptor, source member, exact
float32-sample and WAV digests and the pinned eager reference environment for
the extra hint case. The hint is not part of the full parity corpus. The biased
and near-silence receipts are byte-identical to their entries in the sealed
public Q8 bundle; the aggregate hash matches `teacher_sha256` in
`reference/qwen3-asr-quant-profile.json`. All three stopped before exhausting
their generation budgets, with every logit difference strictly above the
quantization profile's grading threshold of 0.1 logits (τ).

To rebuild the three WAVs and the additional hinted receipt, follow the pinned
CPU environment in [`reference/QWEN3-ASR.md`](../../../reference/QWEN3-ASR.md),
build the parity `q8-derive` CLI, and run
[`reference/generate_qwen3_asr_self_check.py`](../../../reference/generate_qwen3_asr_self_check.py).
Neither the source weights nor the derived weights are self-check fixtures.
