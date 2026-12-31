# Bekko Q8 processor reference

`bekko-q8.bin` contains five cases calculated by the model maker's PyTorch
implementation with the maker's dequantized Q8_0 weights. It includes an
English, Turkish and Greek question, a single-character text and a longer English
document from the XQuAD question-answering dataset. There are only five because a
person's first question waits for them. Each case stores the
word-piece IDs from the pinned tokenizer, including the boundary tokens, and
the 384-value unit vector.

The engine example documents the binary format. Regenerate the vectors from
these exact inputs with `bench/parity/reference/generate_bekko_q8.py`, passing
the pinned GGUF, the committed fixture as input and a different output path.
