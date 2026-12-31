#!/usr/bin/env python3
"""Regenerate the Bekko processor fixture using the maker's PyTorch model.

Pass the pinned Q8_0 GGUF and the token-case file to reproduce the vectors.
The token-case file uses the same format as the output: each input record
includes a 384-value vector, which is ignored when the tokens are read back.
"""

import argparse
import hashlib
from pathlib import Path
import struct

import numpy as np
import torch
from gguf import GGUFReader
from gguf.quants import dequantize
from transformers import AutoModel


MODEL = "hotchpotch/bekko-embedding-v1-a25m"
REVISION = "44f0b8af0f487acd0ccf1a7cb7ae7a29a6dfc09c"
GGUF_SHA256 = "f905325002c0ac60729f0abefaf5ea515a8e233f74fe07445ec2a613b5694795"
DIMS = 384
WEIGHTS = {
    "token_embd": "embeddings.tok_embeddings",
    "token_embd_norm": "embeddings.norm",
    "output_norm": "final_norm",
    "attn_norm": "attn_norm",
    "attn_qkv": "attn.Wqkv",
    "attn_output": "attn.Wo",
    "ffn_norm": "mlp_norm",
    "ffn_up": "mlp.Wi",
    "ffn_down": "mlp.Wo",
}


def load_model(gguf):
    with gguf.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != GGUF_SHA256:
            raise ValueError("weights do not match the pinned Bekko Q8_0 GGUF")
    model = AutoModel.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    weights = model.state_dict()
    missing = set(weights)
    for tensor in GGUFReader(str(gguf)).tensors:
        name = tensor.name.removesuffix(".weight")
        if name.startswith("blk."):
            _, layer, kind = name.split(".")
            name = f"layers.{layer}.{WEIGHTS[kind]}"
        else:
            name = WEIGHTS[name]
        key = name + ".weight"
        data = np.array(dequantize(tensor.data, tensor.tensor_type))
        weights[key].copy_(torch.from_numpy(data).reshape(weights[key].shape))
        missing.remove(key)
    if missing:
        raise ValueError(f"weights missing from GGUF: {sorted(missing)}")
    return model


def read_cases(data):
    count, = struct.unpack_from("<I", data)
    offset = 4
    cases = []
    for _ in range(count):
        length, = struct.unpack_from("<I", data, offset)
        ids = np.frombuffer(data, dtype="<u4", count=length, offset=offset + 4)
        cases.append(ids)
        offset += 4 * (1 + length + DIMS)
    if offset != len(data):
        raise ValueError("fixture has the wrong length")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gguf", type=Path)
    parser.add_argument("cases", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cases = read_cases(args.cases.read_bytes())
    model = load_model(args.gguf)
    with args.output.open("wb") as out, torch.inference_mode():
        out.write(struct.pack("<I", len(cases)))
        for ids in cases:
            tokens = torch.from_numpy(ids.astype(np.int64))[None]
            hidden = model(input_ids=tokens).last_hidden_state[0].mean(0)
            vector = (hidden / hidden.norm()).numpy().astype("<f4")
            out.write(struct.pack("<I", len(ids)))
            out.write(ids.tobytes())
            out.write(vector.tobytes())


if __name__ == "__main__":
    main()
