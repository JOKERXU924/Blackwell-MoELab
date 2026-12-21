"""Verify the pinned snapshot and export the single safetensors shard as QWFP32."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np

from baseline.weight_reader import ALIGN, HEADER, MAGIC, read_manifest

SPEC = Path(__file__).parent / "baseline" / "spec.json"
ALIAS = {"lm_head.weight": "model.embed_tokens.weight"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_snapshot(model_dir, spec):
    missing = [name for name in spec["files"] if not (model_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(f"missing pinned snapshot files: {', '.join(missing)}")
    for name, checksum in spec["files"].items():
        if sha256(model_dir / name) != checksum:
            raise ValueError(f"snapshot SHA256 mismatch: {name}")


def expected_shapes(config):
    fixed = dict(head_dim=128, hidden_size=1024, intermediate_size=3072, num_attention_heads=16,
                 num_key_value_heads=8, num_hidden_layers=28, vocab_size=151936, tie_word_embeddings=True,
                 attention_bias=False, hidden_act="silu", rope_theta=1000000, use_sliding_window=False)
    for key, value in fixed.items():
        if config.get(key) != value:
            raise ValueError(f"unexpected {key}: {config.get(key)!r}")
    shapes = {"model.embed_tokens.weight": [151936, 1024], "model.norm.weight": [1024]}
    for index in range(28):
        prefix = f"model.layers.{index}."
        for suffix, shape in {
            "self_attn.q_proj": [2048, 1024], "self_attn.k_proj": [1024, 1024],
            "self_attn.v_proj": [1024, 1024], "self_attn.o_proj": [1024, 2048],
            "self_attn.q_norm": [128], "self_attn.k_norm": [128],
            "mlp.gate_proj": [3072, 1024], "mlp.up_proj": [3072, 1024], "mlp.down_proj": [1024, 3072],
            "input_layernorm": [1024], "post_attention_layernorm": [1024],
        }.items():
            shapes[f"{prefix}{suffix}.weight"] = shape
    return shapes


def align(stream):
    stream.write(bytes((-stream.tell()) % ALIGN))
    return stream.tell()


