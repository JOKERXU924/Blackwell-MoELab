"""Verify the pinned snapshot and export the single safetensors shard as QWFP32."""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from weight_reader import ALIGN, HEADER, MAGIC, read_manifest, read_tensor

SPEC = Path(__file__).with_name("spec.json")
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


def export(source, output, provenance, alias, shapes):
    output.mkdir(parents=True, exist_ok=False)
    with source.open("rb") as raw:
        size = struct.unpack("<Q", raw.read(8))[0]
        if not 0 < size <= 16 << 20:
            raise ValueError("invalid source header size")
        source_index = json.loads(raw.read(size))
    manifest = dict(format="QWFP32", version=1, endianness="little",
                    provenance=provenance, aliases=alias, tensors={})
    binary = output / "weights.bin"
    # safe_open validates safetensors metadata and offset bounds independently.
    with safe_open(source, framework="pt", device="cpu") as reader, binary.open("wb") as stream:
        keys = set(reader.keys())
        extras = keys - set(shapes)
        if set(shapes) - keys or extras - set(alias):
            raise ValueError(f"source tensor keys differ: {sorted(keys ^ set(shapes))}")
        for name in sorted(extras):
            canonical = alias[name]
            meta = source_index[name]
            if meta["dtype"] != "BF16" or meta["shape"] != shapes[canonical]:
                raise ValueError(f"unexpected source shape or dtype: {name}")
            original = reader.get_tensor(name).view(torch.int16)
            target = reader.get_tensor(canonical).view(torch.int16)
            if not torch.equal(original, target):
                raise ValueError(f"declared tied weights differ in the source: {name} and {canonical}")
        manifest["stored_source_aliases"] = sorted(extras)
        stream.write(bytes(HEADER.size))
        for name in sorted(shapes):
            meta = source_index[name]
            if meta["shape"] != shapes[name] or meta["dtype"] != "BF16":
                raise ValueError(f"unexpected source shape or dtype: {name}")
            tensor = reader.get_tensor(name)
            bits = tensor.view(torch.int16).numpy().view(np.uint16)
            payload = (bits.astype("<u4") << 16).astype("<u4", copy=False).tobytes(order="C")
            start, end = meta["data_offsets"]
            manifest["tensors"][name] = dict(shape=shapes[name], layout="C", dtype="F32",
                offset=align(stream), nbytes=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                source_dtype="BF16", source_nbytes=end - start, source_offset=8 + size + start)
            stream.write(payload)
        offset = align(stream)
        encoded = (json.dumps(manifest, ensure_ascii=True, separators=(",", ":"), sort_keys=True) + "\n").encode()
        stream.write(encoded)
        stream.seek(0)
        stream.write(HEADER.pack(MAGIC, 1, 0x01020304, offset, len(encoded)))
    with safe_open(source, framework="pt", device="cpu") as reader, binary.open("rb") as stream:
        parsed = read_manifest(stream)
        for name in [*shapes, *alias]:
            _, payload = read_tensor(stream, parsed, name)
            source_tensor = reader.get_tensor(name if name in keys else alias[name])
            expected = source_tensor.float().numpy().astype("<f4", copy=False)
            if not np.isfinite(expected).all() or expected.tobytes(order="C") != payload:
                raise ValueError(f"source FP32 conversion differs: {name}")
    (output / "manifest.json").write_bytes(encoded)
    (output / "source-index.json").write_text(json.dumps(source_index, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(dict(status="PASS", tensors=len(shapes), aliases=alias, weight_sha256=sha256(binary))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text(encoding="utf-8"))
    verify_snapshot(args.model_dir, spec)
    shapes = expected_shapes(json.loads((args.model_dir / "config.json").read_text(encoding="utf-8")))
    export(args.model_dir / "model.safetensors", args.output,
           {key: spec[key] for key in ("repo", "revision", "files")}, ALIAS, shapes)


if __name__ == "__main__":
    main()
