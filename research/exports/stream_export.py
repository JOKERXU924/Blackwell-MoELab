"""P02 QWFP32 v1. The chunk limit counts expanded FP32 bytes."""
import argparse
import hashlib
import json
import math
import struct
import tempfile
from pathlib import Path

import numpy as np
from safetensors import safe_open

from common import ALIAS, SPEC, align, expected_shapes, sha256, verify_snapshot
from baseline.weight_reader import HEADER, MAGIC, read_manifest

MIB = 1 << 20


def fill(f, buf):
    done = 0
    while done < len(buf):
        n = f.readinto(buf[done:])
        if not n:
            raise EOFError("truncated slice")
        done += n


def header(source, shapes, aliases):
    # Let the official parser check physical ranges and keys. No get_tensor,
    # no data pages retained by the mapping once this context exits.
    with safe_open(source, framework="np") as reader:
        keys = set(reader.keys())
    with source.open("rb") as f:
        size, = struct.unpack("<Q", f.read(8))
        if not 0 < size <= 16 * MIB:
            raise ValueError("source header size")
        index = json.loads(f.read(size))
    if keys != set(index) - {"__metadata__"} or set(shapes) - keys or keys - shapes.keys() - aliases.keys():
        raise ValueError("source keys")
    if any(k in shapes or target not in shapes for k, target in aliases.items()):
        raise ValueError("invalid alias")
    for name in keys:
        meta = index[name]
        shape = shapes[aliases.get(name, name)]
        a, b = meta["data_offsets"]
        if meta["shape"] != shape or meta["dtype"] != "BF16" or b-a != math.prod(shape)*2:
            raise ValueError(f"source mismatch: {name}")
    return 8 + size, index, sorted(keys - shapes.keys())


def slices(length, limit):
    for start in range(0, length, limit):
        yield min(limit, length-start)


def convert(source, folder, provenance, aliases, shapes, block):
    origin, index, extras = header(source, shapes, aliases)
    manifest = dict(format="QWFP32", version=1, endianness="little",
                    provenance=provenance, aliases=aliases, tensors={},
                    stored_source_aliases=extras)
    size = min(block, max(math.prod(s)*4 for s in shapes.values()))
    src = memoryview(bytearray(size//2))
    dst = memoryview(bytearray(size))
    binary = folder / "weights.bin"
    with source.open("rb", buffering=0) as f, binary.open("wb") as out:
        out.write(bytes(HEADER.size))
        for name in sorted(shapes):
            a, b = index[name]["data_offsets"]
            digest = hashlib.sha256()
            offset = align(out)
            f.seek(origin+a)
            for n in slices(b-a, size//2):
                fill(f, src[:n])
                words = np.frombuffer(dst[:2*n], dtype="<u4")
                # Unsigned bit expansion preserves -0 and BF16 subnormals.
                np.left_shift(np.frombuffer(src[:n], dtype="<u2"), 16,
                              out=words, dtype=np.uint32)
                digest.update(dst[:2*n])
                out.write(dst[:2*n])
            manifest["tensors"][name] = dict(shape=shapes[name], layout="C", dtype="F32",
                offset=offset, nbytes=(b-a)*2, sha256=digest.hexdigest(),
                source_dtype="BF16", source_nbytes=b-a, source_offset=origin+a)
        pos = align(out)
        encoded = (json.dumps(manifest, ensure_ascii=True, separators=(",",":"), sort_keys=True)+"\n").encode()
        out.write(encoded)
        out.seek(0)
        out.write(HEADER.pack(MAGIC, 1, 0x01020304, pos, len(encoded)))

    # Independent reverse check of both halves, including physical tied copies.
    with source.open("rb", buffering=0) as f, binary.open("rb", buffering=0) as out:
        parsed = read_manifest(out)
        if parsed != manifest:
            raise ValueError("manifest readback mismatch")
        for name in [*shapes, *aliases]:
            target = aliases.get(name, name)
            entry = parsed["tensors"][target]
            a, b = index[name if name in extras else target]["data_offsets"]
            f.seek(origin+a)
            out.seek(entry["offset"])
            digest = hashlib.sha256()
            for n in slices(b-a, size//2):
                fill(f, src[:n])
                fill(out, dst[:2*n])
                digest.update(dst[:2*n])
                # Bound boolean temporaries as well.
                for j in range(0, n, MIB):
                    end = min(n, j+MIB)
                    halves = np.frombuffer(dst[2*j:2*end], dtype="<u2")
                    if (halves[::2].any() or
                        not np.array_equal(halves[1::2], np.frombuffer(src[j:end], dtype="<u2")) or
                        not np.isfinite(halves.view("<f4")).all()):
                        raise ValueError(f"conversion or tied weight mismatch: {name}")
            if digest.hexdigest() != entry["sha256"]:
                raise ValueError(f"readback SHA mismatch: {name}")
    (folder/"manifest.json").write_bytes(encoded)
    (folder/"source-index.json").write_text(json.dumps(index,indent=2,sort_keys=True)+"\n",encoding="utf-8")


def export(source, output, provenance, alias, shapes, block=64*MIB):
    if type(block) is not int or not 4 <= block <= 1024*MIB or block%4:
        raise ValueError("FP32 block must be a multiple of 4 bytes in [4, 1 GiB]")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".p08-") as tmp:
        stage = Path(tmp)/"ready"
        stage.mkdir()
        convert(source, stage, provenance, alias, shapes, block)
        checksum = sha256(stage/"weights.bin")
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
    print(json.dumps(dict(status="PASS", tensors=len(shapes), aliases=alias,
                          block_bytes=block, weight_sha256=checksum)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--block-mib", type=int, default=64)
    args = parser.parse_args()
    spec = json.loads(SPEC.read_text())
    verify_snapshot(args.model_dir, spec)
    shapes = expected_shapes(json.loads((args.model_dir/"config.json").read_text()))
    export(args.model_dir/"model.safetensors", args.output,
           {k:spec[k] for k in ("repo","revision","files")}, ALIAS, shapes, args.block_mib*MIB)


if __name__ == "__main__":
    main()
