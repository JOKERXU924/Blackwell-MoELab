"""Independent stdlib-only QWFP32 v1 reader."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

MAGIC = b"QWFP32\x00\x00"
HEADER = struct.Struct("<8sIIQQ")
ALIGN = 64


def read_manifest(stream):
    stream.seek(0)
    magic, version, marker, offset, size = HEADER.unpack(stream.read(HEADER.size))
    if (magic, version, marker) != (MAGIC, 1, 0x01020304):
        raise ValueError("invalid magic, version or endian marker")
    if offset < ALIGN or offset % ALIGN or not 0 < size <= 16 << 20 or stream.seek(0, 2) != offset + size:
        raise ValueError("invalid manifest bounds")
    stream.seek(offset)
    manifest = json.loads(stream.read(size))
    if (manifest["format"], manifest["version"], manifest["endianness"]) != ("QWFP32", 1, "little"):
        raise ValueError("manifest format mismatch")
    end = HEADER.size
    for name, entry in manifest["tensors"].items():
        start, count, shape = entry["offset"], entry["nbytes"], entry["shape"]
        aligned = (end + ALIGN - 1) // ALIGN * ALIGN
        if (start != aligned or start + count > offset or
                not all(type(dim) is int and dim >= 0 for dim in shape) or
                count != math.prod(shape) * 4 or entry["dtype"] != "F32" or entry["layout"] != "C"):
            raise ValueError(f"invalid tensor metadata: {name}")
        stream.seek(end)
        if any(stream.read(start - end)):
            raise ValueError(f"nonzero padding before {name}")
        end = start + count
    if offset != (end + ALIGN - 1) // ALIGN * ALIGN:
        raise ValueError("invalid payload extent")
    stream.seek(end)
    if any(stream.read(offset - end)):
        raise ValueError("nonzero padding before manifest")
    for name, target in manifest["aliases"].items():
        if name in manifest["tensors"] or target not in manifest["tensors"]:
            raise ValueError(f"invalid alias: {name}")
    return manifest


def read_tensor(stream, manifest, name):
    entry = manifest["tensors"][manifest["aliases"].get(name, name)]
    stream.seek(entry["offset"])
    payload = stream.read(entry["nbytes"])
    if len(payload) != entry["nbytes"] or hashlib.sha256(payload).hexdigest() != entry["sha256"]:
        raise ValueError(f"payload checksum mismatch: {name}")
    return entry, payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    args = parser.parse_args()
    with args.weights.open("rb") as stream:
        manifest = read_manifest(stream)
        for name in [*manifest["tensors"], *manifest["aliases"]]:
            read_tensor(stream, manifest, name)
    print(json.dumps({"physical": len(manifest["tensors"]), "aliases": manifest["aliases"], "status": "PASS"}))


if __name__ == "__main__":
    main()
