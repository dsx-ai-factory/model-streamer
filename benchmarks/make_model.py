# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-License-Identifier: Apache-2.0
"""Write a synthetic safetensors model to benchmark on, with the standard library only.

    python3 benchmarks/make_model.py OUT_DIR [--shape dense|many-small|few-large] [--gib N]

The tensors are fp16 and hold pseudo-random bytes from a fixed seed, so the same arguments give the same files.
"""
import argparse
import json
import math
import os
import random
import struct
import sys

MIB = 1 << 20
GIB = 1 << 30
COLUMNS = 1024
DTYPE_BYTES = 2  # F16
CHUNK = 32 * MIB
SEED = 0

# shape: (bytes per tensor, tensors per file)
SHAPES = {
    "dense": (32 * MIB, 16),
    "many-small": (256 * 1024, 1024),
    "few-large": (512 * MIB, 2),
}


def layout(shape, gib):
    """Tensors per file for a model of about gib GiB: full files, then the rest in a last, smaller file."""
    tensor_bytes, per_file = SHAPES[shape]
    tensors = max(1, int(gib * GIB) // tensor_bytes)
    full, rest = divmod(tensors, per_file)
    return tensor_bytes, [per_file] * full + ([rest] if rest else [])


def header(first_index, tensors, tensor_bytes):
    """The JSON header, padded with spaces so the data starts on an 8-byte boundary."""
    rows = tensor_bytes // (COLUMNS * DTYPE_BYTES)
    entries = {"__metadata__": {"format": "pt"}}
    for i in range(tensors):
        entries[f"layers.{first_index + i}.weight"] = {
            "dtype": "F16", "shape": [rows, COLUMNS], "data_offsets": [i * tensor_bytes, (i + 1) * tensor_bytes]}
    raw = json.dumps(entries, separators=(",", ":")).encode()
    return raw + b" " * (-len(raw) % 8)


def write_file(path, first_index, tensors, tensor_bytes, seed):
    rng = random.Random(seed)
    head = header(first_index, tensors, tensor_bytes)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(head)))
        f.write(head)
        left = tensors * tensor_bytes
        while left:
            n = min(CHUNK, left)
            # getrandbits, not randbytes: the latter needs Python 3.9, and the devcontainer's python3 is 3.8.
            f.write(rng.getrandbits(n * 8).to_bytes(n, "little"))
            left -= n


def make_model(out_dir, shape="dense", gib=2.0):
    """Write the model and return (files, tensors, bytes, largest tensor in bytes)."""
    if os.path.exists(out_dir) and not os.path.isdir(out_dir):
        raise FileExistsError(f"{out_dir} is not a directory")
    if not os.path.isdir(out_dir):
        os.makedirs(out_dir)
    elif any(name.endswith(".safetensors") for name in os.listdir(out_dir)):
        # By suffix, hidden files too, as bench.py reads them: a leftover file would join the model.
        raise FileExistsError(f"{out_dir} already holds *.safetensors files")
    tensor_bytes, per_file = layout(shape, gib)
    count = len(per_file)
    first = 0
    for n, tensors in enumerate(per_file):
        path = os.path.join(out_dir, f"model-{n + 1:05d}-of-{count:05d}.safetensors")
        write_file(path, first, tensors, tensor_bytes, seed=SEED + n)
        first += tensors
    return count, first, first * tensor_bytes, tensor_bytes


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("out_dir")
    p.add_argument("--shape", choices=sorted(SHAPES), default="dense")
    p.add_argument("--gib", type=float, default=2.0,
                   help="total tensor data in GiB, rounded down to whole tensors, at least one (default 2)")
    a = p.parse_args(argv)
    if not math.isfinite(a.gib) or a.gib <= 0:
        p.error("--gib must be a number greater than 0")
    try:
        files, tensors, size, largest = make_model(a.out_dir, a.shape, a.gib)
    except FileExistsError as e:
        sys.exit(str(e))
    print(f"{files} files, {tensors} tensors, {size / GIB:.2f} GiB, largest tensor {largest / MIB:g} MiB "
          f"in {a.out_dir}")


if __name__ == "__main__":
    main()
