# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Microsoft Corporation
# SPDX-License-Identifier: Apache-2.0
"""The model's files, and their state in this machine's page cache."""
import json
import os
import struct
import sys


def safetensors_in(directory):
    """The directory's *.safetensors files. A directory that cannot be listed is an error, not an empty one:
    a network filesystem may fail to list a model that is there."""
    return sorted(os.path.join(directory, name) for name in os.listdir(directory) if name.endswith(".safetensors"))


def safetensors_files(model_dir):
    files = safetensors_in(model_dir) if os.path.isdir(model_dir) else []
    if not files:
        sys.exit(f"no *.safetensors files in {model_dir}")
    return files


def remote_scheme(path):
    """Return ``"s3"`` or ``"azure"`` for a remote model URI, or None for a local directory."""
    if path.startswith("s3://"):
        return "s3"
    if path.startswith("az://"):
        return "azure"
    return None


def remote_kind(remote, path=""):
    """Normalize a remote indicator (``"s3"``, ``"azure"``, True, or False) using ``path`` as fallback."""
    if remote in ("s3", "azure"):
        return remote
    return (remote_scheme(path) or "s3") if remote else None


def is_remote(path):
    return remote_scheme(path) is not None


def model_files(a):
    """(what the loader reads, local files with the same names for headers and validation)."""
    if not is_remote(a.model_dir):
        files = safetensors_files(a.model_dir)
        return files, files
    if not a.ref_dir:
        sys.exit("--ref-dir is required when the model is s3:// or az://")
    ref = safetensors_files(a.ref_dir)
    return [f"{a.model_dir.rstrip('/')}/{os.path.basename(f)}" for f in ref], ref


def describe(files):
    """What a model's files hold, from their headers: how many files and tensors, the tensors' average and
    largest size in bytes, and each data type's share of the bytes."""
    sizes, by_dtype = [], {}
    for path in files:
        for meta in read_header(path).values():
            lo, hi = meta["data_offsets"]
            sizes.append(hi - lo)
            by_dtype[meta["dtype"]] = by_dtype.get(meta["dtype"], 0) + hi - lo
    total = sum(sizes) or 1
    shares = {k: round(v / total, 4) for k, v in sorted(by_dtype.items(), key=lambda kv: -kv[1])}
    return {"files": len(files), "tensors": len(sizes), "tensor_bytes_average": sum(sizes) // max(1, len(sizes)),
            "tensor_bytes_largest": max(sizes or [0]), "dtypes": shares}


def read_header(path):
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    header.pop("__metadata__", None)
    return header


def resident(paths):
    """Bytes of the files that are in the page cache, from mincore."""
    import ctypes
    import mmap
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.restype = ctypes.c_void_p
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    total = 0
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            size = os.fstat(fd).st_size
            addr = libc.mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
            pages = (size + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            vec = (ctypes.c_ubyte * pages)()
            libc.mincore(ctypes.c_void_p(addr), size, vec)
            total += sum(v & 1 for v in vec) * mmap.PAGESIZE
            libc.munmap(ctypes.c_void_p(addr), size)
        finally:
            os.close(fd)
    return total


def evict(paths):
    """Drop the files from the page cache. Returns the bytes still resident afterwards."""
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return resident(paths)
