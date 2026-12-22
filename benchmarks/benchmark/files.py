# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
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


def is_remote(path):
    return path.startswith("s3://")


def model_files(a):
    """(what the loader reads, local files with the same names for headers and validation)."""
    if not is_remote(a.model_dir):
        files = safetensors_files(a.model_dir)
        return files, files
    if not a.ref_dir:
        sys.exit("--ref-dir is required when the model is s3://")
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


def _device_stats(dev):
    """The /sys stat files for one st_dev, or None where its block device has no readable counter."""
    try:
        base = os.path.realpath(f"/sys/dev/block/{os.major(dev)}:{os.minor(dev)}")
        own = [os.path.join(base, "stat")]
        if not os.path.exists(own[0]):
            return None
        slaves = os.path.join(base, "slaves")
        members = [os.path.join(slaves, m, "stat") for m in sorted(os.listdir(slaves))] if os.path.isdir(slaves) else []
        if members and not disk_read(own):
            return members if all(os.path.exists(m) for m in members) else None
        return own
    except (OSError, ValueError):
        return None


def disk_stats(paths):
    """The /sys stat files whose read counters cover every block device holding paths (one path or a
    sequence of them): each distinct backing device once, or its RAID / device-mapper members when it
    keeps no counters of its own. None when any file's device cannot be told, as for a network
    filesystem or without /sys."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    if not paths:
        return None
    try:
        devs = list(dict.fromkeys(os.stat(p).st_dev for p in paths))
    except OSError:
        return None
    stats = []
    for dev in devs:
        one = _device_stats(dev)
        if not one:
            return None
        stats.extend(one)
    return list(dict.fromkeys(stats))


def disk_read(stats):
    """Bytes read so far from the devices of disk_stats (sectors read, the third field, are 512 bytes),
    by anyone on the machine; None without stats."""
    if not stats:
        return None
    total = 0
    for s in stats:
        with open(s) as f:
            total += int(f.read().split()[2]) * 512
    return total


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
    """Drop the files from the page cache. Returns the bytes still resident afterwards, or None where this
    user cannot tell: Linux answers mincore on a file only to a user who may write it (or root), and shows
    every page as resident to anyone else. posix_fadvise drops the pages for any reader."""
    visible = os.geteuid() == 0 or all(os.access(p, os.W_OK) for p in paths)
    for p in paths:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return resident(paths) if visible else None
