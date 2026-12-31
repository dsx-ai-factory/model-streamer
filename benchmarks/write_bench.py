#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measures how fast the streamer writes objects to S3 from memory.

It opens `--objects` objects at once, hands over every range of every object, commits them and waits
for the responses. The time runs from the first range handed over to the last close response, so it
includes the copy out of memory and the store's own completion of each object.

    python3 benchmarks/write_bench.py s3://bucket/prefix --size-gib 32 --objects 4

With --device cuda the bytes are in GPU memory (this needs torch) and are copied from the GPU straight
into the upload.

The write calls are C only, so this uses ctypes on libstreamer.so: the one of the installed
runai_model_streamer package, or the one in --lib-dir.
"""

import argparse
import ctypes
import json
import os
import statistics
import sys
import time
import uuid

SUCCESS = 0
TIMED_OUT = 16
RESPONSE_TIMEOUT_MS = 10 * 60 * 1000
MIB = 1024 * 1024
GIB = 1024 * MIB
COMPARE_BYTES = 64 * MIB


class Device(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


def load_library(lib_dir):
    if not lib_dir:
        import runai_model_streamer.libstreamer as libstreamer
        lib_dir = os.path.join(os.path.dirname(libstreamer.__file__), "lib")
    lib = ctypes.CDLL(os.path.join(lib_dir, "libstreamer.so"))
    u64p = ctypes.POINTER(ctypes.c_uint64)
    sizes = ctypes.POINTER(ctypes.c_size_t)
    lib.runai_file_streamer_start.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.runai_file_streamer_end.argtypes = [ctypes.c_void_p]
    lib.runai_file_streamer_end.restype = None
    lib.runai_file_streamer_response_str.argtypes = [ctypes.c_int]
    lib.runai_file_streamer_response_str.restype = ctypes.c_char_p
    lib.runai_file_streamer_write_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, u64p]
    lib.runai_file_streamer_write_request.argtypes = [
        ctypes.c_void_p, u64p, ctypes.c_uint, u64p, ctypes.POINTER(ctypes.c_uint), sizes, sizes,
        ctypes.POINTER(ctypes.c_void_p), Device]
    lib.runai_file_streamer_write_close.argtypes = [ctypes.c_void_p, u64p, ctypes.c_uint64, ctypes.c_int]
    lib.runai_file_streamer_response.argtypes = [
        ctypes.c_void_p, u64p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_int), ctypes.c_uint]
    lib.runai_file_streamer_request.argtypes = [
        ctypes.c_void_p, u64p, ctypes.c_uint, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_uint),
        sizes, sizes, ctypes.POINTER(ctypes.c_void_p), Device]
    return lib


def check(lib, ret, what):
    if ret != SUCCESS:
        raise RuntimeError(f"{what}: {lib.runai_file_streamer_response_str(ret).decode()} ({ret})")


class HostSource:
    """Host memory holding the bytes of one object: random data, repeated."""

    device = Device(0, 0)

    def __init__(self, size):
        self.size = size
        self.buffer = (ctypes.c_char * size)()
        self.address = ctypes.addressof(self.buffer)
        block = os.urandom(min(size, 64 * MIB))
        for offset in range(0, size, len(block)):
            count = min(len(block), size - offset)
            ctypes.memmove(self.address + offset, block, count)

    def read(self, offset, count):
        return ctypes.string_at(self.address + offset, count)


class CudaSource:
    """Memory of one GPU holding the bytes of one object."""

    def __init__(self, size, ordinal):
        import torch
        self.size = size
        self.tensor = torch.randint(0, 256, (size,), dtype=torch.uint8, device=f"cuda:{ordinal}")
        # The streamer reads on a stream of its own, which does not wait for the fill queued on PyTorch's.
        torch.cuda.synchronize(ordinal)
        self.address = self.tensor.data_ptr()
        self.device = Device(1, ordinal)

    def read(self, offset, count):
        return self.tensor[offset:offset + count].cpu().numpy().tobytes()


def make_source(args, index):
    """--device is cpu, cuda (one object per GPU in turn) or cuda:N (every object on GPU N)."""
    if args.device == "cpu":
        return HostSource(args.size)
    if args.device == "cuda":
        import torch
        return CudaSource(args.size, index % torch.cuda.device_count())
    if args.device.startswith("cuda:"):
        return CudaSource(args.size, int(args.device.split(":")[1]))
    raise SystemExit(f"unsupported --device {args.device}")


def drain(lib, streamer, owed):
    """Waits for the responses of the submissions in `owed` (id -> count)."""
    submission = ctypes.c_uint64()
    file_index = ctypes.c_uint()
    index = ctypes.c_uint()
    done = ctypes.c_int()
    while owed:
        ret = lib.runai_file_streamer_response(
            streamer, ctypes.byref(submission), ctypes.byref(file_index), ctypes.byref(index), ctypes.byref(done),
            RESPONSE_TIMEOUT_MS)
        if ret == TIMED_OUT:
            raise RuntimeError(f"no response for {RESPONSE_TIMEOUT_MS // 1000} s; {sum(owed.values())} are still owed")
        check(lib, ret, f"response of submission {submission.value}")
        owed[submission.value] -= 1
        if owed[submission.value] == 0:
            del owed[submission.value]


def write_objects(lib, streamer, paths, sources, args):
    handles = []
    for path in paths:
        handle = ctypes.c_uint64()
        check(lib, lib.runai_file_streamer_write_open(
            streamer, path.encode(), 0 if args.unknown_size else args.size, ctypes.byref(handle)), f"open {path}")
        handles.append(handle.value)

    ranges = [(offset, min(args.range, args.size - offset)) for offset in range(0, args.size, args.range)]
    count = len(ranges)
    offsets = (ctypes.c_size_t * count)(*[offset for offset, _ in ranges])
    sizes = (ctypes.c_size_t * count)(*[size for _, size in ranges])

    owed = {}
    started = time.perf_counter()
    for handle, source in zip(handles, sources):
        pointers = (ctypes.c_void_p * count)(*[source.address + offset for offset, _ in ranges])
        submission = ctypes.c_uint64()
        check(lib, lib.runai_file_streamer_write_request(
            streamer, ctypes.byref(submission), 1, (ctypes.c_uint64 * 1)(handle), (ctypes.c_uint * 1)(count),
            offsets, sizes, pointers, source.device), "write request")
        owed[submission.value] = count
    for handle in handles:
        close_id = ctypes.c_uint64()
        check(lib, lib.runai_file_streamer_write_close(streamer, ctypes.byref(close_id), handle, 1), "commit")
        owed[close_id.value] = 1
    drain(lib, streamer, owed)
    return time.perf_counter() - started


def verify(lib, streamer, paths, sources, destination, args):
    """Reads every object back with the streamer into `destination` and compares it with its source."""
    for path, source in zip(paths, sources):
        read_id = ctypes.c_uint64()
        check(lib, lib.runai_file_streamer_request(
            streamer, ctypes.byref(read_id), 1, (ctypes.c_char_p * 1)(path.encode()), (ctypes.c_uint * 1)(1),
            (ctypes.c_size_t * 1)(0), (ctypes.c_size_t * 1)(args.size),
            (ctypes.c_void_p * 1)(ctypes.addressof(destination)), Device(0, 0)), f"read {path}")
        drain(lib, streamer, {read_id.value: 1})
        # In pieces: ctypes.string_at takes its length as a C int.
        for offset in range(0, args.size, COMPARE_BYTES):
            count = min(COMPARE_BYTES, args.size - offset)
            if source.read(offset, count) != ctypes.string_at(ctypes.addressof(destination) + offset, count):
                raise RuntimeError(f"{path} does not match the bytes that were written, within {count} bytes of offset {offset}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("prefix", help="where the objects are written, for example s3://bucket/prefix")
    parser.add_argument("--size-gib", type=float, default=8, help="size of each object (default 8)")
    parser.add_argument("--objects", type=int, default=1, help="objects written at once (default 1)")
    parser.add_argument("--range-mib", type=int, default=64, help="size of the ranges handed over (default 64)")
    parser.add_argument("--repeat", type=int, default=3, help="measured runs (default 3)")
    parser.add_argument("--device", default="cpu",
                        help="where the source memory is: cpu, cuda (the objects spread over the GPUs) or cuda:N (default cpu)")
    parser.add_argument("--unknown-size", action="store_true", help="open the objects without their size")
    parser.add_argument("--verify", action="store_true", help="read the objects of the last run back and compare")
    parser.add_argument("--lib-dir", help="directory of libstreamer.so and libstreamers3.so")
    parser.add_argument("--json", help="write the results to this file")
    args = parser.parse_args()
    args.size = int(args.size_gib * GIB)
    args.range = args.range_mib * MIB
    if args.device != "cpu":
        import torch
        if torch.cuda.device_count() == 0:
            parser.error(f"--device {args.device}: no CUDA GPU is visible")

    os.environ["RUNAI_STREAMER_WRITE_ENABLED"] = "1"
    os.environ.setdefault("RUNAI_STREAMER_OBJ_WRITE_CONCURRENCY", str(max(8, args.objects)))
    lib = load_library(args.lib_dir)

    sources = [make_source(args, index) for index in range(args.objects)]
    run = uuid.uuid4().hex[:8]
    total_gib = args.objects * args.size / GIB

    rates = []
    paths = []
    # A destination of a read must stay valid until the streamer has ended.
    destination = (ctypes.c_char * args.size)() if args.verify else None
    for repeat in range(args.repeat):
        streamer = ctypes.c_void_p()
        check(lib, lib.runai_file_streamer_start(ctypes.byref(streamer)), "start")
        try:
            paths = [f"{args.prefix.rstrip('/')}/write-bench-{run}-{repeat}-{index}" for index in range(args.objects)]
            seconds = write_objects(lib, streamer, paths, sources, args)
            rates.append(total_gib / seconds)
            print(f"run {repeat + 1}: {total_gib:.1f} GiB in {seconds:.2f} s = {rates[-1]:.2f} GiB/s", flush=True)
            if args.verify and repeat + 1 == args.repeat:
                verify(lib, streamer, paths, sources, destination, args)
                print("verified: the objects match their sources", flush=True)
        finally:
            lib.runai_file_streamer_end(streamer)

    result = {
        "objects": args.objects, "size_gib": args.size_gib, "range_mib": args.range_mib, "device": args.device,
        "unknown_size": args.unknown_size, "gib_per_second": rates, "best": max(rates),
        "median": statistics.median(rates), "last_paths": paths,
    }
    print(f"median {result['median']:.2f} GiB/s, best {result['best']:.2f} GiB/s "
          f"({args.objects} x {args.size_gib:g} GiB, {args.range_mib} MiB ranges, {args.device})")
    if args.json:
        with open(args.json, "w") as out:
            json.dump(result, out, indent=2)


if __name__ == "__main__":
    sys.exit(main())
