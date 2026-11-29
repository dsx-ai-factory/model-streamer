# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Storage: direct and cold buffered reads with fio. The files read are the directory's own *.safetensors
files, which needs no write access, or temporary files where it has none. The parallel reads are measured
with one read in flight per job and with several, and the faster is the ceiling."""
import glob
import json
import os
import shutil
import statistics
import subprocess
import tempfile

from . import GIB
from benchmark.files import evict

BLOCK = 16 << 20  # what one read asks for, and what a job's share of a file is a multiple of
DEPTH = 8  # reads in flight per job, in the second way the parallel reads are measured
ENGINES = ("io_uring", "libaio", "psync")  # for several reads in flight, the first that works; psync has one
NAME = "calib_$jobnum.bin"  # fio gives every job its own file


def fio(sections, *options):
    """Run fio on a job file of `sections`, (name, its option lines), and return its report for the jobs
    together. `options` are for every job."""
    lines = ["[global]", f"bs={BLOCK}", "group_reporting", *options]
    for name, own in sections:
        lines += [f"[{name}]", *own]
    with tempfile.NamedTemporaryFile("w", suffix=".fio") as job:
        job.write("\n".join(lines) + "\n")
        job.flush()
        p = subprocess.run(["fio", "--output-format=json", job.name], capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(f"fio failed: {(p.stderr or p.stdout)[-400:]}")
    return json.loads(p.stdout[p.stdout.index("{"):])["jobs"][0]


def read_rate(report):
    """GiB/s of a read job, from the bytes and the time fio counted itself."""
    read = report["read"]
    if report.get("error") or not read["runtime"]:
        raise RuntimeError(f"fio read nothing it could time: error {report.get('error')}")
    return read["io_bytes"] / GIB / (read["runtime"] / 1000)


def regions(sizes, jobs, total):
    """What `jobs` fio jobs read of existing files, about `total` bytes between them: [(path, offset, bytes)].
    Every job reads the same number of bytes, a multiple of BLOCK, from a part of a file that is its own.
    The jobs are spread over the files, largest first, and a file takes a second job only when every file
    with room has one. Jobs read less than their share of `total` only when the files cannot give that
    to each, and there are fewer jobs than asked for only when the files hold fewer reads than that."""
    files = sorted(((n, p) for p, n in sizes.items() if n >= BLOCK), reverse=True)
    if not files:
        raise RuntimeError(f"no file there is as large as one {BLOCK >> 20} MiB read")
    share = max(total // jobs // BLOCK, 1) * BLOCK
    while share > BLOCK and sum(n // share for n, _ in files) < jobs:
        share -= BLOCK
    room, taken, parts = [n // share for n, _ in files], [0] * len(files), []
    while len(parts) < jobs and taken != room:
        for i, (_, path) in enumerate(files):
            if taken[i] < room[i] and len(parts) < jobs:
                parts.append((path, taken[i] * share, share))
                taken[i] += 1
    return parts


def escaped(path):
    return path.replace("\\", "\\\\").replace(":", "\\:")  # fio splits a filename at colons


def async_engine(path):
    """The first fio engine that reads `path` here. io_uring is refused in some containers, and fio may be
    built without it or without libaio."""
    for name in ENGINES[:-1]:
        try:
            fio([("probe", [f"filename={escaped(path)}", f"size={BLOCK}"])], "rw=read", "allow_file_create=0",
                f"ioengine={name}", f"iodepth={DEPTH}", "direct=0")
            return name
        except (RuntimeError, ValueError):
            pass
    return ENGINES[-1]


def existing(parts):
    """fio job sections that read the parts of existing files, and what keeps fio from changing them."""
    sections = [(f"calib{i}", [f"filename={escaped(path)}", f"offset={offset}", f"size={size}"])
                for i, (path, offset, size) in enumerate(parts)]
    return sections, ["rw=read", "allow_file_create=0"]


def measure(meter, path, files, file_size):
    """disk_direct_read_parallel   O_DIRECT, one job per file, or per part of a file where there are fewer; the
                                faster of one read and DEPTH reads in flight per job
    disk_direct_read_single     one job, one file, one read in flight (the queue depth 1 floor)
    disk_buffered_read_cold     buffered reads after evicting the page cache, by the same jobs as the first

    A directory with *.safetensors files is only read: where none of them is as large as one read, the disk
    is not measured. Temporary files are written only in a directory without such files.

    Returns how the ceilings were read, for the profile: the files ("model files", "temporary files", or "none"
    when the disk was not measured), the size of a job's share and of a read, and for each ceiling the fio engine, the reads in flight per job,
    the jobs and the runs of every way that was tried."""
    sizes = {p: os.path.getsize(p) for p in glob.glob(os.path.join(path, "*.safetensors"))}
    if any(n >= BLOCK for n in sizes.values()):
        parallel, single = regions(sizes, files, files * file_size), regions(sizes, 1, file_size)
        print(f"disk: {len(parallel)} x {parallel[0][2] / GIB:.2f} GiB of the *.safetensors files on {path}, "
              f"read with {version()}")
        how = measure_reads(meter, sorted({p for p, _, _ in parallel}), len(parallel), *existing(parallel),
                            *existing(single))
        return {"files": "model files", "job_gib": round(parallel[0][2] / GIB, 3), "block_mib": BLOCK >> 20, **how}
    if sizes:
        # a model's directory is never written. Reads this small would not show what the storage can give.
        note = (f"every *.safetensors file on {path} is smaller than one {BLOCK >> 20} MiB read; "
                f"the disk ceilings are null")
        print(f"disk: not measured, {note}")
        meter.notes.append(note)
        return {"files": "none"}
    print(f"disk: {files} x {file_size / GIB:.2f} GiB on {path}, read with {version()}")
    directory = os.path.join(path, f".streamer_calib_{os.getpid()}")
    os.makedirs(directory)
    try:
        created = lambda jobs: [("calib", [f"directory={directory}", f"filename_format={NAME}", f"numjobs={jobs}",
                                           f"size={file_size}"])]
        # random data, new for every block, so storage that compresses or dedups cannot flatter the result
        fio(created(files), "rw=write", "direct=0", "ioengine=psync", "refill_buffers", "end_fsync=1")
        paths = [os.path.join(directory, NAME.replace("$jobnum", str(i))) for i in range(files)]
        how = measure_reads(meter, paths, files, created(files), ["rw=read"], created(1), ["rw=read"])
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    return {"files": "temporary files", "job_gib": round(file_size / GIB, 3), "block_mib": BLOCK >> 20, **how}


def measure_reads(meter, paths, jobs, parallel, parallel_options, single, single_options):
    """The three ceilings, with fio job sections for the `jobs` parallel reads and for the single one. `paths`
    are the files the parallel jobs read. The parallel reads are measured twice, with one read in flight per
    job and with DEPTH, and the faster is the ceiling: which is, depends on the storage. Returns how each
    ceiling was read."""
    engine = async_engine(paths[0])
    ways = [("psync", 1)] + ([(engine, DEPTH)] if engine != "psync" else [])
    how = {}

    def reads(name, sections, options, direct, ways, before=None):
        tried = {}
        for ioengine, depth in ways:
            values = []
            for _ in range(meter.repeats):
                if before:
                    before()
                values.append(read_rate(fio(sections, *options, f"ioengine={ioengine}", f"iodepth={depth}",
                                            f"direct={direct}")))
            tried[ioengine] = values
        ioengine, depth = max(ways, key=lambda way: statistics.median(tried[way[0]]))
        how[name] = {"ioengine": ioengine, "iodepth": depth, "jobs": jobs if sections is parallel else 1,
                     "tried_gibps": {k: [round(v, 2) for v in values] for k, values in tried.items()}}
        meter.record(name, tried[ioengine], f"runs {[round(v, 2) for v in tried[ioengine]]}  "
                                            f"{ioengine}, {depth} in flight per job")

    try:
        os.close(os.open(paths[0], os.O_RDONLY | os.O_DIRECT))
        reads("disk_direct_read_parallel", parallel, parallel_options, 1, ways)
        reads("disk_direct_read_single", single, single_options, 1, ways[:1])
    except OSError as e:
        meter.notes.append(f"O_DIRECT is not supported on this filesystem ({e}); direct ceilings are null")

    def cold():
        if evict(paths):
            meter.notes.append("page cache could not be fully evicted before a buffered read")

    reads("disk_buffered_read_cold", parallel, parallel_options, 0, ways, before=cold)
    return how


def version():
    return subprocess.run(["fio", "--version"], capture_output=True, text=True).stdout.strip() or "fio"
