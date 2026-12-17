#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-License-Identifier: Apache-2.0
"""Run bench.py once per combination of streamer settings.

    python3 benchmarks/sweep.py MODEL_DIR --vary RUNAI_STREAMER_CONCURRENCY=8 --vary RUNAI_STREAMER_CONCURRENCY=16 \\
        --vary RUNAI_STREAMER_FS_STRATEGY=io_uring_buffered --vary RUNAI_STREAMER_FS_STRATEGY=sync_buffered --dry-run

Repeat --vary for a key to add a value; each value is taken whole, so it may hold commas. The first key changes
slowest. --env sets a value for every point.
"""
import argparse
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark import grid  # noqa: E402


def parser():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    p.add_argument("model_dir")
    p.add_argument("--vary", action="append", default=[], metavar="KEY=VALUE",
                   help="a value to try for KEY; repeat the key to add values")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VALUE",
                   help="set for every point (repeatable)")
    p.add_argument("--max-points", type=int, default=grid.MAX_POINTS,
                   help=f"refuse a grid with more points than this (default {grid.MAX_POINTS})")
    p.add_argument("--dry-run", action="store_true", help="print the points and exit")
    return p


def points(p, a):
    if not a.vary:
        p.error("give at least one --vary KEY=VALUE")
    try:
        return grid.expand(grid.parse_vary(a.vary), grid.parse_env(a.env), a.max_points)
    except grid.GridError as e:
        p.error(str(e))


def main(argv=None):
    p = parser()
    a = p.parse_args(argv)
    if a.max_points < 1:
        p.error("--max-points must be at least 1")
    todo = points(p, a)
    if not a.dry_run:
        p.error("running the points is not there yet; use --dry-run to list them")
    print(f"{len(todo)} points")
    width = len(str(len(todo)))
    for n, settings in enumerate(todo, 1):
        print(f"{n:>{width}}  " + " ".join(shlex.quote(f"{k}={v}") for k, v in settings.items()))


if __name__ == "__main__":
    main()
