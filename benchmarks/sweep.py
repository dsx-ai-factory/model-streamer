#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-License-Identifier: Apache-2.0
"""Run bench.py once per combination of streamer settings.

    python3 benchmarks/sweep.py MODEL_DIR --tests streamer_cpu \\
        --vary RUNAI_STREAMER_CONCURRENCY=8 --vary RUNAI_STREAMER_CONCURRENCY=16 \\
        --vary RUNAI_STREAMER_FS_STRATEGY=io_uring_buffered --vary RUNAI_STREAMER_FS_STRATEGY=sync_buffered

Repeat --vary for a key to add a value; each value is taken whole, so it may hold commas. The first key changes
slowest. --env sets a value for every point. --dry-run lists the points without running them.

Each point is one bench.py run of one test, and leaves point-N.json in --out-dir: bench.py's results file, or
{"failure": why} when it gave none. The exit status is 0 when every point is ok, 3 when bench.py skipped every
point, else 1.
"""
import argparse
import os
import shlex
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from benchmark import TESTS, TIMEOUT_S, grid, is_dist  # noqa: E402
from benchmark.sweep import exit_status, run_point  # noqa: E402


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
    single = [t for t in TESTS if not is_dist(t)]
    p.add_argument("--tests", choices=single, metavar="TEST",
                   help=f"the one test each point runs, needed unless --dry-run: one of {', '.join(single)}")
    p.add_argument("--out-dir", default="sweep_results",
                   help="where each point's results and logs go; it must be empty or missing (default: %(default)s)")
    p.add_argument("--timeout", type=int, default=TIMEOUT_S,
                   help="seconds a point may take before it is killed (default: %(default)s)")
    p.add_argument("--profile", help="machine profile from calibrate.py, for ceilings in the results "
                                     "(default: none, and no calibration)")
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
        if not a.tests:
            p.error("give the test each point runs with --tests TEST")
        if a.timeout < 1:
            p.error("--timeout must be at least 1")
        if a.profile and not os.path.isfile(a.profile):
            p.error(f"--profile {a.profile} does not exist; make it with calibrate.py")
        if os.path.exists(a.out_dir) and not (os.path.isdir(a.out_dir) and not os.listdir(a.out_dir)):
            p.error(f"--out-dir {a.out_dir} must be a new or empty directory, so that no other results mix in")
        os.makedirs(a.out_dir, exist_ok=True)
    print(f"{len(todo)} points", flush=True)
    width = len(str(len(todo)))
    statuses = []
    for n, settings in enumerate(todo, 1):
        line = f"{n:>{width}}  " + " ".join(shlex.quote(f"{k}={v}") for k, v in settings.items())
        if a.dry_run:
            print(line)
            continue
        name = f"point-{n:0{width}}"
        status, detail = run_point(a.model_dir, settings, a.tests, os.path.join(a.out_dir, name + ".json"),
                                   os.path.join(a.out_dir, "logs", name), a.timeout, a.profile)
        statuses.append(status)
        print(f"{line}  {status.upper()}" + (f": {detail}" if detail else ""), flush=True)
    if statuses:
        sys.exit(exit_status(statuses))


if __name__ == "__main__":
    main()
