# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-License-Identifier: Apache-2.0
"""One point of a sweep: bench.py run with the point's settings, and what came of it.

A point ends one of five ways. OK and FAILED leave bench.py's results file; CRASHED (it stopped before writing
one), TIMED_OUT and SKIPPED (bench.py exit status 3) leave {"failure": why} in its place, so that every point has
a file.
"""
import json
import os
import sys

from . import ENTRY, SKIPPED, runner

OK, FAILED, CRASHED, TIMED_OUT, SKIP = "ok", "failed", "crashed", "timed out", "skipped"
GRACE_S = 30  # for bench.py to kill its measured process when the point times out


def command(model_dir, settings, test, out, log_dir, profile=None):
    """The bench.py command line for one point. Without --profile, calibration is left out: it reads far more
    than a point does, and a ceiling is not needed to compare the points with each other."""
    cmd = [sys.executable, ENTRY, model_dir, "--tests", test, "--out", out, "--log-dir", log_dir]
    for key, value in settings.items():
        cmd += ["--env", f"{key}={value}"]
    return cmd + (["--profile", profile] if profile else ["--no-calibrate"])


def last_line(text):
    lines = [line for line in text.splitlines() if line.strip()]
    return lines[-1].strip() if lines else ""


def read_results(path):
    try:
        with open(path) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("results") else None


def why_failed(results):
    """The first reason a test in the results was not ok: a run that gave no result, or wrong data."""
    for s in results["results"]:
        for r in s.get("runs", []):
            if "failed" in r:
                return last_line(r["failed"])
            if r.get("errors"):
                return r["errors"][0]
    return ""


def run_point(model_dir, settings, test, out, log_dir, timeout, profile=None):
    """Run bench.py for one point: (status, a one-line detail). out is the point's results file, which is
    removed first so that a file left from an earlier run is never taken for this one's."""
    if os.path.exists(out):
        os.remove(out)
    stdout, stderr, killed, code = runner.launch(command(model_dir, settings, test, out, log_dir, profile),
                                                 dict(os.environ), timeout, GRACE_S)
    results = None if killed else read_results(out)
    if killed:
        status, why = TIMED_OUT, killed
    elif code == SKIPPED:
        status, why = SKIP, last_line(stderr)
    elif results is None:
        status, why = CRASHED, last_line(stderr or stdout) or f"bench.py exited with status {code}"
    elif code == 0 and all(s.get("ok") for s in results["results"]):
        return OK, " ".join(f"{s['gibps']} GiB/s" for s in results["results"] if "gibps" in s)
    else:
        return FAILED, why_failed(results) or last_line(stderr) or f"bench.py exited with status {code}"
    with open(out, "w") as f:
        json.dump({"failure": ((stderr or stdout)[-1500:] if status == CRASHED else "") or why, "status": status,
                   "settings": {"env": settings}}, f, indent=2)
    return status, why


def exit_status(statuses):
    """0 when every point is ok, SKIPPED when every point was skipped, else 1."""
    if all(s == OK for s in statuses):
        return 0
    if all(s == SKIP for s in statuses):
        return SKIPPED
    return 1
