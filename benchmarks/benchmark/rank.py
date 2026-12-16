# SPDX-FileCopyrightText: Copyright (c) 2026 Sriniketh J
# SPDX-License-Identifier: Apache-2.0
"""Rank sweep results and optionally write JSON and CSV summaries.

    python3 -m benchmark.rank DIR [--test streamer_cpu] [--json sweep.json] [--csv sweep.csv]
"""
import argparse
import json
import math
import os
import sys

from . import export


def _test(out, path, test):
    tests = list(dict.fromkeys(result["test"] for result in out["results"]))
    if test is None:
        if len(tests) != 1:
            if not tests:
                raise ValueError(f"{path}: no test results")
            raise ValueError(f"{path}: choose --test from {', '.join(tests)}")
        return tests[0]
    if test not in tests:
        raise ValueError(f"{path}: no result for test {test}")
    return test


def _error(result):
    errors = []
    for run in result.get("runs", []):
        if "failed" in run:
            errors.append(str(run["failed"]))
        errors.extend(str(error) for error in run.get("errors", []))
    return "; ".join(dict.fromkeys(errors))


def _rows(path, out, test):
    rows = []
    for result in out["results"]:
        if result["test"] == test:
            rows.append({
                "name": os.path.splitext(os.path.basename(path))[0],
                "settings": out.get("settings", {}).get("env", {}),
                "gibps": result.get("gibps"),
                "min": result.get("gibps_min"),
                "max": result.get("gibps_max"),
                "load_s": result.get("load_s"),
                "cpu_s_per_gib": result.get("cpu_s_per_gib"),
                "peak_rss_gib": result.get("peak_rss_gib"),
                "fs_strategy": result.get("fs_strategy"),
                "ok": bool(result.get("ok", False)),
                "error": _error(result),
                "rank": None,
            })
    return rows


def rows_from_file(path, test=None):
    """Read one test from a benchmark results file as a sweep point."""
    with open(path) as f:
        out = json.load(f)
    return _rows(path, out, _test(out, path, test))


def _cpu_key(row):
    value = row.get("cpu_s_per_gib")
    return value if value is not None else math.inf


def rank(rows):
    """Order valid points by throughput, then CPU time and name; failed points remain unranked."""
    ordered = [dict(row) for row in sorted(rows, key=lambda row: (
        row.get("gibps") is None,
        not row.get("ok"),
        -(row.get("gibps") or 0),
        _cpu_key(row),
        row.get("name", ""),
    ))]
    position = 0
    for row in ordered:
        if row.get("ok") and row.get("gibps") is not None:
            position += 1
            row["rank"] = position
        else:
            row["rank"] = None
    return ordered


def format_table(rows):
    """Format the ranked points as a plain-text table."""
    lines = ["rank  settings  GiB/s (min..max)  load s  cpu s/GiB  RSS GiB  strategy  status"]
    for row in rows:
        rate = f'{row["gibps"]:.2f} ({row.get("min")}..{row.get("max")})' if row["gibps"] is not None else ""
        settings = ", ".join(f"{key}={value}" for key, value in row["settings"].items())
        status = "FAILED" if row["gibps"] is None else "OK" if row["ok"] else "INVALID"
        values = [row.get(key) for key in ("load_s", "cpu_s_per_gib", "peak_rss_gib")]
        load_s, cpu_s_per_gib, peak_rss_gib = ("" if value is None else value for value in values)
        strategy = ", ".join(row.get("fs_strategy") or [])
        lines.append(f'{row["rank"] or "":4}  {settings}  {rate}  {load_s}  '
                     f'{cpu_s_per_gib}  {peak_rss_gib}  {strategy}  {status}')
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("directory", help="directory of bench_results.json files")
    ap.add_argument("--test", help="test to select when files contain more than one test")
    ap.add_argument("--json", dest="json_path", help="write the JSON summary to this file")
    ap.add_argument("--csv", dest="csv_path", help="write the CSV summary to this file")
    a = ap.parse_args()
    try:
        paths = sorted(os.path.join(a.directory, name) for name in os.listdir(a.directory)
                       if name.endswith(".json"))
        if not paths:
            sys.exit(f"no results files in {a.directory}")
        rows, meta = [], None
        for path in paths:
            with open(path) as f:
                out = json.load(f)
            test = _test(out, path, a.test)
            if meta is None:
                meta = {"model": out["model"], "test": test}
            elif out["model"]["path"] != meta["model"]["path"] or test != meta["test"]:
                raise ValueError("results files do not describe the same model and test")
            rows.extend(_rows(path, out, test))
    except (OSError, ValueError) as e:
        sys.exit(str(e))

    rows = rank(rows)
    print(format_table(rows))
    if a.json_path:
        export.write_json(rows, a.json_path, meta)
        print(f"wrote {a.json_path}")
    if a.csv_path:
        export.write_csv(rows, a.csv_path)
        print(f"wrote {a.csv_path}")


if __name__ == "__main__":
    main()
