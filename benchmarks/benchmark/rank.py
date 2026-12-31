# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank sweep points from their results files: one row per point, best first.

A sweep point is one bench_results.json, whose settings.env names the setting
that point varies (the default point has no env key). Each row is the chosen
test's summary in that file, so points that differ only in one setting can be
compared in one table, which markdown.combine cannot do: it prints one block
of rows per file with no column for the setting.

    python3 -m benchmark.rank benchmarks/tests/fixtures/sweep --test streamer_cpu
    python3 -m benchmark.rank DIR                       one test per file: no --test needed
"""
import argparse
import json
import os
import sys


def _summary(out, test):
    """The named test's summary, or the file's only test when test is None."""
    results = out.get("results") or []
    names = sorted({s["test"] for s in results})
    if test is None:
        if not names:
            raise ValueError("no results in the file")
        if len(names) > 1:
            raise ValueError(f"pass --test; the file holds {', '.join(names)}")
        test = names[0]
    for s in results:
        if s["test"] == test:
            return s
    raise ValueError(f"no test {test} in the file; it holds {', '.join(names)}")


def rows_from_file(path, test=None):
    """One row for the chosen test in a results file: the point's setting, the
    test's medians, and its status. FAILED when the test gave no result,
    INVALID when it gave one that is not ok."""
    with open(path) as f:
        out = json.load(f)
    s = _summary(out, test)
    env = (out.get("settings") or {}).get("env") or {}
    failed = "gibps" not in s
    return {"name": os.path.splitext(os.path.basename(path))[0], "settings": env,
            "gibps": s.get("gibps"), "gibps_min": s.get("gibps_min"), "gibps_max": s.get("gibps_max"),
            "load_s": s.get("load_s"), "cpu_s_per_gib": s.get("cpu_s_per_gib"),
            "peak_rss_gib": s.get("peak_rss_gib"),
            "strategy": sorted(s.get("fs_strategy") or []),
            "status": "FAILED" if failed else ("INVALID" if not s.get("ok") else "")}


def rank(rows):
    """Best first: ok rows by median GiB/s descending, ties by lower cpu s/GiB
    then name. Failed and invalid rows last, in file order, unranked."""
    ok = [r for r in rows if not r["status"]]
    rest = [r for r in rows if r["status"]]
    ok.sort(key=lambda r: (-r["gibps"], r["cpu_s_per_gib"] if r["cpu_s_per_gib"] is not None else float("inf"),
                           r["name"]))
    return ok + rest


def _num(v, digits=2):
    return "n/a" if v is None else f"{v:.{digits}f}"


def _gibps(r):
    if r["gibps"] is None:
        return "n/a"
    if r["gibps_min"] is None or r["gibps_max"] is None:
        return _num(r["gibps"])
    return f"{_num(r['gibps'])} ({_num(r['gibps_min'])}..{_num(r['gibps_max'])})"


def _settings(r):
    if not r["settings"]:
        return "default"
    return ", ".join(f"{k}={v}" for k, v in sorted(r["settings"].items()))


def format_table(rows):
    """The ranked rows as a plain-text table: position, setting, GiB/s median
    and min..max, load s, cpu s/GiB, RSS GiB, strategy, status."""
    lines = [f"{'#':>3s} {'settings':28s} {'GiB/s':>22s} {'load s':>7s} {'cpu s/GiB':>9s} "
             f"{'rss GiB':>7s}  {'strategy':10s}  status"]
    for i, r in enumerate(rank(rows), 1):
        place = str(i) if not r["status"] else "-"
        lines.append(f"{place:>3s} {_settings(r):28s} {_gibps(r):>22s} {_num(r['load_s']):>7s} "
                     f"{_num(r['cpu_s_per_gib']):>9s} {_num(r['peak_rss_gib'], 1):>7s}  "
                     f"{', '.join(r['strategy']) or '-':10s}  {r['status']}")
    return "\n".join(lines)


def main(argv=None):
    """Rank the results files in a directory. 1 when the directory holds no
    results files; 2 when a file holds more than one test and no --test names
    the one to rank."""
    parser = argparse.ArgumentParser(description="Rank sweep points from their results files.")
    parser.add_argument("dir", help="directory of bench_results.json files, one per sweep point")
    parser.add_argument("--test", help="the test to rank (required when a file holds more than one)")
    args = parser.parse_args(argv)
    paths = sorted(os.path.join(args.dir, n) for n in os.listdir(args.dir) if n.endswith(".json"))
    if not paths:
        print(f"no results files in {args.dir}", file=sys.stderr)
        return 1
    rows = []
    for path in paths:
        try:
            rows.append(rows_from_file(path, args.test))
        except ValueError as e:
            print(f"{path}: {e}", file=sys.stderr)
            return 2
    print(format_table(rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
