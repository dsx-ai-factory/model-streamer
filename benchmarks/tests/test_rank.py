# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rank sweep points from their results files, with the fixture sweep points:
no torch, GPU or Linux needed.

    python3 -m unittest discover -s benchmarks/tests
"""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark import rank  # noqa: E402

FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "sweep")


def fixture(name):
    return os.path.join(FIXTURES, name)


def ranked(names, test="streamer_cpu"):
    return rank.rank([rank.rows_from_file(fixture(n), test) for n in names])


class RankTest(unittest.TestCase):
    def test_best_first_qd64_then_qd16_then_qd4(self):
        names = [r["name"] for r in ranked(["qd64.json", "qd16.json", "qd4.json"])]
        self.assertEqual(names, ["qd64", "qd16", "qd4"])

    def test_failed_row_last_and_unranked(self):
        rows = ranked(["qd64.json", "bad_strategy_failed.json"])
        self.assertEqual(rows[-1]["name"], "bad_strategy_failed")
        self.assertEqual(rows[-1]["status"], "FAILED")
        self.assertNotIn("FAILED", [r["name"] for r in rows[:-1]])
        table = rank.format_table(rows)
        self.assertIn("FAILED", table.splitlines()[-1])
        self.assertTrue(table.splitlines()[-1].startswith("  -"))

    def test_invalid_row_after_ok_rows(self):
        row = {"name": "bad_data", "settings": {}, "gibps": 12.0, "gibps_min": 11.0,
               "gibps_max": 13.0, "load_s": 3.33, "cpu_s_per_gib": 0.4, "peak_rss_gib": 4.0,
               "strategy": [], "status": "INVALID"}
        rows = rank.rank([rank.rows_from_file(fixture("qd64.json"))] + [row])
        self.assertEqual([r["name"] for r in rows], ["qd64", "bad_data"])

    def test_tie_breaks_by_cpu_then_name(self):
        names = [r["name"] for r in ranked(["tie_a.json", "tie_b.json"])]
        self.assertEqual(names, ["tie_b", "tie_a"])
        rows = [{"name": "b", "settings": {}, "gibps": 10.0, "gibps_min": 10.0,
                 "gibps_max": 10.0, "load_s": 4.0, "cpu_s_per_gib": 0.5, "peak_rss_gib": 4.0,
                 "strategy": [], "status": ""},
                {"name": "a", "settings": {}, "gibps": 10.0, "gibps_min": 10.0,
                 "gibps_max": 10.0, "load_s": 4.0, "cpu_s_per_gib": 0.5, "peak_rss_gib": 4.0,
                 "strategy": [], "status": ""}]
        self.assertEqual([r["name"] for r in rank.rank(rows)], ["a", "b"])

    def test_single_test_file_needs_no_flag(self):
        row = rank.rows_from_file(fixture("qd64.json"))
        self.assertEqual(row["name"], "qd64")
        self.assertEqual(row["settings"], {"FS_QUEUE_DEPTH": "64"})
        self.assertEqual(row["gibps"], 11.83)

    def test_two_tests_without_flag_fails_naming_both(self):
        with self.assertRaises(ValueError) as caught:
            rank.rows_from_file(fixture("two_tests.json"))
        self.assertIn("safetensors_cpu", str(caught.exception))
        self.assertIn("streamer_cpu", str(caught.exception))

    def test_two_tests_with_flag_picks_the_named_one(self):
        row = rank.rows_from_file(fixture("two_tests.json"), "streamer_cpu")
        self.assertEqual(row["gibps"], 9.0)

    def test_default_point_shows_default_settings(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "default.json")
            with open(path, "w") as f:
                json.dump({"settings": {}, "results": [{"test": "streamer_cpu", "ok": True,
                                                        "gibps": 10.0, "load_s": 4.0}]}, f)
            row = rank.rows_from_file(path)
        self.assertEqual(row["settings"], {})
        self.assertIn("default", rank.format_table([row]))

    def test_table_shows_settings_and_ranges(self):
        table = rank.format_table(ranked(["qd64.json", "qd16.json", "qd4.json"]))
        self.assertIn("FS_QUEUE_DEPTH=64", table)
        self.assertIn("11.83 (11.52..12.04)", table)
        self.assertIn("7.35 (7.10..7.58)", table)


class MainTest(unittest.TestCase):
    def test_empty_dir_exits_1(self):
        with tempfile.TemporaryDirectory() as d:
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                self.assertEqual(rank.main([d]), 1)

    def test_ambiguous_file_exits_2(self):
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            self.assertEqual(rank.main([FIXTURES]), 2)
        self.assertIn("safetensors_cpu", err.getvalue())
        self.assertIn("streamer_cpu", err.getvalue())

    def test_whole_fixture_dir_ranks_with_flag(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(rank.main([FIXTURES, "--test", "streamer_cpu"]), 0)
        lines = out.getvalue().splitlines()[1:]
        self.assertIn("11.83", lines[0])
        self.assertIn("11.36", lines[1])
        self.assertIn("7.35", lines[-2])
        self.assertIn("FAILED", lines[-1])


if __name__ == "__main__":
    unittest.main()
