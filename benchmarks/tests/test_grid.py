# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-License-Identifier: Apache-2.0
"""The sweep grid and sweep.py --dry-run. No torch, GPU or Linux needed.

    python3 -m unittest discover -s benchmarks/tests
"""
import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sweep  # noqa: E402
from benchmark import grid  # noqa: E402

QD = "RUNAI_STREAMER_FS_QUEUE_DEPTH"
STRATEGY = "RUNAI_STREAMER_FS_STRATEGY"
CONCURRENCY = "RUNAI_STREAMER_CONCURRENCY"


class TestParseVary(unittest.TestCase):
    def test_repeating_a_key_adds_values_in_order(self):
        vary = grid.parse_vary([f"{QD}=16", f"{STRATEGY}=io_uring_buffered", f"{QD}=64"])
        self.assertEqual(vary, {QD: ["16", "64"], STRATEGY: ["io_uring_buffered"]})
        self.assertEqual(list(vary), [QD, STRATEGY])

    def test_a_value_with_commas_and_equals_comes_back_whole(self):
        vary = grid.parse_vary([f"{QD}=64,nfs=32", f"{STRATEGY}=io_uring_buffered,sync_buffered"])
        self.assertEqual(vary, {QD: ["64,nfs=32"], STRATEGY: ["io_uring_buffered,sync_buffered"]})

    def test_errors(self):
        cases = {
            "no equals": (["RUNAI_STREAMER_FS_QUEUE_DEPTH"], "expected KEY=VALUE"),
            "empty key": (["=16"], "empty key"),
            "empty value": ([f"{QD}="], "empty value"),
            "name starts with a digit": (["1QD=16"], "not a valid environment variable name"),
            "name with a dash": (["FS-QD=16"], "not a valid environment variable name"),
            "duplicate value": ([f"{QD}=16", f"{QD}=16"], "twice"),
            "line break": ([f"{QD}=1\r\n2"], "line break"),
        }
        for name, (items, message) in cases.items():
            with self.subTest(name), self.assertRaisesRegex(grid.GridError, message):
                grid.parse_vary(items)


class TestParseEnv(unittest.TestCase):
    def test_later_value_wins_and_value_is_whole(self):
        self.assertEqual(grid.parse_env([f"{QD}=8", f"{QD}=64,nfs=32"]), {QD: "64,nfs=32"})

    def test_errors(self):
        for items, message in ((["NOEQUALS"], "expected KEY=VALUE"), (["=1"], "empty key"),
                               ([f"{QD}="], "empty value"), (["A B=1"], "not a valid environment variable name"),
                               ([f"{QD}=a\nb"], "line break")):
            with self.subTest(items), self.assertRaisesRegex(grid.GridError, message):
                grid.parse_env(items)


class TestExpand(unittest.TestCase):
    def test_first_key_changes_slowest(self):
        vary = {CONCURRENCY: ["8", "16"], STRATEGY: ["io_uring_buffered", "sync_buffered"]}
        self.assertEqual(grid.expand(vary), [
            {CONCURRENCY: "8", STRATEGY: "io_uring_buffered"},
            {CONCURRENCY: "8", STRATEGY: "sync_buffered"},
            {CONCURRENCY: "16", STRATEGY: "io_uring_buffered"},
            {CONCURRENCY: "16", STRATEGY: "sync_buffered"},
        ])

    def test_fixed_settings_are_in_every_point(self):
        points = grid.expand({QD: ["16", "64"]}, {STRATEGY: "io_uring_buffered"})
        self.assertEqual(points, [{STRATEGY: "io_uring_buffered", QD: "16"}, {STRATEGY: "io_uring_buffered", QD: "64"}])

    def test_key_in_both_vary_and_env(self):
        with self.assertRaisesRegex(grid.GridError, f"{QD} given in both --vary and --env"):
            grid.expand({QD: ["16"]}, {QD: "64"})

    def test_point_limit(self):
        vary = {"A": [str(i) for i in range(8)], "B": [str(i) for i in range(9)]}
        with self.assertRaisesRegex(grid.GridError, "72 points is more than 64"):
            grid.expand(vary)
        self.assertEqual(len(grid.expand(vary, max_points=72)), 72)
        self.assertEqual(len(grid.expand({"A": [str(i) for i in range(64)]})), 64)


def run(argv):
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            sweep.main(argv)
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


class TestDryRun(unittest.TestCase):
    def test_four_points_in_order(self):
        code, out, _ = run(["/models/m", "--dry-run",
                            f"--vary={CONCURRENCY}=8", f"--vary={CONCURRENCY}=16",
                            f"--vary={STRATEGY}=io_uring_buffered", f"--vary={STRATEGY}=sync_buffered",
                            f"--env={QD}=64,nfs=32"])
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines(), [
            "4 points",
            f"1  {QD}=64,nfs=32 {CONCURRENCY}=8 {STRATEGY}=io_uring_buffered",
            f"2  {QD}=64,nfs=32 {CONCURRENCY}=8 {STRATEGY}=sync_buffered",
            f"3  {QD}=64,nfs=32 {CONCURRENCY}=16 {STRATEGY}=io_uring_buffered",
            f"4  {QD}=64,nfs=32 {CONCURRENCY}=16 {STRATEGY}=sync_buffered",
        ])

    def test_errors_exit_2_through_argparse(self):
        cases = {
            "no equals": ["--vary", QD],
            "empty key": ["--vary", "=16"],
            "empty value": ["--vary", f"{QD}="],
            "invalid name": ["--vary", "1QD=16"],
            "duplicate value": ["--vary", f"{QD}=16", "--vary", f"{QD}=16"],
            "in vary and env": ["--vary", f"{QD}=16", "--env", f"{QD}=64"],
            "empty env value": ["--vary", f"{QD}=16", "--env", f"{STRATEGY}="],
            "too many points": [arg for i in range(65) for arg in ("--vary", f"{QD}={i}")],
            "no vary": [],
            "max points below 1": ["--vary", f"{QD}=16", "--max-points", "0"],
        }
        for name, args in cases.items():
            with self.subTest(name):
                code, out, err = run(["/models/m", "--dry-run"] + args)
                self.assertEqual(code, 2)
                self.assertEqual(out, "")
                self.assertIn("error:", err)

    def test_max_points_raises_the_limit(self):
        args = [arg for i in range(65) for arg in ("--vary", f"{QD}={i}")]
        code, out, _ = run(["/models/m", "--dry-run", "--max-points", "65"] + args)
        self.assertEqual(code, 0)
        self.assertEqual(out.splitlines()[0], "65 points")
        self.assertEqual(out.splitlines()[1], f" 1  {QD}=0")

    def test_without_dry_run_is_refused_for_now(self):
        code, _, err = run(["/models/m", "--vary", f"{QD}=16"])
        self.assertEqual(code, 2)
        self.assertIn("--dry-run", err)


if __name__ == "__main__":
    unittest.main()
