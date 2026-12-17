# SPDX-FileCopyrightText: Copyright (c) 2026 Sriniketh J
# SPDX-License-Identifier: Apache-2.0
"""Tests for JSON and CSV sweep exports."""
import csv
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark import export  # noqa: E402


class ExportTest(unittest.TestCase):
    def test_json_round_trips_summary(self):
        rows = [{"rank": 1, "settings": {"QUEUE_DEPTH": "64"}, "gibps": 11.83, "ok": True}]
        meta = {"model": {"path": "/models/example"}, "test": "streamer_cpu"}
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sweep.json")
            export.write_json(rows, path, meta)
            with open(path) as f:
                out = json.load(f)

        self.assertEqual(out["schema"], 1)
        self.assertTrue(out["created"])
        self.assertEqual(out["model"], meta["model"])
        self.assertEqual(out["test"], meta["test"])
        self.assertEqual(out["points"], rows)

    def test_csv_quotes_values_unions_settings_and_keeps_failures(self):
        rows = [
            {"rank": 1, "settings": {"QUEUE_DEPTH": '64, "fast"', "WORKERS": "4"},
             "gibps": 11.83, "min": 11.2, "max": 12.1, "load_s": 3.0, "cpu_s_per_gib": 0.2,
             "peak_rss_gib": 2.0, "fs_strategy": ["io_uring"], "ok": True, "error": ""},
            {"rank": None, "settings": {"WORKERS": "8", "MODE": "slow, safe"},
             "gibps": None, "error": 'timed out, "again"', "ok": False},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sweep.csv")
            export.write_csv(rows, path)
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                self.assertEqual(reader.fieldnames, [
                    "rank", "QUEUE_DEPTH", "WORKERS", "MODE", "gibps", "min", "max", "load_s",
                    "cpu_s_per_gib", "peak_rss_gib", "fs_strategy", "ok", "error",
                ])
                points = list(reader)

        self.assertEqual(points[0]["QUEUE_DEPTH"], '64, "fast"')
        self.assertEqual(points[1]["MODE"], "slow, safe")
        self.assertEqual(points[1]["gibps"], "")
        self.assertEqual(points[1]["error"], 'timed out, "again"')


if __name__ == "__main__":
    unittest.main()
