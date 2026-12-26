# SPDX-FileCopyrightText: Copyright (c) 2026 Sriniketh J
# SPDX-License-Identifier: Apache-2.0
"""Tests for JSON and CSV sweep exports."""
import csv
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from benchmark import export, rank  # noqa: E402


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

    def test_csv_encoding(self):
        rows = [{"rank": 1, "settings": {"MODEL_NAME": "模型"}, "ok": True}]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sweep.csv")
            export.write_csv(rows, path)
            with open(path, newline="", encoding="utf-8") as f:
                point = next(csv.DictReader(f))

        self.assertEqual(point["MODEL_NAME"], "模型")

    def test_csv_setting_names_that_collide_use_unique_headers(self):
        rows = [
            {"rank": 1, "settings": {"rank": "alpha", "rank_setting": "beta",
                                      "ok": "custom", "gibps": "2"},
             "gibps": 11.83, "ok": True},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "sweep.csv")
            export.write_csv(rows, path)
            with open(path, newline="") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                point = next(reader)

        self.assertIn("env_rank", fields)
        self.assertIn("rank_setting", fields)
        self.assertIn("env_ok", fields)
        self.assertIn("env_gibps", fields)
        self.assertEqual(point["env_rank"], "alpha")
        self.assertEqual(point["rank_setting"], "beta")
        self.assertEqual(point["env_ok"], "custom")
        self.assertEqual(point["env_gibps"], "2")
        self.assertEqual(point["rank"], "1")
        self.assertEqual(point["ok"], "True")
        self.assertEqual(point["gibps"], "11.83")

    def test_rank_orders_points_and_leaves_failures_unranked(self):
        rows = [
            {"name": "slow", "settings": {}, "ok": True, "gibps": 11.36, "cpu_s_per_gib": 0.1},
            {"name": "tie-b", "settings": {}, "ok": True, "gibps": 11.83, "cpu_s_per_gib": 0.2},
            {"name": "tie-a", "settings": {}, "ok": True, "gibps": 11.83, "cpu_s_per_gib": 0.2},
            {"name": "failed", "settings": {}, "ok": False, "gibps": None},
        ]
        ordered = rank.rank(rows)
        self.assertEqual([row["name"] for row in ordered], ["tie-a", "tie-b", "slow", "failed"])
        self.assertEqual([row["rank"] for row in ordered], [1, 2, 3, None])

    def test_rows_and_csv_preserve_settings_env_key_collides(self):
        out = {
            "model": {"path": "/models/example"},
            "settings": {"repeats": 3, "nproc": 2, "vllm_args": {"trust_remote_code": True},
                         "env": {"QUEUE_DEPTH": "64", "repeats": "custom"}},
            "results": [{"test": "streamer_cpu", "ok": True, "gibps": 12.0, "runs": []}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, "qd64.json")
            with open(path, "w") as f:
                json.dump(out, f)
            (row,) = rank.rows_from_file(path)
            csv_path = os.path.join(directory, "sweep.csv")
            export.write_csv([row], csv_path)
            with open(csv_path, newline="") as f:
                exported = next(csv.DictReader(f))

        self.assertEqual(row["settings"], {
            "repeats": 3, "nproc": 2, "vllm_args": {"trust_remote_code": True},
            "QUEUE_DEPTH": "64", "env_repeats": "custom",
        })
        self.assertEqual(exported["repeats"], "3")
        self.assertEqual(exported["env_repeats"], "custom")

    def test_repeated_json_export_skips_summary_and_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            result = {
                "model": {"path": "/models/example"},
                "settings": {"env": {"QUEUE_DEPTH": "64"}},
                "results": [{"test": "streamer_cpu", "ok": True, "gibps": 12.0, "runs": []}],
            }
            result_path = os.path.join(directory, "qd64.json")
            summary_path = os.path.join(directory, "sweep.json")
            profile_path = os.path.join(directory, "machine_profile.json")
            with open(result_path, "w") as f:
                json.dump(result, f)
            with open(summary_path, "w") as f:
                json.dump({"schema": 1, "points": []}, f)
            with open(profile_path, "w") as f:
                json.dump({"schema": 1, "ceilings_gibps": {}}, f)

            with mock.patch.object(sys, "argv", [
                    "benchmark.rank", directory, "--test", "streamer_cpu",
                    "--json", summary_path]), contextlib.redirect_stdout(io.StringIO()):
                rank.main()
            with open(summary_path) as f:
                summary = json.load(f)

        self.assertEqual(summary["points"][0]["rank"], 1)

    def test_test_selection_and_model_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            two_tests = os.path.join(directory, "two.json")
            with open(two_tests, "w") as f:
                json.dump({
                    "model": {"path": "/models/example"},
                    "settings": {},
                    "results": [{"test": "safetensors_cpu"}, {"test": "streamer_cpu"}],
                }, f)
            with self.assertRaisesRegex(ValueError, "safetensors_cpu, streamer_cpu"):
                rank.rows_from_file(two_tests)

            one = os.path.join(directory, "one.json")
            other = os.path.join(directory, "other.json")
            for path, model in ((one, "/models/example"), (other, "/models/other")):
                with open(path, "w") as f:
                    json.dump({
                        "model": {"path": model},
                        "settings": {},
                        "results": [{"test": "streamer_cpu", "ok": True, "gibps": 12.0, "runs": []}],
                    }, f)
            with mock.patch.object(sys, "argv", ["benchmark.rank", directory]), \
                    contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as stop:
                rank.main()
            self.assertIn("same model", str(stop.exception))


if __name__ == "__main__":
    unittest.main()
