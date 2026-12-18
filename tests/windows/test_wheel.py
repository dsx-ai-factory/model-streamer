# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import ctypes
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

from runai_model_streamer import FileStreamer, SafetensorsStreamer
from runai_model_streamer.libstreamer.libstreamer import (
    runai_end, runai_request, runai_response, runai_start,
)


@unittest.skipUnless(sys.platform == "win32", "tests the Windows wheel")
class WindowsWheelTests(unittest.TestCase):
    def test_local_safetensors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model-\u03bb.safetensors"
            header = json.dumps({"weights": {"dtype": "I32", "shape": [2], "data_offsets": [0, 8]}}).encode()
            header += b" " * (-len(header) % 8)
            path.write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<ii", -7, 42))
            self.assertEqual(FileStreamer().list_files(directory, allow_patterns=["*.safetensors"]),
                             [(str(path), path.stat().st_size)])
            with SafetensorsStreamer() as streamer:
                streamer.stream_file(str(path))
                tensors = dict(streamer.get_tensors())
            self.assertEqual(tensors["weights"].tolist(), [-7, 42])

    def test_full_path_filters_accept_both_separators(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            keep = root / "model.safetensors"
            skip = root / "skip.safetensors"
            keep.touch()
            skip.touch()
            (root / "other.bin").touch()
            pattern = root / "*.safetensors"
            for allow, ignore in ((pattern.as_posix(), skip.as_posix()), (str(pattern), str(skip))):
                with self.subTest(allow=allow, ignore=ignore):
                    files = FileStreamer().list_files(
                        root.as_posix(), allow_patterns=[allow], ignore_patterns=[ignore]
                    )
                    self.assertEqual([(Path(path), size) for path, size in files], [(keep, 0)])

    def test_bracket_patterns(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix in ("1", "A", "_", "]"):
                (Path(directory) / f"model-{suffix}").touch()
            cases = {
                "[[:digit:]]": {"1"},
                "[![:alpha:]]": {"1", "_", "]"},
                "[[:alpha:][:digit:]_]": {"1", "A", "_"},
                "[]0-9]": {"]", "1"},
            }
            for pattern, expected in cases.items():
                with self.subTest(pattern=pattern):
                    files = FileStreamer().list_files(directory, allow_patterns=["*model-" + pattern])
                    self.assertEqual({Path(path).name for path, _ in files}, {"model-" + s for s in expected})

    def test_file_log_is_visible_before_exit(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "streamer.log"
            probe = """\
import sys
from pathlib import Path
from runai_model_streamer.libstreamer.libstreamer import runai_end, runai_request, runai_start
s = runai_start()
runai_request(s, [sys.executable], [1], [0], [0], [0])
runai_end(s)
sys.stdout.buffer.write(Path(sys.argv[1]).read_bytes())
"""
            output = subprocess.check_output(
                [sys.executable, "-I", "-c", probe, str(log)],
                env=dict(os.environ, RUNAI_STREAMER_LOG_FILE=str(log), RUNAI_STREAMER_LOG_LEVEL="INFO",
                         RUNAI_STREAMER_FS_STRATEGY="sync_buffered"),
            )
            self.assertIn(b"Filesystem strategy: sync_buffered", output)

    def test_overlapping_submissions_and_read_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranges.bin"
            path.write_bytes(b"0123456789")
            buf = ctypes.create_string_buffer(6)
            dst = ctypes.addressof(buf)
            s = runai_start()
            try:
                a = runai_request(s, [str(path)], [3], [6, 1, 20], [3, 2, 0], [dst, dst + 3, 0])
                b = runai_request(s, [str(path), str(path) + ".missing"], [1, 1], [10, 0], [1, 0], [dst + 5, 0])
                pending = {(a, 0, 0): 0, (a, 0, 1): 0, (a, 0, 2): 0, (b, 0, 0): 3, (b, 1, 0): 2}
                for _ in range(len(pending)):
                    code, sub, file, index, done = runai_response(s, timeout_ms=5000)
                    self.assertEqual(code, pending.pop((sub, file, index)))
                    self.assertEqual(done, not any(key[0] == sub for key in pending))
                self.assertEqual(buf.raw, b"67812\0")
                with self.assertRaises(TimeoutError):
                    runai_response(s, timeout_ms=1)
                with self.assertRaisesRegex(ValueError, "S3 not supported"):
                    runai_request(s, ["s3://bucket/model"], [1], [0], [1], [dst])
                with self.assertRaisesRegex(ValueError, "device type is not supported"):
                    runai_request(s, [str(path)], [1], [0], [1], [dst], device_type=1)
            finally:
                runai_end(s)


if __name__ == "__main__":
    unittest.main()
