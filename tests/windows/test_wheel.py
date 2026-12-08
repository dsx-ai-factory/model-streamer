# SPDX-FileCopyrightText: Copyright (c) 2026 chinazhangchao
# SPDX-License-Identifier: Apache-2.0

import ctypes
import json
from pathlib import Path
import struct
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

    def test_overlapping_submissions_and_read_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ranges.bin"
            path.write_bytes(b"0123456789")
            buf = ctypes.create_string_buffer(6)
            dst = ctypes.addressof(buf)
            s = runai_start()
            try:
                a = runai_request(s, [str(path)], [2], [6, 1], [3, 2], [dst, dst + 3])
                b = runai_request(s, [str(path), str(path) + ".missing"], [1, 1], [10, 0], [1, 0], [dst + 5, 0])
                pending = {(a, 0, 0): 0, (a, 0, 1): 0, (b, 0, 0): 3, (b, 1, 0): 2}
                for _ in range(4):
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
