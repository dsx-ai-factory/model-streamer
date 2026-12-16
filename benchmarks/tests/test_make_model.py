# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-License-Identifier: Apache-2.0
"""make_model.py: the files it writes, read back with the benchmark's own header reader. No torch needed.

    python3 -m unittest discover -s benchmarks/tests
"""
import contextlib
import filecmp
import glob
import io
import os
import random
import struct
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import make_model  # noqa: E402
from benchmark import files  # noqa: E402

KIB = 1024


class TestLayout(unittest.TestCase):
    def test_two_gib_per_shape(self):
        self.assertEqual(make_model.layout("dense", 2), (32 * make_model.MIB, [16] * 4))
        self.assertEqual(make_model.layout("many-small", 2), (256 * KIB, [1024] * 8))
        self.assertEqual(make_model.layout("few-large", 2), (512 * make_model.MIB, [2] * 2))

    def test_rest_goes_to_a_last_smaller_file(self):
        self.assertEqual(make_model.layout("dense", 1.25), (32 * make_model.MIB, [16, 16, 8]))

    def test_at_least_one_tensor(self):
        self.assertEqual(make_model.layout("few-large", 0.001), (512 * make_model.MIB, [1]))


class TestMakeModel(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = os.path.join(self.tmp.name, "model")

    def tearDown(self):
        self.tmp.cleanup()

    def safetensors(self, d=None):
        return files.safetensors_in(d or self.out)

    def test_counts_offsets_and_sizes(self):
        # 10 tensors of 4 KiB, 3 per file: files of 3, 3, 3 and 1
        with mock.patch.dict(make_model.SHAPES, {"tiny": (4 * KIB, 3)}):
            result = make_model.make_model(self.out, "tiny", 10 * 4 * KIB / make_model.GIB)
        self.assertEqual(result, (4, 10, 40 * KIB, 4 * KIB))
        paths = self.safetensors()
        self.assertEqual([os.path.basename(p) for p in paths],
                         [f"model-0000{i}-of-00004.safetensors" for i in range(1, 5)])
        names = []
        for path, count in zip(paths, [3, 3, 3, 1]):
            header = files.read_header(path)
            self.assertEqual(len(header), count)
            spans = sorted(meta["data_offsets"] for meta in header.values())
            self.assertEqual(spans, [[i * 4 * KIB, (i + 1) * 4 * KIB] for i in range(count)])
            for meta in header.values():
                self.assertEqual(meta["dtype"], "F16")
                self.assertEqual(meta["shape"], [2, make_model.COLUMNS])
            with open(path, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
            self.assertEqual(n % 8, 0)
            self.assertEqual(os.path.getsize(path), 8 + n + count * 4 * KIB)
            names += header
        self.assertEqual(len(set(names)), 10)
        self.assertEqual(files.describe(paths)["tensors"], 10)

    def test_metadata_format(self):
        make_model.make_model(self.out, "many-small", 4 * 256 * KIB / make_model.GIB)
        with open(self.safetensors()[0], "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            raw = f.read(n)
        self.assertIn(b'"__metadata__":{"format":"pt"}', raw)

    def test_same_arguments_same_bytes(self):
        other = os.path.join(self.tmp.name, "other")
        gib = 20 * 256 * KIB / make_model.GIB
        with mock.patch.dict(make_model.SHAPES, {"many-small": (256 * KIB, 8)}):
            make_model.make_model(self.out, "many-small", gib)
            make_model.make_model(other, "many-small", gib)
        a, b = self.safetensors(), self.safetensors(other)
        self.assertEqual([os.path.basename(p) for p in a], [os.path.basename(p) for p in b])
        for x, y in zip(a, b):
            self.assertTrue(filecmp.cmp(x, y, shallow=False))
        # each file gets its own seed, so files don't repeat each other's data
        with open(a[0], "rb") as f0, open(a[1], "rb") as f1:
            self.assertNotEqual(f0.read()[-4096:], f1.read()[-4096:])

    def test_chunk_size_does_not_change_bytes(self):
        other = os.path.join(self.tmp.name, "other")
        gib = 6 * 4 * KIB / make_model.GIB
        sizes = []

        class Recording(random.Random):
            def getrandbits(self, k):
                sizes.append(k // 8)
                return super().getrandbits(k)

        with mock.patch.dict(make_model.SHAPES, {"tiny": (4 * KIB, 3)}):
            make_model.make_model(self.out, "tiny", gib)
            with mock.patch.object(make_model, "CHUNK", 5 * KIB), \
                    mock.patch.object(make_model.random, "Random", Recording):
                make_model.make_model(other, "tiny", gib)
        self.assertEqual(sizes, [5 * KIB, 5 * KIB, 2 * KIB] * 2)
        a, b = self.safetensors(), self.safetensors(other)
        self.assertEqual([os.path.basename(p) for p in a], [os.path.basename(p) for p in b])
        self.assertEqual(len(a), 2)
        for x, y in zip(a, b):
            self.assertTrue(filecmp.cmp(x, y, shallow=False))

    def test_refuses_a_directory_with_safetensors(self):
        os.makedirs(self.out)
        open(os.path.join(self.out, "old.safetensors"), "wb").close()
        with self.assertRaises(FileExistsError):
            make_model.make_model(self.out, "many-small", 0.001)
        self.assertEqual(os.listdir(self.out), ["old.safetensors"])

    def test_refuses_a_directory_with_hidden_safetensors(self):
        os.makedirs(self.out)
        open(os.path.join(self.out, ".old.safetensors"), "wb").close()
        with self.assertRaises(FileExistsError):
            make_model.make_model(self.out, "many-small", 0.001)

    def test_refuses_a_file_as_out_dir(self):
        open(self.out, "wb").close()
        with self.assertRaisesRegex(FileExistsError, "not a directory"):
            make_model.make_model(self.out, "many-small", 0.001)

    def test_writes_into_an_existing_directory_without_safetensors(self):
        os.makedirs(self.out)
        open(os.path.join(self.out, "config.json"), "w").close()
        make_model.make_model(self.out, "many-small", 256 * KIB / make_model.GIB)
        self.assertEqual(len(self.safetensors()), 1)


class TestMain(unittest.TestCase):
    def test_prints_a_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                make_model.main([os.path.join(tmp, "m"), "--shape", "many-small", "--gib", str(3 / 4096)])
            self.assertEqual(out.getvalue().split(" in ")[0], "1 files, 3 tensors, 0.00 GiB, largest tensor 0.25 MiB")
            self.assertEqual(len(glob.glob(os.path.join(tmp, "m", "*.safetensors"))), 1)

    def test_rejects_a_gib_that_is_not_a_positive_number(self):
        for gib in ("0", "-1", "nan", "inf"):
            with self.subTest(gib=gib), tempfile.TemporaryDirectory() as tmp, \
                    contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    make_model.main([os.path.join(tmp, "m"), "--gib", gib])
                self.assertEqual(e.exception.code, 2)
                self.assertFalse(os.path.exists(os.path.join(tmp, "m")))

    def test_existing_model_exits_with_a_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            open(os.path.join(tmp, "a.safetensors"), "wb").close()
            with self.assertRaises(SystemExit) as e:
                make_model.main([tmp, "--gib", "0.001"])
        self.assertIn("already holds", str(e.exception.code))


if __name__ == "__main__":
    unittest.main()
