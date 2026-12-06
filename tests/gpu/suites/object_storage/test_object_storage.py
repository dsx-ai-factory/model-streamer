# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Features of the streamer that need an object store, tested end to end against the SeaweedFS service of the environment.

This is the example of a suite that is not about the content of a model: each test is a feature of the streamer, seen from
the outside, with a small file that the test writes (gpu_harness.safetensors_file) and the service that the harness provides
(gpu_harness.object_store). One process, no torchrun, so it is an ordinary unittest module that suite.sh runs with
run_unittest; the results of every test are in the results files like those of any suite.

    stream      a safetensors file in a bucket is streamed to the GPU, and what arrives is what was put there
    list        list_safetensors finds the safetensors files under a prefix, and only those
    pull        pull_files downloads the files of a prefix
    missing     streaming an object that is not there is an error, not an empty model
    zero_copy   the whole suite passes again with RUNAI_STREAMER_S3_ZERO_COPY=1 (recv_buffer, #352), and the two
                download paths agree byte for byte on the same object

By hand, with the service running (tests/gpu/run.sh --suites object_storage does all of this):

    python3 -m gpu_harness.run_unittest --suite object_storage --run basic tests/gpu/suites/object_storage/test_object_storage.py
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "harness"))  # gpu_harness: what every suite shares
from gpu_harness.object_store import ObjectStore  # noqa: E402
from gpu_harness.safetensors_file import small_model, tensor_bytes, write_safetensors  # noqa: E402
from gpu_harness.tensors import tensor_crc32  # noqa: E402

from runai_model_streamer import SafetensorsStreamer, list_safetensors, pull_files  # noqa: E402
from runai_model_streamer.safetensors_streamer.safetensors_pytorch import safetensors_to_torch_dtype  # noqa: E402


class ObjectStorage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = ObjectStore.from_environment()
        cls.store.wait_until_ready(seconds=30)
        # The GPU of the job. No GPU is a failure, like everywhere in these tests; GPU_DEVICE=cpu says that the run is meant to
        # be on the CPU (the object storage is what is tested, and a machine without a GPU can do that).
        cls.device = os.environ.get("GPU_DEVICE", "cuda:0")
        if cls.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("no CUDA GPU is visible: set GPU_DEVICE=cpu to run this suite on the CPU")

    def setUp(self):
        self.prefix = self.store.new_prefix(self._testMethodName)
        self.addCleanup(self.store.delete_prefix, self.prefix)
        directory = tempfile.TemporaryDirectory(prefix="object-storage-")
        self.addCleanup(directory.cleanup)
        self.directory = directory.name

    def put_small_model(self, name):
        """A small safetensors file, put under this test's prefix. Returns (its uri, what its tensors are)."""
        path, described = small_model(self.directory, name)
        self.store.put_file(self.prefix + name, path)
        return self.store.uri(self.prefix + name), described, path

    def test_the_service_keeps_what_is_put_in_it(self):
        data = tensor_bytes("round trip", 1 << 20)
        self.store.put_bytes(self.prefix + "object.bin", data)
        self.assertEqual(self.store.get_bytes(self.prefix + "object.bin"), data)
        self.assertEqual(self.store.keys(self.prefix), [self.prefix + "object.bin"])

    def test_stream_a_safetensors_file_from_a_bucket_to_the_gpu(self):
        uri, described, _ = self.put_small_model("model.safetensors")
        with SafetensorsStreamer() as streamer:
            streamer.stream_file(uri, device=self.device)
            arrived = {name: tensor for name, tensor in streamer.get_tensors()}
        self.assertEqual(sorted(arrived), sorted(described))
        for name, (dtype, shape, crc) in described.items():
            tensor = arrived[name]
            self.assertEqual(tensor.dtype, safetensors_to_torch_dtype[dtype], name)
            self.assertEqual(list(tensor.shape), shape, name)
            self.assertEqual(tensor.device.type, torch.device(self.device).type, name)
            self.assertEqual(tensor_crc32(tensor), crc, "%s: the bytes that arrived are not the bytes that were put" % name)

    def test_list_safetensors_finds_the_safetensors_files_under_a_prefix_and_nothing_else(self):
        self.put_small_model("a.safetensors")
        self.put_small_model("b.safetensors")
        self.store.put_bytes(self.prefix + "notes.txt", b"not a model")
        self.store.put_bytes(self.prefix + "config.json", b"{}")
        found = list_safetensors(self.store.uri(self.prefix))
        self.assertEqual(sorted(os.path.basename(path) for path in found), ["a.safetensors", "b.safetensors"])

    def test_pull_files_downloads_the_files_of_a_prefix(self):
        _, _, original = self.put_small_model("model.safetensors")
        self.store.put_bytes(self.prefix + "config.json", b'{"model_type": "test"}')
        destination = os.path.join(self.directory, "pulled")
        pull_files(self.store.uri(self.prefix), destination)
        pulled = {name: os.path.join(base, name) for base, _, names in os.walk(destination) for name in names}
        self.assertEqual(sorted(pulled), ["config.json", "model.safetensors"])
        with open(original, "rb") as handle, open(pulled["model.safetensors"], "rb") as got:
            self.assertEqual(got.read(), handle.read())

    def test_streaming_an_object_that_is_not_there_is_an_error(self):
        """Not an empty model, and not a hang: the error is raised, whichever call it comes from. A ValueError of the streamer
        that says the file could not be accessed: a missing plugin or a wrong endpoint would not say that."""
        with self.assertRaisesRegex(ValueError, "File access error"):
            with SafetensorsStreamer() as streamer:
                streamer.stream_file(self.store.uri(self.prefix + "no-such-model.safetensors"), device=self.device)
                list(streamer.get_tensors())

    def test_a_file_that_is_not_safetensors_is_an_error(self):
        self.store.put_bytes(self.prefix + "garbage.safetensors", b"this is not a safetensors file" * 10)
        with self.assertRaisesRegex(ValueError, "Corrupted File"):
            with SafetensorsStreamer() as streamer:
                streamer.stream_file(self.store.uri(self.prefix + "garbage.safetensors"), device=self.device)
                list(streamer.get_tensors())

    def test_a_file_of_a_single_tensor_streams_too(self):
        data = tensor_bytes("single", 4096 * 3 + 1)  # not a multiple of a page: the end of an object is not aligned
        path = os.path.join(self.directory, "single.safetensors")
        described = write_safetensors(path, [("only", "U8", (len(data),), data)])
        self.store.put_file(self.prefix + "single.safetensors", path)
        with SafetensorsStreamer() as streamer:
            streamer.stream_file(self.store.uri(self.prefix + "single.safetensors"), device=self.device)
            arrived = dict(streamer.get_tensors())
        self.assertEqual(list(arrived), ["only"])
        self.assertEqual(tensor_crc32(arrived["only"]), described["only"][2])

    def test_an_object_larger_than_one_chunk_streams_correctly(self):
        """A tensor spanning several RUNAI_STREAMER_CHUNK_BYTESIZE chunks, forcing several ranged S3 reads (several
        recv_buffer calls under zero-copy) into the same destination buffer; the last chunk is short, so this also
        covers an unaligned tail at a chunk boundary rather than only at the end of the object."""
        chunk = 5 * (1 << 20)  # the minimum RUNAI_STREAMER_CHUNK_BYTESIZE allows for object storage
        size = 2 * chunk + 1  # three chunks: two full, one of a single byte
        data = tensor_bytes("multi-chunk", size)
        path = os.path.join(self.directory, "multi_chunk.safetensors")
        described = write_safetensors(path, [("only", "U8", (size,), data)])
        self.store.put_file(self.prefix + "multi_chunk.safetensors", path)
        with _env(RUNAI_STREAMER_CHUNK_BYTESIZE=str(chunk)):
            with SafetensorsStreamer() as streamer:
                streamer.stream_file(self.store.uri(self.prefix + "multi_chunk.safetensors"), device=self.device)
                arrived = dict(streamer.get_tensors())
        self.assertEqual(tensor_crc32(arrived["only"]), described["only"][2])

    def test_zero_copy_and_copy_agree_on_the_same_object(self):
        """RUNAI_STREAMER_S3_ZERO_COPY only changes how bytes reach the destination buffer, never which bytes:
        stream the same object once with it off and once with it on, each in its own process (S3Client is pooled
        process-wide and reads the variable once at construction, so flipping it within one process is not
        guaranteed to reach a freshly built client - see ObjectStorageZeroCopy), and compare both to the source."""
        uri, described, _ = self.put_small_model("model.safetensors")
        expected = {name: crc for name, (_, _, crc) in described.items()}
        copy_crcs = _stream_crcs_in_subprocess(uri, self.device, zero_copy=False)
        zero_copy_crcs = _stream_crcs_in_subprocess(uri, self.device, zero_copy=True)
        self.assertEqual(copy_crcs, expected)
        self.assertEqual(zero_copy_crcs, expected)


class _env:
    """Set environment variables for the duration of a `with` block, restoring what they were before."""

    def __init__(self, **variables):
        self.variables = variables
        self.previous = {}

    def __enter__(self):
        for name, value in self.variables.items():
            self.previous[name] = os.environ.get(name)
            os.environ[name] = value

    def __exit__(self, *exc_info):
        for name, value in self.previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _stream_crcs_in_subprocess(uri, device, zero_copy):
    """Stream uri to device in a fresh process (env=RUNAI_STREAMER_S3_ZERO_COPY), and return {tensor name: crc32}
    of what arrived. A fresh process, not an env change in this one, because S3Client is pooled process-wide and
    reads RUNAI_STREAMER_S3_ZERO_COPY once at construction."""
    script = (
        "import sys, json, zlib\n"
        "sys.path.insert(0, %r)\n"
        "from runai_model_streamer import SafetensorsStreamer\n"
        "from gpu_harness.tensors import tensor_crc32\n"
        "with SafetensorsStreamer() as streamer:\n"
        "    streamer.stream_file(%r, device=%r)\n"
        "    print(json.dumps({name: tensor_crc32(t) for name, t in streamer.get_tensors()}))\n"
    ) % (os.path.join(HERE, "..", "..", "harness"), uri, device)
    env = dict(os.environ, RUNAI_STREAMER_S3_ZERO_COPY="1" if zero_copy else "0")
    result = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, "zero_copy=%s subprocess failed:\n%s" % (zero_copy, result.stderr)
    return json.loads(result.stdout)


class ObjectStorageZeroCopy(unittest.TestCase):
    """Re-runs the whole ObjectStorage suite, in a fresh process with RUNAI_STREAMER_S3_ZERO_COPY=1, so every
    data-integrity assertion it makes (CRC, dtype, shape, the multi-chunk and single-tensor edge cases, the error
    paths) also covers the recv_buffer download path (#352). A fresh process, not a class-level env change plus
    super().setUpClass(), because S3Client is pooled process-wide (common/client_mgr) by credentials/endpoint only,
    not by RUNAI_STREAMER_S3_ZERO_COPY: within one process, ObjectStorage's tests run first and would leave a
    pooled client whose _zero_copy was cached false, which ObjectStorageZeroCopy would then silently reuse."""

    def test_the_suite_passes_with_zero_copy_enabled(self):
        env = dict(os.environ, RUNAI_STREAMER_S3_ZERO_COPY="1")
        result = subprocess.run(
            [sys.executable, os.path.abspath(__file__), "ObjectStorage", "-v"],
            env=env, capture_output=True, text=True, timeout=600,
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()
