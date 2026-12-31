# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Writing objects from the memory of the GPU, tested end to end against the SeaweedFS service of the environment.

The source of every write is a tensor on the GPU of the job (GPU_DEVICE, as in test_object_storage.py), and what the
bucket holds afterwards is read with the client of the harness, not with the streamer. There is no Python API for
writing, so the three calls are made with ctypes on the library that the streamer's package loaded.

    commit        an object written from GPU memory is in the bucket, byte for byte, and only after the commit
    unknown size  the same for an object that is opened without its size
    discard       an object that is discarded is not in the bucket
    round trip    a safetensors file written from GPU memory streams back to the GPU

By hand, with the service running (tests/gpu/run.sh --suites object_storage does all of this):

    python3 -m gpu_harness.run_unittest --suite object_storage --run write tests/gpu/suites/object_storage/test_object_storage_write.py
"""

import ctypes
import os
import sys
import tempfile
import unittest
from unittest import mock

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "harness"))  # gpu_harness: what every suite shares
from gpu_harness.object_store import ObjectStore  # noqa: E402
from gpu_harness.safetensors_file import small_model  # noqa: E402
from gpu_harness.tensors import tensor_crc32  # noqa: E402

from runai_model_streamer import SafetensorsStreamer  # noqa: E402
from runai_model_streamer.libstreamer import (  # noqa: E402
    RUNAI_FILE_STREAMER_DEVICE_CPU,
    RUNAI_FILE_STREAMER_DEVICE_CUDA,
    RunaiFileStreamerDevice,
    dll,
)

SUCCESS = 0
MIB = 1 << 20
TIMEOUT_MS = 120000


def declare_write_calls(lib):
    u64p = ctypes.POINTER(ctypes.c_uint64)
    sizes = ctypes.POINTER(ctypes.c_size_t)
    lib.runai_file_streamer_write_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, u64p]
    lib.runai_file_streamer_write_request.argtypes = [
        ctypes.c_void_p, u64p, ctypes.c_uint, u64p, ctypes.POINTER(ctypes.c_uint), sizes, sizes,
        ctypes.POINTER(ctypes.c_void_p), RunaiFileStreamerDevice]
    lib.runai_file_streamer_write_close.argtypes = [ctypes.c_void_p, u64p, ctypes.c_uint64, ctypes.c_int]


def chunks(total, size):
    return [(offset, min(size, total - offset)) for offset in range(0, total, size)]


class ObjectStorageWrite(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = ObjectStore.from_environment()
        cls.store.wait_until_ready(seconds=30)
        # The GPU of the job, as in test_object_storage.py: no GPU is a failure, and GPU_DEVICE=cpu says that the run is
        # meant to write from host memory.
        cls.device = torch.device(os.environ.get("GPU_DEVICE", "cuda:0"))
        if cls.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("no CUDA GPU is visible: set GPU_DEVICE=cpu to run this suite on the CPU")
        if cls.device.type == "cuda":
            cls.source_device = RunaiFileStreamerDevice(RUNAI_FILE_STREAMER_DEVICE_CUDA, cls.device.index or 0)
        else:
            cls.source_device = RunaiFileStreamerDevice(RUNAI_FILE_STREAMER_DEVICE_CPU, 0)
        declare_write_calls(dll.lib)

    def setUp(self):
        self.prefix = self.store.new_prefix(self._testMethodName)
        self.addCleanup(self.store.delete_prefix, self.prefix)
        self.key = self.prefix + "object.bin"

        enabled = mock.patch.dict(os.environ, {"RUNAI_STREAMER_WRITE_ENABLED": "1"})
        enabled.start()
        self.addCleanup(enabled.stop)
        self.streamer = ctypes.c_void_p()
        self.assertEqual(dll.fn_runai_start(ctypes.byref(self.streamer)), SUCCESS)
        self.addCleanup(dll.fn_runai_end, self.streamer)

    def source(self, size):
        """`size` random bytes in the memory of the device. Returns (the tensor, its bytes)."""
        tensor = torch.randint(0, 256, (size,), dtype=torch.uint8, device=self.device)
        return tensor, tensor.cpu().numpy().tobytes()

    def open(self, key, total_size):
        handle = ctypes.c_uint64()
        self.assertEqual(dll.lib.runai_file_streamer_write_open(
            self.streamer, self.store.uri(key).encode(), total_size, ctypes.byref(handle)), SUCCESS)
        return handle.value

    def write(self, handle, tensor, ranges):
        """Hands over the (offset, size) ranges of `tensor`. Returns what is owed for them: {submission: responses}."""
        count = len(ranges)
        base = tensor.data_ptr()
        submission = ctypes.c_uint64()
        self.assertEqual(dll.lib.runai_file_streamer_write_request(
            self.streamer, ctypes.byref(submission), 1, (ctypes.c_uint64 * 1)(handle), (ctypes.c_uint * 1)(count),
            (ctypes.c_size_t * count)(*[offset for offset, _ in ranges]),
            (ctypes.c_size_t * count)(*[size for _, size in ranges]),
            (ctypes.c_void_p * count)(*[base + offset for offset, _ in ranges]), self.source_device), SUCCESS)
        return {submission.value: count}

    def close(self, handle, commit):
        submission = ctypes.c_uint64()
        self.assertEqual(dll.lib.runai_file_streamer_write_close(
            self.streamer, ctypes.byref(submission), handle, 1 if commit else 0), SUCCESS)
        return {submission.value: 1}

    def wait(self, owed):
        """Takes the responses that are owed ({submission: count}); every one of them must be a success."""
        owed = dict(owed)
        submission, file_index, index, done = ctypes.c_uint64(), ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_int()
        while owed:
            ret = dll.fn_runai_response(self.streamer, ctypes.byref(submission), ctypes.byref(file_index),
                                        ctypes.byref(index), ctypes.byref(done), TIMEOUT_MS)
            self.assertEqual(ret, SUCCESS, dll.fn_runai_response_str(ret).decode())
            self.assertIn(submission.value, owed)
            owed[submission.value] -= 1
            if owed[submission.value] == 0:
                del owed[submission.value]

    def test_an_object_written_from_gpu_memory_is_in_the_bucket_after_the_commit(self):
        tensor, data = self.source(40 * MIB + 321)  # several parts, and an end that is not on a boundary of one
        handle = self.open(self.key, len(data))
        ranges = chunks(len(data), 6 * MIB)
        self.wait(self.write(handle, tensor, ranges[:3]))
        self.wait(self.write(handle, tensor, ranges[3:]))
        self.assertEqual(self.store.keys(self.prefix), [], "the object is visible before its commit")
        self.wait(self.close(handle, commit=True))
        self.assertEqual(self.store.get_bytes(self.key), data)

    def test_an_object_of_unknown_size_is_written_from_gpu_memory(self):
        tensor, data = self.source(20 * MIB + 5)
        handle = self.open(self.key, 0)
        owed = self.write(handle, tensor, chunks(len(data), 3 * MIB))
        owed.update(self.close(handle, commit=True))  # a commit does not wait for the responses of the ranges
        self.wait(owed)
        self.assertEqual(self.store.get_bytes(self.key), data)

    def test_a_discarded_object_is_not_in_the_bucket(self):
        tensor, data = self.source(40 * MIB)
        handle = self.open(self.key, len(data))
        self.wait(self.write(handle, tensor, [(0, 20 * MIB)]))
        self.wait(self.close(handle, commit=False))
        self.assertEqual(self.store.keys(self.prefix), [])

    def test_a_write_leaves_the_current_device_of_its_caller_as_it_was(self):
        # A change shows only when the caller's current device is not the source: that takes a second GPU.
        current = None
        if self.device.type == "cuda":
            current = ((self.device.index or 0) + 1) % torch.cuda.device_count()
            self.addCleanup(torch.cuda.set_device, torch.cuda.current_device())
            torch.cuda.set_device(current)

        tensor, data = self.source(8 * MIB + 5)
        handle = self.open(self.key, len(data))
        owed = self.write(handle, tensor, chunks(len(data), 3 * MIB))
        if current is not None:
            self.assertEqual(torch.cuda.current_device(), current, "the call changed the current device of its caller")
        owed.update(self.close(handle, commit=True))
        self.wait(owed)

        if current is not None:
            self.assertEqual(torch.cuda.current_device(), current)
            self.assertEqual(torch.zeros(1, device="cuda").device.index, current)
        self.assertEqual(self.store.get_bytes(self.key), data)

    def test_a_safetensors_file_written_from_gpu_memory_streams_back_to_the_gpu(self):
        with tempfile.TemporaryDirectory(prefix="object-storage-write-") as directory:
            path, described = small_model(directory, "model.safetensors")
            with open(path, "rb") as handle:
                file_bytes = handle.read()
        tensor = torch.frombuffer(bytearray(file_bytes), dtype=torch.uint8).to(self.device)
        key = self.prefix + "model.safetensors"
        handle = self.open(key, len(file_bytes))
        owed = self.write(handle, tensor, chunks(len(file_bytes), MIB))
        owed.update(self.close(handle, commit=True))
        self.wait(owed)

        with SafetensorsStreamer() as streamer:
            streamer.stream_file(self.store.uri(key), device=str(self.device))
            arrived = dict(streamer.get_tensors())
        self.assertEqual(sorted(arrived), sorted(described))
        for name, (_, _, crc) in described.items():
            self.assertEqual(arrived[name].device.type, self.device.type, name)
            self.assertEqual(tensor_crc32(arrived[name]), crc, "%s: the bytes that arrived are not the bytes that were written" % name)


if __name__ == "__main__":
    unittest.main()
