# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Writing objects with the streamer's C API, against the SeaweedFS that `make s3` starts.

There is no Python API for writing, so the three calls are made with ctypes on libstreamer.so.
"""

import ctypes
import os
import time
import unittest
import uuid

import boto3
from botocore.exceptions import ClientError

SUCCESS = 0
TIMED_OUT = 16
INVALID_PARAMETER = 7
WRITE_INCOMPLETE = 31
MIB = 1024 * 1024
TIMEOUT_MS = 120000


class Device(ctypes.Structure):
    _fields_ = [("type", ctypes.c_int), ("id", ctypes.c_int)]


def library_path():
    directory = os.getenv("STREAMER_LIB_DIR")
    if not directory:
        import runai_model_streamer.libstreamer as libstreamer
        directory = os.path.join(os.path.dirname(libstreamer.__file__), "lib")
    return os.path.join(directory, "libstreamer.so")


class TestS3Write(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bucket = os.environ["AWS_BUCKET"]
        cls.s3 = boto3.client(
            "s3",
            endpoint_url=os.environ["AWS_ENDPOINT_URL"],
            aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        )

        lib = ctypes.CDLL(library_path())
        lib.runai_file_streamer_start.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        lib.runai_file_streamer_end.argtypes = [ctypes.c_void_p]
        lib.runai_file_streamer_end.restype = None
        lib.runai_file_streamer_write_open.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64)]
        lib.runai_file_streamer_write_request.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p), Device]
        lib.runai_file_streamer_write_close.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint64, ctypes.c_int]
        lib.runai_file_streamer_response.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint),
            ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_int), ctypes.c_uint]
        cls.lib = lib

    def setUp(self):
        self.key = f"write/{uuid.uuid4().hex}"
        self.path = f"s3://{self.bucket}/{self.key}"
        self.streamer = ctypes.c_void_p()
        self._enabled = os.environ.get("RUNAI_STREAMER_WRITE_ENABLED")
        os.environ["RUNAI_STREAMER_WRITE_ENABLED"] = "1"
        self.assertEqual(self.lib.runai_file_streamer_start(ctypes.byref(self.streamer)), SUCCESS)

    def tearDown(self):
        self.end()
        if self._enabled is None:
            os.environ.pop("RUNAI_STREAMER_WRITE_ENABLED", None)
        else:
            os.environ["RUNAI_STREAMER_WRITE_ENABLED"] = self._enabled

    def end(self):
        if self.streamer:
            self.lib.runai_file_streamer_end(self.streamer)
            self.streamer = ctypes.c_void_p()

    def open(self, path, total_size):
        handle = ctypes.c_uint64()
        self.assertEqual(
            self.lib.runai_file_streamer_write_open(self.streamer, path.encode(), total_size, ctypes.byref(handle)),
            SUCCESS)
        return handle.value

    def write(self, handle, buffer, ranges):
        """Hands over (offset, size) ranges of `buffer`; returns the result and the submission id."""
        count = len(ranges)
        base = ctypes.addressof(buffer)
        handles = (ctypes.c_uint64 * 1)(handle)
        num_ranges = (ctypes.c_uint * 1)(count)
        offsets = (ctypes.c_size_t * count)(*[offset for offset, _ in ranges])
        sizes = (ctypes.c_size_t * count)(*[size for _, size in ranges])
        sources = (ctypes.c_void_p * count)(*[base + offset for offset, _ in ranges])
        submission = ctypes.c_uint64()
        ret = self.lib.runai_file_streamer_write_request(
            self.streamer, ctypes.byref(submission), 1, handles, num_ranges, offsets, sizes, sources, Device(0, 0))
        return ret, submission.value

    def close(self, handle, commit):
        submission = ctypes.c_uint64()
        ret = self.lib.runai_file_streamer_write_close(self.streamer, ctypes.byref(submission), handle, 1 if commit else 0)
        return ret, submission.value

    def response(self, timeout_ms=TIMEOUT_MS):
        submission = ctypes.c_uint64()
        file_index = ctypes.c_uint()
        index = ctypes.c_uint()
        done = ctypes.c_int()
        ret = self.lib.runai_file_streamer_response(
            self.streamer, ctypes.byref(submission), ctypes.byref(file_index), ctypes.byref(index),
            ctypes.byref(done), timeout_ms)
        return ret, submission.value, index.value, done.value

    def expect_ranges(self, submission, count, expected=SUCCESS):
        seen = set()
        for i in range(count):
            ret, got, index, done = self.response()
            self.assertEqual(got, submission)
            self.assertEqual(ret, expected)
            self.assertEqual(done, 1 if i + 1 == count else 0)
            seen.add(index)
        self.assertEqual(seen, set(range(count)))

    def expect_close(self, submission, expected=SUCCESS):
        ret, got, _, done = self.response()
        self.assertEqual(got, submission)
        self.assertEqual(ret, expected)
        self.assertEqual(done, 1)

    def stored(self, key=None):
        return self.s3.get_object(Bucket=self.bucket, Key=key or self.key)["Body"].read()

    def assert_not_stored(self, key=None):
        with self.assertRaises(ClientError) as raised:
            self.s3.head_object(Bucket=self.bucket, Key=key or self.key)
        self.assertEqual(raised.exception.response["ResponseMetadata"]["HTTPStatusCode"], 404)

    def assert_no_upload_left(self):
        uploads = self.s3.list_multipart_uploads(Bucket=self.bucket).get("Uploads", [])
        self.assertEqual([u for u in uploads if u["Key"] == self.key], [])

    @staticmethod
    def chunks(total, size):
        return [(offset, min(size, total - offset)) for offset in range(0, total, size)]

    def test_commit_publishes_the_object(self):
        data = os.urandom(50 * MIB + 321)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, len(data))

        ranges = self.chunks(len(data), 6 * MIB)
        ret, submission = self.write(handle, buffer, ranges[:4])
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, 4)
        ret, submission = self.write(handle, buffer, ranges[4:])
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, len(ranges) - 4)

        # every range is answered, and nothing is visible before the commit
        self.assert_not_stored()

        ret, close_id = self.close(handle, True)
        self.assertEqual(ret, SUCCESS)
        self.expect_close(close_id)
        self.assertEqual(self.stored(), data)

    def test_object_of_unknown_size(self):
        data = os.urandom(20 * MIB + 5)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, 0)
        ranges = self.chunks(len(data), 3 * MIB)
        ret, submission = self.write(handle, buffer, ranges)
        self.assertEqual(ret, SUCCESS)
        ret, close_id = self.close(handle, True)
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, len(ranges))
        self.expect_close(close_id)
        self.assertEqual(self.stored(), data)

    def test_small_object(self):
        data = os.urandom(10)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, len(data))
        ret, submission = self.write(handle, buffer, [(0, 10)])
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, 1)
        ret, close_id = self.close(handle, True)
        self.assertEqual(ret, SUCCESS)
        self.expect_close(close_id)
        self.assertEqual(self.stored(), data)

    def test_ranges_of_no_bytes_are_answered(self):
        data = os.urandom(1000)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, len(data))
        ranges = [(0, 0), (0, 600), (600, 0), (600, 400), (1000, 0)]
        ret, submission = self.write(handle, buffer, ranges)
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, len(ranges))
        ret, close_id = self.close(handle, True)
        self.assertEqual(ret, SUCCESS)
        self.expect_close(close_id)
        self.assertEqual(self.stored(), data)

    def test_commit_long_after_the_ranges(self):
        # The upload waits for the commit with every byte but the last one handed to the store's client.
        # The wait is longer than the client's request timeout, for an object of one part and of several.
        for size in (1000, 20 * MIB + 7):
            with self.subTest(size=size):
                self.key = f"write/{uuid.uuid4().hex}"
                self.path = f"s3://{self.bucket}/{self.key}"
                data = os.urandom(size)
                buffer = ctypes.create_string_buffer(data, len(data))
                handle = self.open(self.path, len(data))
                ret, submission = self.write(handle, buffer, [(0, len(data))])
                self.assertEqual(ret, SUCCESS)
                self.expect_ranges(submission, 1)

                time.sleep(4)
                self.assert_not_stored()

                ret, close_id = self.close(handle, True)
                self.assertEqual(ret, SUCCESS)
                self.expect_close(close_id)
                self.assertEqual(self.stored(), data)

    def test_ranges_long_after_the_open(self):
        # A caller that is slower than the client's request timeout between its ranges.
        data = os.urandom(20 * MIB)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, len(data))
        for offset, size in self.chunks(len(data), 5 * MIB):
            ret, submission = self.write(handle, buffer, [(offset, size)])
            self.assertEqual(ret, SUCCESS)
            self.expect_ranges(submission, 1)
            time.sleep(1.5)

        ret, close_id = self.close(handle, True)
        self.assertEqual(ret, SUCCESS)
        self.expect_close(close_id)
        self.assertEqual(self.stored(), data)

    def test_discard_publishes_nothing_and_keeps_the_older_object(self):
        older = os.urandom(1000)
        self.s3.put_object(Bucket=self.bucket, Key=self.key, Body=older)

        data = os.urandom(40 * MIB)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, len(data))
        ret, submission = self.write(handle, buffer, [(0, 20 * MIB)])
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, 1)

        ret, close_id = self.close(handle, False)
        self.assertEqual(ret, SUCCESS)
        self.expect_close(close_id)
        self.assertEqual(self.stored(), older)
        self.assert_no_upload_left()

    def test_range_out_of_order_fails_the_object(self):
        data = os.urandom(20 * MIB)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, 0)
        ret, submission = self.write(handle, buffer, [(0, 5 * MIB)])
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, 1)

        ret, submission = self.write(handle, buffer, [(10 * MIB, 5 * MIB)])
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, 1, INVALID_PARAMETER)

        ret, close_id = self.close(handle, True)
        self.assertEqual(ret, SUCCESS)
        self.expect_close(close_id, INVALID_PARAMETER)
        self.assert_not_stored()
        self.assert_no_upload_left()

    def test_incomplete_commit_is_refused(self):
        data = os.urandom(MIB)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, len(data))
        ret, submission = self.write(handle, buffer, [(0, MIB // 2)])
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, 1)
        self.assertEqual(self.close(handle, True)[0], WRITE_INCOMPLETE)

        ret, submission = self.write(handle, buffer, [(MIB // 2, MIB // 2)])
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, 1)
        ret, close_id = self.close(handle, True)
        self.assertEqual(ret, SUCCESS)
        self.expect_close(close_id)
        self.assertEqual(self.stored(), data)

    def test_several_objects_open_at_once(self):
        count = 4
        keys = [f"{self.key}-{i}" for i in range(count)]
        datas = [os.urandom(18 * MIB + i) for i in range(count)]
        buffers = [ctypes.create_string_buffer(data, len(data)) for data in datas]
        handles = [self.open(f"s3://{self.bucket}/{key}", len(data)) for key, data in zip(keys, datas)]

        owed = {}
        for handle, buffer, data in zip(handles, buffers, datas):
            ranges = self.chunks(len(data), 4 * MIB)
            ret, submission = self.write(handle, buffer, ranges)
            self.assertEqual(ret, SUCCESS)
            owed[submission] = len(ranges)
        for handle in handles:
            ret, close_id = self.close(handle, True)
            self.assertEqual(ret, SUCCESS)
            owed[close_id] = 1

        while owed:
            ret, submission, _, done = self.response()
            self.assertEqual(ret, SUCCESS)
            owed[submission] -= 1
            if owed[submission] == 0:
                self.assertEqual(done, 1)
                del owed[submission]

        for key, data in zip(keys, datas):
            self.assertEqual(self.stored(key), data)

    def test_end_discards_an_open_object(self):
        data = os.urandom(30 * MIB)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, len(data))
        ret, submission = self.write(handle, buffer, [(0, len(data))])
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, 1)
        self.end()
        self.assert_not_stored()
        self.assert_no_upload_left()

    def test_written_object_is_read_back_by_the_streamer(self):
        data = os.urandom(12 * MIB + 1)
        buffer = ctypes.create_string_buffer(data, len(data))
        handle = self.open(self.path, len(data))
        ret, submission = self.write(handle, buffer, [(0, len(data))])
        self.assertEqual(ret, SUCCESS)
        ret, close_id = self.close(handle, True)
        self.assertEqual(ret, SUCCESS)
        self.expect_ranges(submission, 1)
        self.expect_close(close_id)

        self.lib.runai_file_streamer_request.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint, ctypes.POINTER(ctypes.c_char_p),
            ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p), Device]
        destination = ctypes.create_string_buffer(len(data))
        read_id = ctypes.c_uint64()
        ret = self.lib.runai_file_streamer_request(
            self.streamer, ctypes.byref(read_id), 1, (ctypes.c_char_p * 1)(self.path.encode()),
            (ctypes.c_uint * 1)(1), (ctypes.c_size_t * 1)(0), (ctypes.c_size_t * 1)(len(data)),
            (ctypes.c_void_p * 1)(ctypes.addressof(destination)), Device(0, 0))
        self.assertEqual(ret, SUCCESS)
        ret, got, _, done = self.response()
        self.assertEqual((ret, got, done), (SUCCESS, read_id.value, 1))
        self.assertEqual(destination.raw, data)


if __name__ == "__main__":
    unittest.main()
