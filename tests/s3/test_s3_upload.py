# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Uploads through the S3 plugin's own entry points, against the SeaweedFS that `make s3` starts.

The plugin is called directly, with ctypes: the streamer's write calls are built on these entry points.
"""

import ctypes
import os
import threading
import time
import unittest
import uuid
from unittest import mock

import boto3
from botocore.exceptions import ClientError

SUCCESS = 0
FILE_ACCESS_ERROR = 2
BUSY = 9
RETRYABLE_FILE_ACCESS_ERROR = 19
FAILED = ctypes.c_size_t(-1).value
MIB = 1024 * 1024

SOURCE = ctypes.CFUNCTYPE(ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_char), ctypes.c_size_t)
DONE = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_int)


class ConfigParam(ctypes.Structure):
    _fields_ = [("key", ctypes.c_char_p), ("value", ctypes.c_char_p)]


class ClientConfig(ctypes.Structure):
    _fields_ = [
        ("endpoint_url", ctypes.c_char_p),
        ("default_storage_chunk_size", ctypes.c_size_t),
        ("initial_params", ctypes.POINTER(ConfigParam)),
        ("num_initial_params", ctypes.c_uint),
        ("concurrent_readers", ctypes.c_uint),
    ]


def plugin_path():
    directory = os.getenv("S3_PLUGIN_DIR")
    if not directory:
        import runai_model_streamer.libstreamer as libstreamer
        directory = os.path.join(os.path.dirname(libstreamer.__file__), "lib")
    return os.path.join(directory, "libstreamers3.so")


class Upload:
    """One object handed to the plugin by a source callback, and the result the plugin reports."""

    alive = []

    def __init__(self, data, fail_at=None, hold=False, then=None):
        self.data = data
        self.offset = 0
        # the source gives no bytes until this is set
        self.release = threading.Event()
        if not hold:
            self.release.set()
        # the source fails at the first call that starts at or past this offset
        self.fail_at = fail_at
        self.result = None
        # called by the done callback, on the plugin's thread, before the upload counts as ended
        self.then = then
        self.ended = threading.Event()
        self.source = SOURCE(self._read)
        self.done = DONE(self._done)
        # the plugin may call these after a test gave up on the upload
        Upload.alive.append(self)

    def abort(self):
        """Makes the source fail from its next call, so that the upload can end."""
        self.fail_at = 0
        self.release.set()

    def _read(self, _context, destination, length):
        if not self.release.wait(120):
            return FAILED
        if self.fail_at is not None and self.offset >= self.fail_at:
            return FAILED
        count = min(length, len(self.data) - self.offset)
        ctypes.memmove(destination, self.data[self.offset:self.offset + count], count)
        self.offset += count
        return count

    def _done(self, _context, result):
        self.result = result
        if self.then is not None:
            self.then()
        self.ended.set()


class TestS3Upload(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bucket = os.environ["AWS_BUCKET"]
        cls.endpoint = os.environ["AWS_ENDPOINT_URL"]
        cls.s3 = boto3.client(
            "s3",
            endpoint_url=cls.endpoint,
            aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        )

        cls.plugin = ctypes.CDLL(plugin_path())
        cls.plugin.obj_upload_start.argtypes = [
            ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, SOURCE, ctypes.c_void_p, DONE, ctypes.c_void_p]

        cls.backend = ctypes.c_void_p()
        assert cls.plugin.obj_open_backend(ctypes.byref(cls.backend)) == SUCCESS
        cls.manager = ctypes.c_void_p()
        assert cls.plugin.obj_create_manager(ctypes.byref(cls.manager)) == SUCCESS

        cls.params = (ConfigParam * 3)(
            ConfigParam(b"access_key_id", os.environ["AWS_ACCESS_KEY_ID"].encode()),
            ConfigParam(b"secret_access_key", os.environ["AWS_SECRET_ACCESS_KEY"].encode()),
            ConfigParam(b"region", b"us-east-1"),
        )
        cls.config = ClientConfig(cls.endpoint.encode(), 8 * MIB, cls.params, 3, 1)

    @classmethod
    def tearDownClass(cls):
        assert cls.plugin.obj_destroy_manager(cls.manager) == SUCCESS
        assert cls.plugin.obj_close_backend(cls.backend) == SUCCESS

    def setUp(self):
        self.key = f"upload/{uuid.uuid4().hex}"
        self.path = f"s3://{self.bucket}/{self.key}".encode()
        self.started = []
        self.client = ctypes.c_void_p()
        self.assertEqual(
            self.plugin.obj_manager_get_write_client(
                self.manager, self.backend, ctypes.byref(self.config), ctypes.byref(self.client)),
            SUCCESS)

    def tearDown(self):
        # A client may be released only after the done callback of its upload. A test that failed may
        # have left an upload running: it is made to end, and if it does not, its client is not released.
        for upload in self.started:
            if not upload.ended.is_set():
                upload.abort()
        if not all(upload.ended.wait(120) for upload in self.started):
            self.fail("an upload did not end, so its client is not released")
        self.assertEqual(self.plugin.obj_release_client(self.client), SUCCESS)

    def start(self, upload, total_size):
        """Starts an upload on the client of the test and returns the plugin's answer."""
        ret = self.plugin.obj_upload_start(self.client, self.path, total_size, upload.source, None, upload.done, None)
        if ret == SUCCESS:
            self.started.append(upload)
        return ret

    def upload(self, data, total_size, fail_at=None):
        upload = Upload(data, fail_at)
        self.assertEqual(self.start(upload, total_size), SUCCESS)
        self.assertTrue(upload.ended.wait(120), "the upload did not end")
        return upload

    def stored(self):
        return self.s3.get_object(Bucket=self.bucket, Key=self.key)["Body"].read()

    def assert_not_stored(self):
        with self.assertRaises(ClientError) as raised:
            self.s3.head_object(Bucket=self.bucket, Key=self.key)
        self.assertEqual(raised.exception.response["ResponseMetadata"]["HTTPStatusCode"], 404)

    def test_object_of_several_parts(self):
        # the default part size of a write client is 16 MiB
        data = os.urandom(40 * MIB + 123)
        upload = self.upload(data, len(data))
        self.assertEqual(upload.result, SUCCESS)
        self.assertEqual(self.stored(), data)

    def test_small_object(self):
        data = os.urandom(1000)
        upload = self.upload(data, len(data))
        self.assertEqual(upload.result, SUCCESS)
        self.assertEqual(self.stored(), data)

    def test_unknown_size(self):
        for size in (0, 1000, 16 * MIB, 20 * MIB + 5):
            with self.subTest(size=size):
                data = os.urandom(size)
                upload = self.upload(data, 0)
                self.assertEqual(upload.result, SUCCESS)
                self.assertEqual(self.stored(), data)

    def test_failing_source_stores_nothing(self):
        data = os.urandom(40 * MIB)
        upload = self.upload(data, len(data), fail_at=32 * MIB)
        self.assertEqual(upload.result, FILE_ACCESS_ERROR, "a failure of the source is not one to send again")
        self.assert_not_stored()
        uploads = self.s3.list_multipart_uploads(Bucket=self.bucket).get("Uploads", [])
        self.assertEqual([u for u in uploads if u["Key"] == self.key], [])

    def test_source_shorter_than_the_given_size_stores_nothing(self):
        data = os.urandom(20 * MIB)
        upload = self.upload(data, len(data) + 5 * MIB)
        self.assertEqual(upload.result, FILE_ACCESS_ERROR)
        self.assertEqual(upload.offset, len(data))
        self.assert_not_stored()
        uploads = self.s3.list_multipart_uploads(Bucket=self.bucket).get("Uploads", [])
        self.assertEqual([u for u in uploads if u["Key"] == self.key], [])

    def test_failed_upload_leaves_the_older_object(self):
        older = os.urandom(1000)
        self.s3.put_object(Bucket=self.bucket, Key=self.key, Body=older)
        data = os.urandom(20 * MIB)
        upload = self.upload(data, len(data), fail_at=16 * MIB)
        self.assertNotEqual(upload.result, SUCCESS)
        self.assertEqual(self.stored(), older)

    def test_client_uploads_again_after_a_failure(self):
        data = os.urandom(20 * MIB)
        self.assertNotEqual(self.upload(data, len(data), fail_at=0).result, SUCCESS)
        upload = self.upload(data, len(data))
        self.assertEqual(upload.result, SUCCESS)
        self.assertEqual(self.stored(), data)

    def test_second_upload_on_a_busy_client_is_refused(self):
        data = os.urandom(20 * MIB)
        first = Upload(data, hold=True)
        self.assertEqual(self.start(first, len(data)), SUCCESS)

        second = Upload(data)
        try:
            self.assertEqual(self.start(second, len(data)), BUSY)
        finally:
            first.release.set()
        self.assertTrue(first.ended.wait(120), "the upload did not end")
        self.assertEqual(first.result, SUCCESS)
        self.assertEqual(self.stored(), data)
        self.assertFalse(second.ended.is_set(), "a refused upload has no done callback")
        self.assertEqual(second.offset, 0)

        self.assertEqual(self.upload(data, len(data)).result, SUCCESS)

    def test_done_callback_starts_the_next_upload(self):
        first_data = os.urandom(MIB)
        second_data = os.urandom(20 * MIB)
        second = Upload(second_data)
        started = []

        def start_second():
            started.append(self.start(second, len(second_data)))

        first = Upload(first_data, then=start_second)
        self.assertEqual(self.start(first, len(first_data)), SUCCESS)
        self.assertTrue(first.ended.wait(120), "the first upload did not end")
        self.assertEqual(first.result, SUCCESS)
        self.assertEqual(started, [SUCCESS])
        self.assertTrue(second.ended.wait(120), "the second upload did not end")
        self.assertEqual(second.result, SUCCESS)
        self.assertEqual(self.stored(), second_data)

    def test_upload_carries_a_checksum_unless_it_is_turned_off(self):
        data = os.urandom(20 * MIB)
        self.assertEqual(self.upload(data, len(data)).result, SUCCESS)
        self.assertEqual(self.stored(), data)
        head = self.s3.head_object(Bucket=self.bucket, Key=self.key, ChecksumMode="ENABLED")
        self.assertTrue(head.get("ChecksumCRC32C"), "the store kept no checksum for the object")

        # A client of its own, made while the variable is off: the plugin reads it when it makes a client.
        params = (ConfigParam * 3)(
            ConfigParam(b"access_key_id", os.environ["AWS_ACCESS_KEY_ID"].encode()),
            ConfigParam(b"secret_access_key", os.environ["AWS_SECRET_ACCESS_KEY"].encode()),
            ConfigParam(b"region", b"us-west-2"),
        )
        config = ClientConfig(self.endpoint.encode(), 8 * MIB, params, 3, 1)
        self.assertEqual(self.plugin.obj_release_client(self.client), SUCCESS)
        with mock.patch.dict(os.environ, {"RUNAI_STREAMER_OBJ_WRITE_CHECKSUM": "0"}):
            self.assertEqual(
                self.plugin.obj_manager_get_write_client(
                    self.manager, self.backend, ctypes.byref(config), ctypes.byref(self.client)),
                SUCCESS)

        self.key = f"upload/{uuid.uuid4().hex}"
        self.path = f"s3://{self.bucket}/{self.key}".encode()
        self.assertEqual(self.upload(data, len(data)).result, SUCCESS)
        self.assertEqual(self.stored(), data)
        head = self.s3.head_object(Bucket=self.bucket, Key=self.key, ChecksumMode="ENABLED")
        self.assertFalse(head.get("ChecksumCRC32C"), "a checksum was sent although it is turned off")

    def test_denied_access_is_reported_by_the_done_callback(self):
        params = (ConfigParam * 3)(
            ConfigParam(b"access_key_id", os.environ["AWS_ACCESS_KEY_ID"].encode()),
            ConfigParam(b"secret_access_key", b"not-the-secret"),
            ConfigParam(b"region", b"us-east-1"),
        )
        config = ClientConfig(self.endpoint.encode(), 8 * MIB, params, 3, 1)
        self.assertEqual(self.plugin.obj_release_client(self.client), SUCCESS)
        self.assertEqual(
            self.plugin.obj_manager_get_write_client(
                self.manager, self.backend, ctypes.byref(config), ctypes.byref(self.client)),
            SUCCESS)

        data = os.urandom(1000)
        self.assertEqual(self.upload(data, len(data)).result, FILE_ACCESS_ERROR, "a refusal of the store is not one to send again")
        self.assert_not_stored()

    def test_store_that_cannot_be_reached_is_reported_as_retryable(self):
        params = (ConfigParam * 3)(
            ConfigParam(b"access_key_id", os.environ["AWS_ACCESS_KEY_ID"].encode()),
            ConfigParam(b"secret_access_key", os.environ["AWS_SECRET_ACCESS_KEY"].encode()),
            ConfigParam(b"region", b"us-east-1"),
        )
        # nothing listens on this port
        config = ClientConfig(b"http://127.0.0.1:9", 8 * MIB, params, 3, 1)
        self.assertEqual(self.plugin.obj_release_client(self.client), SUCCESS)

        # A client of its own, made with no retries: the plugin reads the variable when it makes a client.
        with mock.patch.dict(os.environ, {"RUNAI_STREAMER_S3_WRITE_MAX_RETRIES": "0"}):
            self.assertEqual(
                self.plugin.obj_manager_get_write_client(
                    self.manager, self.backend, ctypes.byref(config), ctypes.byref(self.client)),
                SUCCESS)

        data = os.urandom(1000)
        started = time.monotonic()
        self.assertEqual(self.upload(data, len(data)).result, RETRYABLE_FILE_ACCESS_ERROR)
        self.assertLess(time.monotonic() - started, 3, "with no retries the upload fails at its first attempt")

    def test_client_that_uploads_is_not_released(self):
        data = os.urandom(20 * MIB)
        held = Upload(data, hold=True)
        self.assertEqual(self.start(held, len(data)), SUCCESS)
        try:
            self.assertEqual(self.plugin.obj_release_client(self.client), BUSY)
        finally:
            held.release.set()
        self.assertTrue(held.ended.wait(120), "the upload did not end")
        self.assertEqual(held.result, SUCCESS)
        self.assertEqual(self.stored(), data)


if __name__ == "__main__":
    unittest.main()
