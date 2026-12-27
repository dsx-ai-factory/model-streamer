# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

import ctypes
import pickle
import unittest
from unittest.mock import MagicMock, patch

import runai_model_streamer
from runai_model_streamer.libstreamer import libstreamer
from runai_model_streamer.libstreamer.libstreamer import (
    FILE_ACCESS_ERROR_CODE,
    TIMED_OUT_ERROR_CODE,
    RunaiStreamerError,
    runai_fs_readers_per_mount,
    runai_list_files,
    runai_request,
    runai_set_credentials,
    runai_start,
)
from runai_model_streamer.safetensors_streamer.safetensors_pytorch import SafetensorsMetadata


class TestRunaiStreamerError(unittest.TestCase):
    def test_is_exported(self):
        self.assertIs(runai_model_streamer.RunaiStreamerError, RunaiStreamerError)
        self.assertIn("RunaiStreamerError", runai_model_streamer.__all__)

    def test_is_a_value_error_with_the_code(self):
        try:
            raise RunaiStreamerError("message", FILE_ACCESS_ERROR_CODE)
        except ValueError as error:
            self.assertIsInstance(error, RunaiStreamerError)
            self.assertEqual(error.response_code, FILE_ACCESS_ERROR_CODE)
            self.assertEqual(str(error), "message")

    def test_survives_pickling(self):
        error = pickle.loads(pickle.dumps(RunaiStreamerError("message", TIMED_OUT_ERROR_CODE)))
        self.assertIsInstance(error, RunaiStreamerError)
        self.assertEqual(error.response_code, TIMED_OUT_ERROR_CODE)
        self.assertEqual(str(error), "message")


class TestBindingsRaiseTheCode(unittest.TestCase):
    """Every binding that fails on a native return code raises RunaiStreamerError carrying that code."""

    def setUp(self):
        self.dll = MagicMock()
        self.dll.fn_runai_response_str.return_value = "File access error"
        patcher = patch.object(libstreamer, "dll", self.dll)
        patcher.start()
        self.addCleanup(patcher.stop)

    def assert_raises_code(self, call, prefix):
        with self.assertRaises(RunaiStreamerError) as error:
            call()
        self.assertEqual(error.exception.response_code, FILE_ACCESS_ERROR_CODE)
        self.assertIsInstance(error.exception.response_code, int)
        self.assertTrue(str(error.exception).startswith(prefix), str(error.exception))

    def test_set_credentials(self):
        self.dll.fn_runai_set_credentials.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(lambda: runai_set_credentials(ctypes.c_void_p(0)),
                                "Could not set credentials in libstreamer due to: ")

    def test_start(self):
        self.dll.fn_runai_start.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(runai_start, "Could not open streamer in libstreamer due to: ")

    def test_request(self):
        self.dll.fn_runai_request.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(
            lambda: runai_request(ctypes.c_void_p(0), ["/no/such/file"], [1], [0], [8], [0]),
            "Could not send runai_request to libstreamer due to: ")

    def test_readers_per_mount(self):
        self.dll.fn_runai_fs_readers_per_mount.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(lambda: runai_fs_readers_per_mount(ctypes.c_void_p(0), ["/no/such/file"]),
                                "Could not read the readers per mount from libstreamer due to: ")

    def test_list_files(self):
        self.dll.fn_runai_list_files.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(
            lambda: runai_list_files(ctypes.c_void_p(0), "/no/such/dir", lambda path, size: None),
            "runai_list_files failed: ")


class _FailingStreamer:
    """Fails the header read with `error`, at the size read or at the body read."""

    def __init__(self, error, at_body):
        self.error = error
        self.at_body = at_body
        self.reads = 0

    def stream_files(self, *args, **kwargs):
        self.reads += 1

    def get_chunks(self):
        if self.at_body and self.reads == 1:
            return iter(())
        raise self.error


class TestHeaderReadErrorsKeepTheirType(unittest.TestCase):
    def test_errors_propagate_unchanged(self):
        for at_body in (False, True):
            for error in (TimeoutError("timed out"), OSError("disk"), RuntimeError("bug"),
                          RunaiStreamerError("native", FILE_ACCESS_ERROR_CODE)):
                with self.subTest(at_body=at_body, error=type(error).__name__):
                    fs = _FailingStreamer(error, at_body)
                    with self.assertRaises(type(error)) as raised:
                        SafetensorsMetadata.from_files(fs, ["model.safetensors"], None)
                    self.assertIs(raised.exception, error)


if __name__ == "__main__":
    unittest.main()
