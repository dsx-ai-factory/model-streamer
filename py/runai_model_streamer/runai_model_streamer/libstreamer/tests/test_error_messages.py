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
    NATIVE_LOG_HINT,
    TIMED_OUT_ERROR_CODE,
    RunaiStreamerResponseCodeException,
    runai_failure_reason,
    runai_fs_readers_per_mount,
    runai_list_files,
    runai_request,
    runai_response_str,
    runai_set_credentials,
    runai_start,
)
from runai_model_streamer.safetensors_streamer.safetensors_pytorch import SafetensorsMetadata


class _NativeMessages(unittest.TestCase):
    def setUp(self):
        self.dll = MagicMock()
        # The real binding declares restype c_char_p, so the native message arrives as bytes.
        self.dll.fn_runai_response_str.return_value = b"File access error"
        patcher = patch.object(libstreamer, "dll", self.dll)
        patcher.start()
        self.addCleanup(patcher.stop)


class TestRunaiStreamerResponseCodeException(_NativeMessages):
    def test_is_exported(self):
        self.assertIs(runai_model_streamer.RunaiStreamerResponseCodeException, RunaiStreamerResponseCodeException)
        self.assertIn("RunaiStreamerResponseCodeException", runai_model_streamer.__all__)

    def test_is_a_value_error_with_the_code_and_the_reason(self):
        try:
            raise RunaiStreamerResponseCodeException("prefix", FILE_ACCESS_ERROR_CODE)
        except ValueError as error:
            self.assertIsInstance(error, RunaiStreamerResponseCodeException)
            self.assertEqual(error.response_code, FILE_ACCESS_ERROR_CODE)
            self.assertEqual(str(error), f"prefix: File access error ({NATIVE_LOG_HINT})")

    def test_survives_pickling_without_repeating_the_reason(self):
        original = RunaiStreamerResponseCodeException("prefix", TIMED_OUT_ERROR_CODE)
        error = pickle.loads(pickle.dumps(original))
        self.assertIsInstance(error, RunaiStreamerResponseCodeException)
        self.assertEqual(error.response_code, TIMED_OUT_ERROR_CODE)
        self.assertEqual(str(error), str(original))

    def test_the_hint_names_the_log_variables(self):
        self.assertEqual(
            NATIVE_LOG_HINT,
            "set RUNAI_STREAMER_LOG_TO_STDERR=1 and RUNAI_STREAMER_LOG_LEVEL=DEBUG "
            "to see the underlying error in the streamer log")


class TestNativeErrorMessages(_NativeMessages):
    """Every binding that fails on a native return code raises RunaiStreamerResponseCodeException carrying that code,
    keeps the text before the colon unchanged, reports the native message as text, and points at the
    native log."""

    def assert_raises_code(self, call, prefix):
        with self.assertRaises(RunaiStreamerResponseCodeException) as error:
            call()
        message = str(error.exception)
        self.assertEqual(error.exception.response_code, FILE_ACCESS_ERROR_CODE)
        self.assertIsInstance(error.exception.response_code, int)
        self.assertEqual(message, f"{prefix}: {runai_failure_reason(FILE_ACCESS_ERROR_CODE)}")
        self.assertNotIn("b'", message)

    def test_response_str_returns_text(self):
        self.assertEqual(runai_response_str(FILE_ACCESS_ERROR_CODE), "File access error")
        self.dll.fn_runai_response_str.assert_called_once_with(FILE_ACCESS_ERROR_CODE)

    def test_response_str_accepts_text(self):
        self.dll.fn_runai_response_str.return_value = "File access error"
        self.assertEqual(runai_response_str(FILE_ACCESS_ERROR_CODE), "File access error")

    def test_failure_reason_adds_the_log_hint(self):
        self.assertEqual(runai_failure_reason(FILE_ACCESS_ERROR_CODE),
                         f"File access error ({NATIVE_LOG_HINT})")

    def test_set_credentials(self):
        self.dll.fn_runai_set_credentials.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(lambda: runai_set_credentials(ctypes.c_void_p(0)),
                                "Could not set credentials in libstreamer due to")

    def test_start(self):
        self.dll.fn_runai_start.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(runai_start, "Could not open streamer in libstreamer due to")

    def test_request(self):
        self.dll.fn_runai_request.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(
            lambda: runai_request(ctypes.c_void_p(0), ["/no/such/file"], [1], [0], [8], [0]),
            "Could not send runai_request to libstreamer due to")

    def test_readers_per_mount(self):
        self.dll.fn_runai_fs_readers_per_mount.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(lambda: runai_fs_readers_per_mount(ctypes.c_void_p(0), ["/no/such/file"]),
                                "Could not read the readers per mount from libstreamer due to")

    def test_list_files(self):
        self.dll.fn_runai_list_files.return_value = FILE_ACCESS_ERROR_CODE
        self.assert_raises_code(
            lambda: runai_list_files(ctypes.c_void_p(0), "/no/such/dir", lambda path, size: None),
            "runai_list_files failed")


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


class TestHeaderReadErrorsKeepTheirType(_NativeMessages):
    def test_errors_propagate_unchanged(self):
        for at_body in (False, True):
            for error in (TimeoutError("timed out"), OSError("disk"), RuntimeError("bug"),
                          RunaiStreamerResponseCodeException("native", FILE_ACCESS_ERROR_CODE)):
                with self.subTest(at_body=at_body, error=type(error).__name__):
                    fs = _FailingStreamer(error, at_body)
                    with self.assertRaises(type(error)) as raised:
                        SafetensorsMetadata.from_files(fs, ["model.safetensors"], None)
                    self.assertIs(raised.exception, error)


if __name__ == "__main__":
    unittest.main()
