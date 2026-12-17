# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

import ctypes
import unittest
from unittest.mock import MagicMock, patch

from runai_model_streamer.libstreamer import libstreamer
from runai_model_streamer.libstreamer.libstreamer import (
    FILE_ACCESS_ERROR_CODE,
    NATIVE_LOG_HINT,
    runai_failure_reason,
    runai_fs_readers_per_mount,
    runai_list_files,
    runai_request,
    runai_response_str,
    runai_set_credentials,
    runai_start,
)


class TestNativeErrorMessages(unittest.TestCase):
    """Every binding that raises on a failed native call reports the native message as text, keeps
    the text before the colon unchanged, and points at the native log."""

    def setUp(self):
        self.dll = MagicMock()
        # The real binding declares restype c_char_p, so the native message arrives as bytes.
        self.dll.fn_runai_response_str.return_value = b"File access error"
        patcher = patch.object(libstreamer, "dll", self.dll)
        patcher.start()
        self.addCleanup(patcher.stop)

    def assert_reported(self, error, prefix):
        message = str(error.exception)
        self.assertTrue(message.startswith(prefix + ": "), message)
        self.assertNotIn("b'", message)
        self.assertIn("File access error", message)
        self.assertIn(NATIVE_LOG_HINT, message)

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
        with self.assertRaises(ValueError) as error:
            runai_set_credentials(ctypes.c_void_p(0))
        self.assert_reported(error, "Could not set credentials in libstreamer due to")

    def test_start(self):
        self.dll.fn_runai_start.return_value = FILE_ACCESS_ERROR_CODE
        with self.assertRaises(ValueError) as error:
            runai_start()
        self.assert_reported(error, "Could not open streamer in libstreamer due to")

    def test_request(self):
        self.dll.fn_runai_request.return_value = FILE_ACCESS_ERROR_CODE
        with self.assertRaises(ValueError) as error:
            runai_request(ctypes.c_void_p(0), ["/no/such/file"], [1], [0], [8], [0])
        self.assert_reported(error, "Could not send runai_request to libstreamer due to")

    def test_readers_per_mount(self):
        self.dll.fn_runai_fs_readers_per_mount.return_value = FILE_ACCESS_ERROR_CODE
        with self.assertRaises(ValueError) as error:
            runai_fs_readers_per_mount(ctypes.c_void_p(0), ["/no/such/file"])
        self.assert_reported(error, "Could not read the readers per mount from libstreamer due to")

    def test_list_files(self):
        self.dll.fn_runai_list_files.return_value = FILE_ACCESS_ERROR_CODE
        with self.assertRaises(ValueError) as error:
            runai_list_files(ctypes.c_void_p(0), "/no/such/dir", lambda path, size: None)
        self.assert_reported(error, "runai_list_files failed")


if __name__ == "__main__":
    unittest.main()
