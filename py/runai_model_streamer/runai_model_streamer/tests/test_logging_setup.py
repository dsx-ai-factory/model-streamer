# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import importlib
import io
import logging
import os
import sys
import unittest
from unittest.mock import patch

import runai_model_streamer
from runai_model_streamer.log_level.log_level import RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME as LOG_LEVEL

LOG_TO_STDERR = "RUNAI_STREAMER_LOG_TO_STDERR"


class TestLoggingSetup(unittest.TestCase):
    """The package logger as configured at import from RUNAI_STREAMER_LOG_LEVEL and RUNAI_STREAMER_LOG_TO_STDERR."""

    def setUp(self):
        self.logger = logging.getLogger(runai_model_streamer.__name__)
        self.addCleanup(self._restore_logger, self.logger.level, list(self.logger.handlers), self.logger.propagate)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(LOG_LEVEL, None)
        os.environ.pop(LOG_TO_STDERR, None)

    def _restore_logger(self, level, handlers, propagate):
        self.logger.setLevel(level)
        self.logger.handlers[:] = handlers
        self.logger.propagate = propagate

    def _import(self, **env):
        os.environ.update(env)
        importlib.reload(runai_model_streamer)

    def _import_expecting_no_warning(self, **env):
        records = []
        handler = logging.Handler(logging.WARNING)
        handler.emit = records.append
        self.logger.setLevel(logging.WARNING)
        self.logger.addHandler(handler)
        try:
            self._import(**env)
        finally:
            self.logger.removeHandler(handler)
        self.assertEqual(records, [])

    def _stderr_handlers(self):
        return [h for h in self.logger.handlers if getattr(h, "_runai_stderr_handler", False)]

    def test_default_level_is_info(self):
        for env in ({}, {LOG_LEVEL: ""}):
            with self.subTest(env=env):
                self._import_expecting_no_warning(**env)
                self.assertEqual(self.logger.level, logging.INFO)

    def test_spam_maps_to_debug(self):
        self._import_expecting_no_warning(**{LOG_LEVEL: "spam"})
        self.assertEqual(self.logger.level, logging.DEBUG)

    def test_logger_level_is_the_value_as_set(self):
        for value, expected in [(None, "INFO"), ("", "INFO"), ("debug", "DEBUG"), ("warn", "WARN"), ("spam", "SPAM")]:
            with self.subTest(value=value):
                os.environ.pop(LOG_LEVEL, None)
                self._import(**({} if value is None else {LOG_LEVEL: value}))
                self.assertEqual(runai_model_streamer.logger_level, expected)

    def test_logger_level_of_an_unknown_value_is_the_value_as_set(self):
        with self.assertLogs(self.logger, logging.ERROR):
            self._import(**{LOG_LEVEL: "verbose"})
        self.assertEqual(runai_model_streamer.logger_level, "VERBOSE")

    def test_the_log_level_helpers_are_not_public_names_of_the_package(self):
        for name in ("get_log_level", "RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME"):
            with self.subTest(name=name):
                self.assertFalse(hasattr(runai_model_streamer, name))

    def test_unknown_level_logs_an_error_and_uses_info(self):
        with self.assertLogs(self.logger, logging.WARNING) as logs:
            self._import(**{LOG_LEVEL: "verbose"})
            level = self.logger.level  # read here: assertLogs restores the old level on exit
        self.assertEqual(level, logging.INFO)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelno, logging.ERROR)
        self.assertIn(f"Unknown {LOG_LEVEL} 'verbose'", logs.output[0])

    def test_unknown_level_error_reaches_the_stderr_handler(self):
        self.logger.handlers[:] = []
        self.logger.setLevel(logging.ERROR)  # left by an earlier import; must not drop the error
        with patch("sys.stderr", new_callable=io.StringIO) as stderr:
            self._import(**{LOG_LEVEL: "verbose", LOG_TO_STDERR: "1"})
        # The handler's format, not logging's lastResort output, which is the bare message.
        self.assertRegex(stderr.getvalue(), rf"\[ERROR\] Unknown {LOG_LEVEL} 'verbose', using INFO")

    def test_no_stderr_handler_without_the_flag(self):
        self.logger.handlers[:] = []
        for value in (None, "0", "true"):
            with self.subTest(value=value):
                if value is not None:
                    os.environ[LOG_TO_STDERR] = value
                self._import()
                self.assertEqual(self._stderr_handlers(), [])

    def test_stderr_flag_adds_a_stderr_handler_and_stops_propagation(self):
        self.logger.handlers[:] = []
        self.logger.propagate = True
        self._import(**{LOG_TO_STDERR: "1"})
        handlers = self._stderr_handlers()
        self.assertEqual(len(handlers), 1)
        self.assertIs(handlers[0].stream, sys.stderr)
        self.assertFalse(self.logger.propagate)

    def test_reimport_with_the_stderr_flag_keeps_one_handler(self):
        self.logger.handlers[:] = []
        self._import(**{LOG_TO_STDERR: "1"})
        self._import(**{LOG_TO_STDERR: "1"})
        self.assertEqual(len(self._stderr_handlers()), 1)


if __name__ == "__main__":
    unittest.main()
