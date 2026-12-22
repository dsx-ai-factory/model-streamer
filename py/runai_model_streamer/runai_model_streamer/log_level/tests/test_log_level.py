# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RUNAI_STREAMER_LOG_LEVEL as the Python package reads it.

The native engine reads the same variable on its own, and knows SPAM; Python's logging does not."""

import importlib
import logging
import unittest
from unittest.mock import patch

from runai_model_streamer.log_level import log_level
from runai_model_streamer.log_level.log_level import SPAM, get_log_level


class TestGetLogLevel(unittest.TestCase):
    def test_unset_or_empty_is_the_default_without_an_error(self):
        """`RUNAI_STREAMER_LOG_LEVEL= cmd` sets the variable empty: no level, not an unknown one."""
        for value in (None, ""):
            with self.subTest(value=value), patch.object(log_level.logger, "error") as error:
                self.assertEqual(get_log_level(value, logging.ERROR), logging.ERROR)
                error.assert_not_called()

    def test_level_names_in_any_case(self):
        for value, expected in [
            ("DEBUG", logging.DEBUG),
            ("warning", logging.WARNING),
            ("Error", logging.ERROR),
            ("critical", logging.CRITICAL),
        ]:
            with self.subTest(value=value):
                self.assertEqual(get_log_level(value), expected)

    def test_notset_leaves_the_level_to_the_parent_logger(self):
        """Logger.setLevel accepts NOTSET, so it stays a valid value."""
        self.assertEqual(get_log_level("notset"), logging.NOTSET)

    def test_spam_is_debug(self):
        self.assertEqual(get_log_level(SPAM.lower()), logging.DEBUG)

    def test_an_unknown_value_logs_an_error_and_is_the_default(self):
        with self.assertLogs(log_level.logger, logging.ERROR) as logs:
            level = get_log_level("verbose", logging.WARNING)
        self.assertEqual(level, logging.WARNING)
        self.assertEqual(logs.output, [f"ERROR:{log_level.logger.name}:Unknown log level 'verbose', using WARNING"])

    def test_an_unknown_value_names_the_setting_it_came_from(self):
        with self.assertLogs(log_level.logger, logging.ERROR) as logs:
            get_log_level("verbose", setting="SOME_LOG_LEVEL")
        self.assertEqual(logs.output, [f"ERROR:{log_level.logger.name}:Unknown SOME_LOG_LEVEL 'verbose', using INFO"])


class TestPythonLevels(unittest.TestCase):
    """PYTHON_LEVELS is built at import, so each test re-imports the module."""

    def tearDown(self):
        importlib.reload(log_level)

    def test_without_get_level_names_mapping(self):
        """Python 3.10 and older, which the oldest supported torch runs on."""
        with patch.dict(logging.__dict__):
            logging.__dict__.pop("getLevelNamesMapping", None)
            importlib.reload(log_level)
        self.assertEqual(log_level.PYTHON_LEVELS["WARN"], logging.WARNING)
        self.assertEqual(log_level.PYTHON_LEVELS["CRITICAL"], logging.CRITICAL)
        self.assertEqual(log_level.PYTHON_LEVELS[SPAM], logging.DEBUG)

    def test_spam_is_debug_even_if_the_host_registered_spam(self):
        with patch.dict(logging._nameToLevel), patch.dict(logging._levelToName):
            logging.addLevelName(5, SPAM)
            importlib.reload(log_level)
        self.assertEqual(log_level.PYTHON_LEVELS[SPAM], logging.DEBUG)

    def test_a_level_the_host_registered_is_known(self):
        with patch.dict(logging._nameToLevel), patch.dict(logging._levelToName):
            logging.addLevelName(25, "NOTICE")
            importlib.reload(log_level)
        self.assertEqual(log_level.PYTHON_LEVELS["NOTICE"], 25)


if __name__ == "__main__":
    unittest.main()
