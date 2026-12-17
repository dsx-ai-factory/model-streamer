# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""RUNAI_STREAMER_LOG_LEVEL as the Python package reads it.

The native engine reads the same variable on its own, and knows SPAM; Python's logging does not."""

import importlib
import logging
import os
import unittest
from unittest.mock import patch

from runai_model_streamer.log_level import log_level
from runai_model_streamer.log_level.log_level import (
    RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME,
    SPAM,
    set_level_from_env,
)


class TestSetLevelFromEnv(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop(RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME, None)
        self.parent = logging.getLogger(f"{__name__}.{self.id()}")
        self.target = self.parent.getChild("target")

    def _level(self, value=None, default=logging.INFO):
        if value is not None:
            os.environ[RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME] = value
        set_level_from_env(self.target, RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME, default)
        return self.target.level

    def test_unset_is_the_default(self):
        self.assertEqual(self._level(default=logging.ERROR), logging.ERROR)

    def test_empty_is_the_default(self):
        """`RUNAI_STREAMER_LOG_LEVEL= cmd` sets the variable empty: no level, not an unknown one."""
        self.assertEqual(self._level("", logging.ERROR), logging.ERROR)

    def test_level_names_in_any_case(self):
        for value, expected in [
            ("DEBUG", logging.DEBUG),
            ("warning", logging.WARNING),
            ("Error", logging.ERROR),
            ("critical", logging.CRITICAL),
        ]:
            with self.subTest(value=value):
                self.assertEqual(self._level(value), expected)

    def test_spam_is_debug(self):
        self.assertEqual(self._level(SPAM.lower()), logging.DEBUG)

    def test_an_unknown_value_warns_and_is_the_default(self):
        with self.assertLogs(self.target, logging.WARNING) as logs:
            level = self._level("verbose", logging.INFO)
        self.assertEqual(level, logging.INFO)
        self.assertEqual(
            logs.output,
            [f"WARNING:{self.target.name}:Unknown {RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME} 'verbose', using INFO"],
        )

    def test_the_warning_is_not_dropped_by_an_inherited_level(self):
        """The target has no level of its own yet, so it inherits ERROR until the default is set."""
        records = []
        handler = logging.Handler()
        handler.emit = records.append
        self.parent.addHandler(handler)  # not assertLogs, which would replace the ERROR level under test
        self.parent.propagate = False
        self.parent.setLevel(logging.ERROR)
        self._level("verbose")
        self.assertEqual([record.levelno for record in records], [logging.WARNING])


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
