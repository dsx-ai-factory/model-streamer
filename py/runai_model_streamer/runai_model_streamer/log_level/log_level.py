# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import logging
import os
from typing import Dict, Final

logger = logging.getLogger(__name__)

RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME: Final[str] = "RUNAI_STREAMER_LOG_LEVEL"
SPAM: Final[str] = "SPAM"


def _level_names() -> Dict[str, int]:
    # logging.getLevelNamesMapping is Python 3.11+; _nameToLevel is the dict it returns a copy of.
    if hasattr(logging, "getLevelNamesMapping"):
        return logging.getLevelNamesMapping()
    return dict(logging._nameToLevel)


PYTHON_LEVELS: Final[Dict[str, int]] = {
    SPAM: logging.DEBUG,  # a level of the native engine only; Python has no standard level below DEBUG
    **_level_names(),
}


def log_level_from_env(env_var: str, default: int = logging.INFO) -> int:
    """The Python log level named by env_var, in any case; default when it is unset, empty or unknown."""
    value = os.environ.get(env_var)
    if not value:
        return default
    level = PYTHON_LEVELS.get(value.upper())
    if level is None:
        logger.warning("Unknown %s %r, using %s", env_var, value, logging.getLevelName(default))
        return default
    return level
