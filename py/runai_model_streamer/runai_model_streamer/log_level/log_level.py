# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import logging
from typing import Dict, Final, Optional

RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME: Final[str] = "RUNAI_STREAMER_LOG_LEVEL"
SPAM: Final[str] = "SPAM"

logger = logging.getLogger(__name__)


def _level_names() -> Dict[str, int]:
    # TODO: use only logging.getLevelNamesMapping (Python 3.11+) once Python 3.10 and older are no longer supported.
    if hasattr(logging, "getLevelNamesMapping"):
        return logging.getLevelNamesMapping()
    return dict(logging._nameToLevel)


PYTHON_LEVELS: Final[Dict[str, int]] = {
    **_level_names(),
    # SPAM is a level of the native engine only; Python has no standard level below DEBUG.
    # Last, so that a level a host registered under the same name does not replace it.
    SPAM: logging.DEBUG,
}


def get_log_level(log_level: Optional[str], default: int = logging.INFO, name: str = "log level") -> int:
    """The level for log_level, a level name in any case; default if unset, empty or unknown (unknown logs an error naming name)."""
    if not log_level:
        return default
    if (level := PYTHON_LEVELS.get(log_level.upper())) is None:
        logger.error("Unknown %s %r, using %s", name, log_level, logging.getLevelName(default))
        return default
    return level
