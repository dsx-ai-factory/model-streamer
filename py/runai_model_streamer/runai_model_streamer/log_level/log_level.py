# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
import logging
import os
from typing import Dict, Final

RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME: Final[str] = "RUNAI_STREAMER_LOG_LEVEL"
SPAM: Final[str] = "SPAM"


def _level_names() -> Dict[str, int]:
    # logging.getLevelNamesMapping is Python 3.11+; _nameToLevel is the dict it returns a copy of.
    if hasattr(logging, "getLevelNamesMapping"):
        return logging.getLevelNamesMapping()
    return dict(logging._nameToLevel)


PYTHON_LEVELS: Final[Dict[str, int]] = {
    **_level_names(),
    # SPAM is a level of the native engine only; Python has no standard level below DEBUG.
    # Last, so that a level a host registered under the same name does not replace it.
    SPAM: logging.DEBUG,
}


def set_level_from_env(target: logging.Logger, env_var: str, default: int = logging.INFO) -> None:
    """Set target's level from env_var, a level name in any case; default when it is unset, empty or unknown."""
    value = os.environ.get(env_var)
    level = PYTHON_LEVELS.get(value.upper()) if value else default
    target.setLevel(default if level is None else level)
    # After setLevel: a level target inherited, such as ERROR, would otherwise drop the warning.
    if level is None:
        target.warning("Unknown %s %r, using %s", env_var, value, logging.getLevelName(default))
