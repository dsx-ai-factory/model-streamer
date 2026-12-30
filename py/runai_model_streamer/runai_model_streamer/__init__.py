# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

from runai_model_streamer.safetensors_streamer.safetensors_streamer import (
    SafetensorsStreamer,
    ObjectStorageModel,
    list_safetensors,
    pull_files,
)
from runai_model_streamer.file_streamer.file_streamer import FileStreamer
from runai_model_streamer.file_streamer.requests_iterator import FileChunks
from runai_model_streamer.distributed_streamer.distributed_streamer import DistributedStreamer
from runai_model_streamer.libstreamer.libstreamer import RunaiStreamerResponseCodeException
from runai_model_streamer.log_level.log_level import (
    RUNAI_STREAMER_LOG_LEVEL_ENV_VAR_NAME as _LOG_LEVEL_ENV_VAR_NAME,
    get_log_level as _get_log_level,
)

import os
import sys
import logging

__all__ = [
    "SafetensorsStreamer",
    "ObjectStorageModel",
    "DistributedStreamer",
    "FileStreamer",
    "FileChunks",
    "list_safetensors",
    "pull_files",
    "RunaiStreamerResponseCodeException",
]

_logger = logging.getLogger(__name__)

# Honor RUNAI_STREAMER_LOG_TO_STDERR for the Python logs too - the C++ core already routes its own logs to
# stderr on this flag. Without a handler here, the runai_model_streamer logger has none, so under hosts like
# vllm (which configure only their own logger namespace, not root) our INFO records hit logging's WARNING-only
# lastResort and are dropped. Attaching our own stderr handler and disabling propagation makes the Python logs
# appear on stderr and avoids double-logging if the host also configures a root handler. Gated on the flag so
# that, when it is unset, we keep relying on the host's logging config (no behavior change).
if os.environ.get("RUNAI_STREAMER_LOG_TO_STDERR") == "1" and not any(
    getattr(h, "_runai_stderr_handler", False) for h in _logger.handlers
):
    _handler = logging.StreamHandler(sys.stderr)
    _handler._runai_stderr_handler = True   # marker so a re-import does not add a second handler
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    _logger.addHandler(_handler)
    _logger.propagate = False

# After the handler is attached, so that RUNAI_STREAMER_LOG_TO_STDERR=1 shows the error for an unknown level.
_log_level_value = os.environ.get(_LOG_LEVEL_ENV_VAR_NAME)
_logger.setLevel(_get_log_level(_log_level_value, setting=_LOG_LEVEL_ENV_VAR_NAME))
# Public since 0.15.1: keep its values, even where they differ from _logger.level, for compatibility.
logger_level = (_log_level_value or logging.getLevelName(_logger.level)).upper()
