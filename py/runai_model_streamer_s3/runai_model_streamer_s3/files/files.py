# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Upbound Inc.
# SPDX-License-Identifier: Apache-2.0

from typing import Optional, List, Tuple
from runai_model_streamer_s3.credentials.credentials import get_credentials, S3Credentials, RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR
import fnmatch
import logging
import os
import queue
import re
import boto3
from boto3.exceptions import RetriesExceededError
from boto3.s3.transfer import TransferConfig, create_transfer_manager
from botocore import UNSIGNED
from botocore.config import Config
from s3transfer.exceptions import RetriesExceededError as S3TransferRetriesExceededError
from s3transfer.subscribers import BaseSubscriber
import posixpath

RUNAI_STREAMER_OBJ_CONCURRENCY_ENV_VAR = "RUNAI_STREAMER_OBJ_CONCURRENCY"
RUNAI_STREAMER_CONCURRENCY_ENV_VAR = "RUNAI_STREAMER_CONCURRENCY"
# Match the native object storage defaults in cpp/streamer/impl/config/config/config.h.
DEFAULT_DOWNLOAD_CONCURRENCY = 8
MAX_DOWNLOAD_CONCURRENCY = 1024
# A single download_file call gets this many transfer threads by default.
_BOTO3_TRANSFER_THREADS = TransferConfig().max_concurrency
# What std::stoul accepts when the whole string must be consumed, as utils/env/env.cc parses these variables.
_C_WHITESPACE = " \t\n\v\f\r"
_STOUL = re.compile(r"[ \t\n\v\f\r]*\+?([0-9]+)")
_ULONG_MAX = 2**64 - 1
# A manager's download() blocks once 128 (CRT) or 1000 (classic) downloads are unfinished, and a failure that
# arrives meanwhile waits unseen. pull_files waits for a slot itself instead, so it sees failures at once.
_MAX_PENDING_DOWNLOADS = 128

_logger = logging.getLogger(__name__)


def _build_client_config(max_pool_connections: Optional[int] = None) -> Optional[Config]:
    config_kwargs = {}
    if max_pool_connections is not None:
        config_kwargs["max_pool_connections"] = max_pool_connections
    if os.getenv("RUNAI_STREAMER_S3_USE_VIRTUAL_ADDRESSING", "1") == "0":
        config_kwargs["s3"] = {"addressing_style": "path"}
    if os.getenv(RUNAI_STREAMER_S3_UNSIGNED_ENV_VAR, "0") == "1":
        config_kwargs["signature_version"] = UNSIGNED
    return Config(**config_kwargs) if config_kwargs else None

def _endpoint_url(credentials: Optional[S3Credentials]) -> Optional[str]:
    """Return the credentials endpoint in the form boto3 accepts, or None to use the configured or default endpoint.

    An empty endpoint counts as unset. An endpoint without a scheme gets https://, the native client's default.
    """
    endpoint = credentials.endpoint if credentials else None
    if not endpoint:
        return None
    if "://" not in endpoint:
        return f"https://{endpoint}"
    return endpoint

def _explicit_client_kwargs(credentials: Optional[S3Credentials]) -> dict:
    """Return the explicit credentials and region for a client created without a boto3 session.

    Like the native client, the access key, secret and token are used only when both the key and the secret are set;
    otherwise boto3 falls back to its default credential chain.
    """
    kwargs = {}
    if credentials is None:
        return kwargs
    if credentials.access_key_id and credentials.secret_access_key:
        kwargs["aws_access_key_id"] = credentials.access_key_id
        kwargs["aws_secret_access_key"] = credentials.secret_access_key
        if credentials.session_token:
            kwargs["aws_session_token"] = credentials.session_token
    if credentials.region_name:
        kwargs["region_name"] = credentials.region_name
    return kwargs

def _build_s3_client(credentials: Optional[S3Credentials], max_pool_connections: Optional[int] = None):
    session, _ = get_credentials(credentials)
    client_config = _build_client_config(max_pool_connections)
    endpoint_url = _endpoint_url(credentials)
    if session is None:
        return boto3.client("s3", config=client_config, endpoint_url=endpoint_url,
                            **_explicit_client_kwargs(credentials))
    return session.client("s3", config=client_config, endpoint_url=endpoint_url)

def glob(path: str, allow_pattern: Optional[List[str]] = None, credentials: Optional[S3Credentials] = None) -> List[str]:
    s3 = _build_s3_client(credentials)
    if not path.endswith("/"):
        path = f"{path}/"
    bucket_name, _, keys = list_files(s3,
                                       path=path,
                                       allow_pattern=allow_pattern)
    return [f"s3://{bucket_name}/{key}" for key in keys]

def pull_files(model_path: str,
                dst: str,
                allow_pattern: Optional[List[str]] = None,
                ignore_pattern: Optional[List[str]] = None,
                credentials: Optional[S3Credentials] = None,) -> None:
    concurrency = max(_download_concurrency(), _BOTO3_TRANSFER_THREADS)
    # The transfer manager's submission threads make HeadObject calls on the same pool as the request threads.
    s3 = _build_s3_client(credentials,
                          max_pool_connections=concurrency + TransferConfig().max_submission_concurrency)

    if not model_path.endswith("/"):
        model_path = model_path + "/"

    bucket_name, base_dir, files = list_files(s3, model_path,
                                                allow_pattern,
                                                ignore_pattern,
                                                recursive = True)
    if len(files) == 0:
        return

    destinations = _destinations(dst, base_dir, files)
    for directory in {os.path.dirname(destination_file) for _, destination_file in destinations}:
        os.makedirs(directory, exist_ok=True)

    done = queue.Queue()
    pending = 0
    with create_transfer_manager(s3, TransferConfig(max_concurrency=concurrency)) as manager:
        for file, destination_file in destinations:
            while pending == _MAX_PENDING_DOWNLOADS or not done.empty():
                _result(done.get())
                pending -= 1
            manager.download(bucket_name, file, destination_file, subscribers=[_QueueWhenDone(done)])
            pending += 1
        for _ in range(pending):
            _result(done.get())

def _destinations(dst: str, base_dir: str, files: List[str]) -> List[Tuple[str, str]]:
    """Return each key with its checked local path, before any download starts."""
    destinations = []
    keys_by_destination = {}
    for file in files:
        destination_file = _safe_destination_path(dst, base_dir, file)
        if destination_file in keys_by_destination:
            raise ValueError(f"object keys {keys_by_destination[destination_file]!r} and {file!r} "
                             f"both map to {destination_file!r}")
        keys_by_destination[destination_file] = file
        destinations.append((file, destination_file))
    return destinations

def _result(future):
    """Return the transfer's result, raising boto3's RetriesExceededError as download_file does."""
    try:
        return future.result()
    except S3TransferRetriesExceededError as e:
        raise RetriesExceededError(e.last_exception) from e

class _QueueWhenDone(BaseSubscriber):
    def __init__(self, done: queue.Queue):
        self._done = done

    def on_done(self, future, **kwargs):
        self._done.put(future)

def _download_concurrency() -> int:
    """Return the object storage concurrency, resolved and checked as the native object storage reads do."""
    for name in (RUNAI_STREAMER_OBJ_CONCURRENCY_ENV_VAR, RUNAI_STREAMER_CONCURRENCY_ENV_VAR):
        raw = os.getenv(name)
        if raw is not None:
            return _to_concurrency(name, raw)
    return DEFAULT_DOWNLOAD_CONCURRENCY

def _to_concurrency(name: str, raw: str) -> int:
    if raw.lstrip(_C_WHITESPACE).startswith("-"):
        raise ValueError(f"{name}={raw} is negative, and must be a count")
    match = _STOUL.fullmatch(raw)
    if match is None or int(match.group(1)) > _ULONG_MAX:
        raise ValueError(f"Failed parsing string '{raw}' as an integer")
    value = int(match.group(1))
    if value == 0:
        raise ValueError("object storage concurrency must be a positive number")
    if value > MAX_DOWNLOAD_CONCURRENCY:
        _logger.warning("Value %d from %s is above the limit of %d and is capped to it. Each unit costs an OS "
                        "thread and its own I/O resources", value, name, MAX_DOWNLOAD_CONCURRENCY)
        return MAX_DOWNLOAD_CONCURRENCY
    return value

def list_files(
        s3,
        path: str,
        allow_pattern: Optional[List[str]] = None,
        ignore_pattern: Optional[List[str]] = None,
        recursive: bool = False
) -> Tuple[str, str, List[str]]:
    parts = removeprefix(path, 's3://').split('/')
    bucket_name = parts[0]
    
    # Reconstruct the prefix
    prefix = '/'.join(parts[1:]).rstrip('/')

    if prefix:
        # This ensures a trailing slash without double-slashing
        prefix = posixpath.join(prefix, '')

    paginator = s3.get_paginator('list_objects_v2')

    op_parameters = {
        'Bucket': bucket_name,
        'Prefix': prefix,
    }

    if not recursive:
        # delimiter='/' so list is not recursive  
        op_parameters['Delimiter'] = '/'

    paths = []
    for page in paginator.paginate(**op_parameters):
        # Contents is a list of files (no folders)
        if 'Contents' in page:
            for obj in page['Contents']:
                paths.append(obj['Key'])

    # Filter logic remains the same
    paths = _filter_ignore(paths, ["*/"])
    if allow_pattern is not None:
        paths = _filter_allow(paths, allow_pattern)

    if ignore_pattern is not None:
        paths = _filter_ignore(paths, ignore_pattern)

    return bucket_name, prefix, paths

def _filter_allow(paths: List[str], patterns: List[str]) -> List[str]:
    return [
        path for path in paths if any(
            fnmatch.fnmatch(path, pattern) for pattern in patterns)
    ]

def _filter_ignore(paths: List[str], patterns: List[str]) -> List[str]:
    return [
        path for path in paths
        if not any(fnmatch.fnmatch(path, pattern) for pattern in patterns)
    ]

def _safe_destination_path(dst: str, base_dir: str, file: str) -> str:
    prefix = base_dir if base_dir == "" or base_dir.endswith("/") else base_dir + "/"
    if not file.startswith(prefix):
        raise ValueError(f"object key {file!r} does not start with expected prefix {prefix!r}")
    relative = file[len(prefix):].lstrip("/")
    dst_real = os.path.realpath(dst)
    destination_file = os.path.realpath(os.path.join(dst_real, relative))
    if os.path.commonpath([dst_real, destination_file]) != dst_real:
        raise ValueError(f"refusing to write outside destination directory: {file!r}")
    return destination_file

def removeprefix(s: str, prefix: str) -> str:
    if s.startswith(prefix):
        return s[len(prefix):]
    return s
