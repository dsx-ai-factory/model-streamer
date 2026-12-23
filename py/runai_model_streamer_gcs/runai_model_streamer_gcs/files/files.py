# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2026 Dustin Luong
# SPDX-FileCopyrightText: Copyright (c) 2026 Ankit Gala
# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

from typing import Optional, List, Tuple
from runai_model_streamer_gcs.credentials.credentials import get_credentials

import concurrent.futures
import fnmatch
import os
from google.cloud import storage
from pathlib import Path
import posixpath

# Bounds the number of blob downloads in flight in pull_files. Models with many
# shards are latency-bound when downloaded one at a time.
_MAX_CONCURRENT_DOWNLOADS = 8

def _create_client() -> storage.client.Client:
    credentials = get_credentials()
    return storage.Client(credentials = credentials.gcp_credentials())

def glob(path: str, allow_pattern: Optional[List[str]] = None) -> List[str]:
    gcs = _create_client()

    if not path.endswith("/"):
        path = f"{path}/"
    bucket_name, _, keys = list_files(gcs,
                                      path=path,
                                      allow_pattern=allow_pattern)
    return [f"gs://{bucket_name}/{key}" for key in keys]

def pull_files(model_path: str,
                dst: str,
                allow_pattern: Optional[List[str]] = None,
                ignore_pattern: Optional[List[str]] = None) -> None:
    gcs = _create_client()

    if not model_path.endswith("/"):
        model_path = model_path + "/"

    bucket_name, base_dir, files = list_files(gcs, model_path,
                                                allow_pattern,
                                                ignore_pattern,
                                                recursive = True)
    if len(files) == 0:
        return

    bucket = gcs.bucket(bucket_name)

    # Validate every destination before downloading anything, so a bad key
    # leaves nothing behind.
    destinations = [_safe_destination_path(dst, base_dir, file) for file in files]
    for destination_file in destinations:
        os.makedirs(Path(destination_file).parent, exist_ok=True)

    # Keys such as "a//b" and "a/b" map to the same file. The last-listed key
    # wins, and only it is downloaded, so two workers never write one file.
    last_key_for_destination = dict(zip(destinations, files))
    downloads = [(bucket.blob(file), destination_file)
                 for destination_file, file in last_key_for_destination.items()]
    _download_concurrently(downloads, min(_MAX_CONCURRENT_DOWNLOADS, len(downloads)))

def _download_concurrently(downloads: List[Tuple[storage.Blob, str]], workers: int) -> None:
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
        futures = []
        # Cancel in finally, so a failed download and an interrupt (Ctrl-C) both stop the queued downloads.
        try:
            for blob, destination_file in downloads:
                futures.append(executor.submit(blob.download_to_filename, destination_file))
            for future in concurrent.futures.as_completed(futures):
                future.result()
        finally:
            for future in futures:
                future.cancel()

def list_files(
        gcs: storage.client.Client,
        path: str,
        allow_pattern: Optional[List[str]] = None,
        ignore_pattern: Optional[List[str]] = None,
        recursive: bool = False
) -> Tuple[str, str, List[str]]:
    parts = removeprefix(path, 'gs://').split('/')
    bucket_name = parts[0]
    
    # Reconstruct the prefix
    prefix = '/'.join(parts[1:]).rstrip('/')

    if prefix:
        # This ensures a trailing slash without double-slashing
        prefix = posixpath.join(prefix, '')

    bucket = gcs.bucket(bucket_name)

    # Use delimiter to control recursion
    # delimiter='/' stops at the next folder level
    delimiter = '/' if not recursive else None
    
    blobs = bucket.list_blobs(prefix=prefix, delimiter=delimiter)
    paths = [blob.name for blob in blobs]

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
