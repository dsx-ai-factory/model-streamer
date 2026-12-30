# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2026 Hari
# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-FileCopyrightText: Copyright (c) 2026 Muqi Li
# SPDX-FileCopyrightText: Copyright (c) 2026 Deepak Jain
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Collection, Dict, FrozenSet, Iterator, List, Optional, Tuple
from collections import Counter
from collections.abc import Mapping
import torch
import glob
import os
import fcntl
import shutil
import logging
import humanize
from timeit import default_timer as timer

from runai_model_streamer.file_streamer import FileChunks

from runai_model_streamer.distributed_streamer import DistributedStreamer

import runai_model_streamer.safetensors_streamer.safetensors_pytorch as safetensors_pytorch

from runai_model_streamer.s3_utils.s3_utils import (
    S3Credentials,
    is_s3_path,
    is_gs_path,
    is_azure_path,
    s3_glob,
    s3_pull_files,
    gcs_glob,
    gcs_pull_files,
    azure_glob,
    azure_pull_files,
)

logger = logging.getLogger(__name__)

SAFETENSORS_PATTERN = "*.safetensors"

def list_safetensors(path: str, s3_credentials : Optional[S3Credentials] = None) -> List[str]:
    """
    List all safetensors files in the given path, sorted.
    This function is not recursive.
    """
    if is_s3_path(path):
        files = s3_glob(path, [SAFETENSORS_PATTERN], s3_credentials)
    elif is_gs_path(path):
        files = gcs_glob(path, [SAFETENSORS_PATTERN])
    elif is_azure_path(path):
        files = azure_glob(path, [SAFETENSORS_PATTERN])
    else:
        # A real directory is matched literally, so a name holding [ or ] is not read as a pattern.
        # Anything else is left as a pattern, so a wildcard directory still expands.
        directory = glob.escape(path) if os.path.isdir(path) else path
        files = glob.glob(os.path.join(directory, SAFETENSORS_PATTERN))

    return sorted(files)

def pull_files(model_path: str,
                dst: str,
                allow_pattern: Optional[List[str]] = None,
                ignore_pattern: Optional[List[str]] = None,
                s3_credentials : Optional[S3Credentials] = None) -> None:
    """
    Recursively download files from an s3://, gs:// or az:// prefix to the local directory dst.

    All file types are included by default. If supplied, allow_pattern selects matching
    object keys and ignore_pattern excludes matches from that selection.
    """
    if is_s3_path(model_path):
        return s3_pull_files(model_path, dst, allow_pattern, ignore_pattern, s3_credentials)
    if is_gs_path(model_path):
        return gcs_pull_files(model_path, dst, allow_pattern, ignore_pattern)
    if is_azure_path(model_path):
        return azure_pull_files(model_path, dst, allow_pattern, ignore_pattern)
    raise NotImplementedError("pull files is not implemented for file system paths")

class ObjectStorageModel:
    """
    Process-safe, idempotent wrapper for downloading model files from object storage.

    Multiple processes calling pull_files() concurrently with the same dst will
    serialize via a file lock. The first process downloads; the rest wait and skip
    (sentinel-based idempotency).

    Use as a context manager. The sentinel is written and the lock is released on
    clean exit. If an exception is raised inside the block the lock is still released
    but the sentinel is NOT written, so the next process will retry the download.

    Locking mechanism:
        Uses fcntl.flock, which is supported on Linux only (not Windows).
        The lock file is placed at dst + ".lock".

        Supported: multiple processes on the same machine, whether dst is a local
        disk or a network-mounted filesystem (NFS, EFS, etc.) — the kernel manages
        the lock locally.

        Not supported: processes on different machines sharing the same dst over
        a network filesystem. fcntl.flock does not provide reliable cross-host
        locking on NFS (NFSv3 and earlier silently ignore it; NFSv4 depends on
        mount options and server support).

    Example::

        with ObjectStorageModel(model_path=url, dst=cache_dir) as obj:
            obj.pull_files(allow_pattern=["*.safetensors"])
            obj.pull_files(ignore_pattern=["*.safetensors"])
    """

    SENTINEL_NAME = ".runai_complete"

    def __init__(
        self,
        model_path: str,
        dst: str,
        s3_credentials: Optional[S3Credentials] = None,
    ) -> None:
        if not (is_s3_path(model_path) or is_gs_path(model_path) or is_azure_path(model_path)):
            raise ValueError(
                f"model_path {model_path!r} is not a supported object storage path "
                "(expected s3://, gs://, or az://)"
            )
        self.dir = dst.rstrip("/") or "/"
        self._model_path = model_path if model_path.endswith("/") else model_path + "/"
        self._s3_credentials = s3_credentials
        self._lock_path = self.dir + ".lock"
        self._sentinel = os.path.join(self.dir, self.SENTINEL_NAME)
        self._lock_file = None
        os.makedirs(os.path.dirname(self.dir) or ".", exist_ok=True)
        self._lock_file = open(self._lock_path, "a")
        try:
            fcntl.flock(self._lock_file, fcntl.LOCK_SH)  # shared: fast path for already-downloaded
            if os.path.exists(self._sentinel):
                self._skip = True
            else:
                # Release SH before requesting EX. Direct SH→EX promotion can
                # deadlock if two processes both try to upgrade simultaneously:
                # each blocks waiting for the other to release its SH, and
                # neither ever runs again. flock(2) does not detect this cycle.
                # Re-check sentinel after acquiring EX since another process may
                # have completed the download in the gap.
                fcntl.flock(self._lock_file, fcntl.LOCK_UN)
                fcntl.flock(self._lock_file, fcntl.LOCK_EX)
                if os.path.exists(self._sentinel):
                    self._skip = True
                    # Downgrade to SH: no further writes needed, allowing other
                    # waiting processes to proceed in parallel rather than serialize.
                    fcntl.flock(self._lock_file, fcntl.LOCK_SH)
                else:
                    self._skip = False
                    if os.path.exists(self.dir):
                        shutil.rmtree(self.dir)
                    os.makedirs(self.dir, exist_ok=True)
        except BaseException:
            # BaseException (not Exception) is intentional: KeyboardInterrupt and
            # SystemExit must also release the lock, otherwise sibling processes
            # waiting on flock will block indefinitely after a Ctrl+C or SIGTERM.
            if self._lock_file is not None:
                fcntl.flock(self._lock_file, fcntl.LOCK_UN)
                self._lock_file.close()
            raise

    def pull_files(
        self,
        allow_pattern: Optional[List[str]] = None,
        ignore_pattern: Optional[List[str]] = None,
    ) -> None:
        if self._skip:
            return
        pull_files(self._model_path, self.dir, allow_pattern, ignore_pattern, self._s3_credentials)

    def __del__(self) -> None:
        # Use getattr in case __init__ raised before self._lock_file was assigned.
        lock_file = getattr(self, '_lock_file', None)
        if lock_file is not None and not lock_file.closed:
            try:
                fcntl.flock(lock_file, fcntl.LOCK_UN)
            finally:
                lock_file.close()

    def __enter__(self) -> ObjectStorageModel:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> bool:
        try:
            if exc_type is None and not self._skip:
                downloaded = [f for f in os.listdir(self.dir) if f != self.SENTINEL_NAME]
                if not downloaded:
                    raise RuntimeError(
                        f"No files were downloaded to {self.dir!r} — "
                        "verify that the model path is correct"
                    )
                try:
                    with open(self._sentinel, "w"):
                        pass
                except OSError as exc:
                    raise RuntimeError(
                        f"Failed to write download sentinel {self._sentinel!r}: {exc}"
                    ) from exc
        finally:
            lock_file = getattr(self, '_lock_file', None)
            if lock_file is not None:
                try:
                    fcntl.flock(lock_file, fcntl.LOCK_UN)
                finally:
                    lock_file.close()
        return False


@dataclass(frozen=True)
class TensorsSelection:
    """Which tensors to load, and which dim-0 rows of them."""

    include: Optional[Collection[str]] = None
    exclude: Optional[Collection[str]] = None
    slices: Optional[Mapping[str, Tuple[int, int]]] = None

    def __post_init__(self) -> None:
        if self.include is not None and self.exclude is not None:
            raise ValueError("Cannot specify both 'include' and 'exclude'")
        # str satisfies Collection[str] structurally, so `in` would silently become substring matching.
        if self.include is not None:
            if isinstance(self.include, str) or len(self.include) == 0:
                raise ValueError(
                    "'include' must be a non-empty collection of names, not a str "
                    "(pass None to load every tensor)"
                )
            object.__setattr__(self, "include", frozenset(self.include))
        if self.exclude is not None:
            if isinstance(self.exclude, str) or len(self.exclude) == 0:
                raise ValueError(
                    "'exclude' must be a non-empty collection of names, not a str "
                    "(pass None to exclude nothing)"
                )
            object.__setattr__(self, "exclude", frozenset(self.exclude))
        if self.slices is not None:
            if not isinstance(self.slices, Mapping) or len(self.slices) == 0:
                raise ValueError(
                    "'slices' must be a non-empty mapping of name to (start_row, end_row)"
                )
            normalized_slices: Dict[str, Tuple[int, int]] = {}
            for name, bounds in self.slices.items():
                if not (
                    isinstance(name, str)
                    and isinstance(bounds, (tuple, list))
                    and len(bounds) == 2
                    and all(isinstance(row, int) and not isinstance(row, bool) for row in bounds)
                    and 0 <= bounds[0] <= bounds[1]
                ):
                    raise ValueError(f"Invalid slice for {name!r}: {bounds!r}")
                normalized_slices[name] = (bounds[0], bounds[1])
            excluded_slices = sorted(
                name for name in normalized_slices if not self.should_load(name)
            )
            if excluded_slices:
                raise ValueError(
                    f"Sliced tensor names are excluded by the active tensor filter: {excluded_slices}"
                )
            object.__setattr__(self, "slices", MappingProxyType(normalized_slices))

    @property
    def active_filter(self) -> Optional[FrozenSet[str]]:
        return self.include if self.include is not None else self.exclude

    @property
    def is_unfiltered(self) -> bool:
        return self.include is None and self.exclude is None and self.slices is None

    def should_load(self, name: str) -> bool:
        if self.include is not None:
            return name in self.include
        return name not in (self.exclude or ())

    def get_row_range(self, name: str) -> Optional[Tuple[int, int]]:
        """The (start_row, end_row) to load, or None for the whole tensor."""
        if self.slices is None:
            return None
        return self.slices.get(name)


class SafetensorsStreamer:
    def __init__(self) -> None:
        self.file_streamer = DistributedStreamer()
        self.files_to_tensors_metadata = {}
        self.total_size = 0
        self.device_str = None
        self.start_time = None
        # Tensors this session had to copy because their address was unusable for their dtype. Per
        # session, not per module: a process can load two models, and a threaded consumer would lose
        # increments to a shared counter.
        self.unaligned_copies = 0

    def __enter__(self) -> SafetensorsStreamer:
        self.file_streamer.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        return self.file_streamer.__exit__(exc_type, exc_value, traceback)

    def _log_throughput(self) -> None:
        # The session-level throughput: one SafetensorsStreamer session may drive several FileStreamer
        # requests (memory-limited chunking today, concurrent submissions with the ring buffer), so the
        # overall figure belongs here, not in FileStreamer. Emitted from get_tensors() completion (active
        # consumption) rather than __exit__, which under the vllm generator loader can run at interpreter
        # shutdown after the logging handlers are torn down (record silently dropped).
        if self.start_time is None:
            # stream_files() never ran, so there is nothing to report. A throughput log must never raise
            # (it would break get_tensors()), so bail out instead of computing timer() - None.
            return
        size = self.total_size
        elapsed_time = timer() - self.start_time
        throughput = size / elapsed_time if elapsed_time > 0 else 0
        logger.info(
            f"[RunAI Streamer] Overall time to stream {humanize.naturalsize(size, binary=True)} of all files to {self.device_str}: {round(elapsed_time, 2)}s, {humanize.naturalsize(throughput, binary=True)}/s"
        )
        # Only when it happened. A zero every load would train the reader to skip the line, which is
        # the one case where it carries information.
        if self.unaligned_copies:
            logger.debug(
                f"[RunAI Streamer] Copied {self.unaligned_copies} tensor(s) whose address their dtype "
                f"could not use"
            )

    @staticmethod
    def _validate_matched_names(
        expected_names: Collection[str],
        matched_names: List[str],
        label: str,
    ) -> None:
        # A name only counts as unknown if it matched in NONE of the files, so dedupe across all
        # of them first.
        matched_set = set(matched_names)

        missing = set(expected_names) - matched_set
        if missing:
            raise ValueError(f"{label} not found in checkpoint: {sorted(missing)}")

        # Only pay for finding which names collided when the gate actually trips.
        if len(matched_set) != len(matched_names):
            counts = Counter(matched_names)
            duplicates = sorted(name for name, count in counts.items() if count > 1)
            raise ValueError(
                f"{label} matched tensors that appear in more than one file: {duplicates}"
            )

    def stream_file(
            self,
            path: str,
            s3_credentials : Optional[S3Credentials] = None,
            device: Optional[str] = "cpu",
            is_distributed: bool = False,
            tensor_names: Optional[Collection[str]] = None,
            owned: bool = True,
            memory_limit: Optional[int] = None,
            exclude_tensor_names: Optional[Collection[str]] = None,
            tensor_slices: Optional[Mapping[str, Tuple[int, int]]] = None,
        ) -> None:
        # By keyword, so that adding a parameter to stream_files cannot silently shift these into the
        # wrong slots. is_distributed and owned are both bools, so a shift would still run.
        return self.stream_files(
            [path],
            s3_credentials=s3_credentials,
            device=device,
            is_distributed=is_distributed,
            tensor_names=tensor_names,
            owned=owned,
            memory_limit=memory_limit,
            exclude_tensor_names=exclude_tensor_names,
            tensor_slices=tensor_slices,
        )


    def stream_files(
            self,
            paths: List[str],
            s3_credentials : Optional[S3Credentials] = None,
            device: Optional[str] = "cpu",
            is_distributed: bool = False,
            tensor_names: Optional[Collection[str]] = None,
            owned: bool = True,
            memory_limit: Optional[int] = None,
            exclude_tensor_names: Optional[Collection[str]] = None,
            tensor_slices: Optional[Mapping[str, Tuple[int, int]]] = None,
        ) -> None:
        """Stream the tensors of one or more safetensors files.

        With is_distributed=True, every rank must supply the same paths, including
        duplicates. The order may differ because the paths are sorted before loading.

        owned=True, the default, gives every yielded tensor to the caller: it stays valid for as
        long as the caller holds it, so there is no need to copy one in order to keep it.

        owned=False yields views into buffers the streamer reuses, so each must be consumed before
        the iteration advances. Retaining one then reads whatever was written next, silently.

        exclude_tensor_names skips the named tensors during this stream (mutually exclusive with
        tensor_names). An empty collection, an unknown name, or an excluded name appearing in more
        than one file raises ValueError.

        tensor_slices maps tensor name -> (start_row, end_row) along dimension 0 so only that
        contiguous row range is fetched from storage. An empty mapping, an unknown or filtered-out
        key, or a sliced name appearing in more than one file raises ValueError.

        Alignment is not under this flag, and nor is a device destination without distributed
        streaming - see docs/src/usage.md.

        memory_limit is the bytes of host ring for this process. It overrides
        RUNAI_STREAMER_MEMORY_LIMIT, is never divided between processes, and is floored at the
        largest tensor in the request. None keeps the environment variable or the default.
        """
        selection = TensorsSelection(
            include=tensor_names,
            exclude=exclude_tensor_names,
            slices=tensor_slices,
        )

        if is_distributed:
            # Every rank turns this list's ORDER into FileChunks ids, and the ranks then exchange
            # tensors by that id without ever comparing their lists. Two ranks that enumerated the
            # directory differently would hold different files behind one id, and the weights would
            # be wrong with nothing raised. Callers reach here from glob, which does not sort.
            #
            # Not under the ordering flag: the ranks have to agree whether or not the yield is
            # ordered. A single process reading for itself needs no agreement, so its order is left
            # exactly as the caller gave it.
            #
            # Not a yield order either. Ranks broadcast one batch each per round, so the tensors a
            # caller sees are interleaved by rank whatever this list's order is.
            paths = sorted(paths)

        self.files_to_tensors_metadata = {}
        self.total_size = 0
        self.device_str = device
        self.unaligned_copies = 0

        file_stream_requests: List[FileChunks] = []

        # Start the throughput clock here, right before the first submission: prepare_request issues the
        # metadata reads (the first submissions), so the measurement spans first submission -> last response.
        self.start_time = timer()

        safetensors_metadatas = safetensors_pytorch.prepare_request(
            self.file_streamer, paths, s3_credentials, discover_ranks=is_distributed,
            memory_limit=memory_limit, device=device,
        )
        prepare_elapsed = timer() - self.start_time
        if prepare_elapsed >= 1.0:
            logger.info(
                f"[RunAI Streamer] Prepared headers for {len(paths)} file(s) to {device} in {prepare_elapsed:.2f}s"
            )

        # Every name matching active_filter or slices, WITH duplicates - tracked across all files
        # so unknown names and cross-file duplicates are caught before streaming starts.
        matched_filter_names: Optional[List[str]] = (
            [] if selection.active_filter is not None else None
        )
        matched_slice_names: Optional[List[str]] = [] if selection.slices is not None else None

        for i in range(len(paths)):
            (file_offset, tensors_metadata, tensor_sizes) = safetensors_metadatas[i]
            path = paths[i]

            if selection.is_unfiltered:
                self.files_to_tensors_metadata[i] = tensors_metadata
                self.total_size += sum(tensor_sizes)
                file_stream_requests.append(FileChunks.contiguous(i, path, file_offset, tensor_sizes))
                continue

            if matched_filter_names is not None:
                matched_filter_names.extend(
                    tm.name for tm in tensors_metadata if tm.name in selection.active_filter
                )

            # Filtered or sliced tensors may have gaps between them, so compute each one's
            # absolute file offset directly instead of the cumulative walk FileChunks.contiguous() does.
            kept_metadata = []
            kept_offsets = []
            kept_sizes = []
            for tm in tensors_metadata:
                if not selection.should_load(tm.name):
                    continue
                row_range = selection.get_row_range(tm.name)
                if row_range is not None:
                    out_tm, rel_offset, byte_size = tm.slice_dim0(*row_range)
                    matched_slice_names.append(tm.name)
                    abs_offset = file_offset + rel_offset
                else:
                    out_tm = tm
                    abs_offset = file_offset + tm.offsets.start
                    byte_size = tm.get_bytesize()
                kept_metadata.append(out_tm)
                kept_offsets.append(abs_offset)
                kept_sizes.append(byte_size)

            self.files_to_tensors_metadata[i] = kept_metadata
            self.total_size += sum(kept_sizes)
            file_stream_requests.append(FileChunks(i, path, kept_offsets, kept_sizes))

        if selection.active_filter is not None:
            self._validate_matched_names(
                selection.active_filter, matched_filter_names, "Filtered tensor names"
            )
        if selection.slices is not None:
            self._validate_matched_names(
                selection.slices, matched_slice_names, "Sliced tensor names"
            )

        self.file_streamer.stream_files(
            file_stream_requests,
            credentials=s3_credentials,
            device=device,
            is_distributed=is_distributed,
            owned=owned,
            discover_ranks=is_distributed,
            memory_limit=memory_limit,
        )
        self._log_ring()

    def _log_ring(self) -> None:
        """Report the ring once per load, at the session boundary.

        Here rather than where the ring is built, for two reasons. The rank: a distributed load builds
        one ring per rank, and FilesRequestsIteratorWithBuffer cannot know which rank it is, so at INFO
        it would emit N unattributable copies. And the count: stream_files runs three times per load,
        twice for the safetensors metadata (`1 x 8 Bytes`), so only this one describes the model read.

        Worth INFO at all because the depth is DERIVED - from the limit, the ranks on the node and the
        largest tensor - not taken from the setting, so a ring clamped to one buffer is otherwise
        indistinguishable from the configured four, and they perform very differently. A failure to
        report must never break a load, hence the broad except."""
        try:
            ring = self.file_streamer.ring_info()
            if ring is None:
                return
            rank, num_buffers, buffer_size, label = ring
            logger.info(
                f"[RunAI Streamer] Rank {rank}: {label} ring {num_buffers} x "
                f"{humanize.naturalsize(buffer_size, binary=True)} = "
                f"{humanize.naturalsize(num_buffers * buffer_size, binary=True)} "
                f"for {humanize.naturalsize(self.total_size, binary=True)} in {len(self.files_to_tensors_metadata)} file(s)"
            )
        except Exception:
            logger.debug("[RunAI Streamer] could not report the ring", exc_info=True)

    def get_tensors(self) -> Iterator[Tuple[str, torch.Tensor]]:
        for file_index, ready_chunk_index, buffer in self.file_streamer.get_chunks():
            tensor_metadata = self.files_to_tensors_metadata[file_index][ready_chunk_index]

            # Copied BEFORE the dtype view, and on the uint8 buffer: a copy afterwards would already
            # have had to interpret the address this is here to avoid. Only what has to be copied is,
            # so a model whose tensors all sit where their dtypes can use them pays nothing.
            if safetensors_pytorch.requires_alignment_copy(buffer, tensor_metadata):
                buffer = buffer.clone()
                self.unaligned_copies += 1

            tensor = safetensors_pytorch.create_torch_tensor(buffer, tensor_metadata)

            # AUTHORITATIVE, where the check above only decides whether to copy. Making the copy
            # aligned relies on the allocator handing back a suitably aligned block, which is an
            # implementation detail of torch and not a promise to us. Verified rather than assumed, so
            # the day it stops holding is a failed load and not a model that is quietly wrong.
            element_size = tensor_metadata.get_element_size()
            if tensor.data_ptr() % element_size:
                raise ValueError(
                    f"Tensor '{tensor_metadata.name}' is at {tensor.data_ptr():#x}, which "
                    f"{tensor_metadata.dtype} cannot be read from ({element_size}-byte elements)"
                )

            yield tensor_metadata.name, tensor

        # All tensors delivered (the underlying get_chunks() is exhausted). Log the session throughput here,
        # during active consumption while the logging system is still alive.
        self._log_throughput()
