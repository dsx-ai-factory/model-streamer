# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Hari
# SPDX-FileCopyrightText: Copyright (c) 2026 Ishan
# SPDX-FileCopyrightText: Copyright (c) 2026 Polisetty V R K Jyothendra Varma
# SPDX-FileCopyrightText: Copyright (c) 2026 Muqi Li
# SPDX-FileCopyrightText: Copyright (c) 2026 Sandeep Vijayarao
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from collections import deque
from typing import Any, Callable, Deque, Dict, List, Iterator, NamedTuple, Optional, Set, Tuple
import torch
import torch.distributed as dist
import copy
import os
from datetime import timedelta
import socket
import threading

from runai_model_streamer.file_streamer import (
    FileStreamer,
    FileChunks,
)

from runai_model_streamer.file_streamer.file_streamer import host_or_device, resolve_device

from runai_model_streamer.file_streamer.device_support import device_support

from runai_model_streamer.torch_device.torch_device import (
    OUT_OF_MEMORY_ERROR,
    can_measure_device_memory,
    device_free_memory,
)

from runai_model_streamer.file_streamer.requests_iterator import (
    RunaiStreamerMemoryLimitException,
    device_ring_budget,
    device_ring_floor,
    device_ring_sizing,
    SlotBounds,
    RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME,
    RUNAI_STREAMER_DEVICE_MEMORY_FRACTION_ENV_VAR_NAME,
    RUNAI_STREAMER_DEVICE_MEMORY_LIMIT_ENV_VAR_NAME,
    RUNAI_STREAMER_DEVICE_RING_MIN_TOTAL_GIB_ENV_VAR_NAME,
    RUNAI_STREAMER_DEVICE_RING_SLOTS_ENV_VAR_NAME,
    DEFAULT_MEMORY_LIMIT_STRING,
)

from runai_model_streamer.distributed_streamer.distribution_source import (
    EmptyDistributionSource,
    Filled,
    SlotRange,
)

from runai_model_streamer.distributed_streamer.prediction import (
    predicted_slots,
)

from runai_model_streamer.distributed_streamer.staged_source import (
    StagedDistributionSource,
)

from runai_model_streamer.distributed_streamer.direct_source import (
    DirectDistributionSource,
)

from runai_model_streamer.distributed_streamer.partition import (
    partition,
    partition_for_rank,
    get_total_number_of_chunks,
    get_partition_policy,
    log_partition_info,
    log_rank_span_info,
)

from runai_model_streamer.s3_utils.s3_utils import (
    S3Credentials,
)

from timeit import default_timer as timer

import logging
import humanize

logger = logging.getLogger(__name__)

def metadata_rows(file_stream_requests: List[FileChunks]) -> int:
    """How many ranges one metadata tensor must be able to describe.

    EVERY RANGE IN THE REQUEST. A slot cannot hold more than the share it is filled from, and a
    share cannot hold more than the whole list - so this bounds any slot without modelling how the
    ranges pack. A height derived from the packing would be a second copy of a rule that has
    already drifted once, and it would fail mid-load, with the collective already posted.

    Every rank computes it from the same list, which is what makes the broadcast shapes match. At
    32 bytes a row it costs about 2.4 MiB for a model of 76 thousand ranges, against a staging
    buffer of at least a gibibyte."""
    return max(1, sum(len(file_chunks.sizes) for file_chunks in file_stream_requests))


SENT_RING_BOUNDS = SlotBounds()
"""The bounds a sent ring is built with, and so the bounds its size must be chosen under.

NO RANGE CAP. A cap belongs to a metadata tensor's height, and nothing describes a predicted slot -
every rank works the layout out instead. Capping here would end a slot before its bytes ran out, so
the group would broadcast more slots, each one part empty.

ONE VALUE for the sizing, the prediction and the ring. They were separate parameters, and the
sizing read only the byte budget - so it chose a slot the row cap could never fill."""

DIST_BUFFER_ALIGNMENT = 512
"""What a staging buffer's START is aligned to, not its contents.

The ranges inside are packed one after another, so whether one can be read as its dtype follows
from its own offset. A buffer starting at an odd address would make that follow from wherever torch
allocated instead, and every range would be copied."""
DEFAULT_BUFFER_MIN_BYTESIZE = 1024 * 1024 * 1024


def host_memory_limit(memory_limit: Optional[int], max_chunk: int) -> Optional[int]:
    """A caller's memory_limit for this process's host ring, floored at the largest range.

    -1 (unlimited) and 0 (largest range) are modes and pass through unchanged."""
    if memory_limit is None or memory_limit <= 0:
        return memory_limit
    return max(memory_limit, max_chunk or 0)


def dist_buffer_bytesize(max_chunk: int) -> int:
    """One staging buffer: the minimum, or the largest chunk if that is bigger.

    TESTS ONLY may lower the minimum. It is what gives the gate in set_is_distributed its slack:
    the free memory that gate compares against is read before the first collective, so it does not
    yet show the NCCL communicator. A gibibyte per buffer leaves room for that and more. Lowered,
    the threshold falls to about max_chunk and the communicator stops being small beside it."""
    minimum = int(os.environ.get("RUNAI_STREAMER_DIST_BUFFER_MIN_BYTESIZE", str(DEFAULT_BUFFER_MIN_BYTESIZE)))
    return max(minimum, max_chunk)


def is_global_distribution() -> bool:
    """Whether the ranks distribute across the whole job, rather than within each node."""
    return int(os.environ.get("RUNAI_STREAMER_DIST_GLOBAL", "0")) == 1


DEFAULT_OVERLAP_HOLD = 4
OVERLAP_POLL_SECONDS = 0.005


def overlap_copies(min_free_bytes: Optional[int], file_stream_requests: List[FileChunks],
                   agreed: Optional["AgreedRing"]) -> int:
    """Extra slots to copy out of the ring before the group is ready, capped by device_ring_budget."""
    wanted = DEFAULT_OVERLAP_HOLD - 1
    if wanted <= 0 or min_free_bytes is None or agreed is None or agreed.buffer_size <= 0:
        return 0
    budget = device_ring_budget(min_free_bytes, file_stream_requests)
    room = budget // agreed.buffer_size - agreed.num_buffers - agreed.receive_buffers
    return max(0, min(wanted, room))


class GroupLost(Exception):
    """Raised when the group is lost after this rank already yielded some of its own tensors."""

    def __init__(self, delivered: Set[Tuple[int, int]]) -> None:
        super().__init__(f"distribution group lost after {len(delivered)} tensor(s) handed over")
        self.delivered = delivered


def aligned_device_buffer(bytesize: int, device: torch.device) -> torch.Tensor:
    """One device buffer whose START is aligned, over-allocated so the slice still has room.

    EVERY buffer a rank receives into comes from here. An offset means the same thing in a sender's
    buffer and in a receiver's copy only while both begin on the same remainder, and torch's
    allocator is not asked to promise that."""
    raw = torch.empty(bytesize + DIST_BUFFER_ALIGNMENT, dtype=torch.uint8, device=device)
    return raw[(-raw.data_ptr()) % DIST_BUFFER_ALIGNMENT:]


def allocate_dist_staging(max_chunk: int, device: torch.device, rows: int,
                          receive_bytesize: Optional[int] = None,
                          send_buffer: bool = True) -> Tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Every device allocation the broadcast loop makes: the staging buffers and two metadata tensors.

    Each staging buffer is over-allocated by DIST_BUFFER_ALIGNMENT and sliced to the first aligned
    address, so the same offset lands on the same remainder in BOTH buffers - which is what a
    receiving rank relies on to read a sender's layout.

    receive_bytesize is what the LARGEST sender will broadcast, which is the slot size where the
    ranks send their ring slots. It defaults to this rank's own staging size, which is right only
    while every rank stages.

    send_buffer is False for a rank that sends its ring slots: it has nothing to stage through, and
    the buffer would be a device allocation nothing ever writes to.

    dist_device_bytes_required() measures THIS function, and a test allocates from it and compares, so
    the free-memory check cannot disagree with the allocation about how many buffers there are."""
    buffer_bytesize = dist_buffer_bytesize(max_chunk)
    receive_bytesize = buffer_bytesize if receive_bytesize is None else receive_bytesize

    def staging(bytesize: int) -> torch.Tensor:
        return aligned_device_buffer(bytesize, device)

    def metadata() -> torch.Tensor:
        # One row per range, plus row 0 for the count.
        return torch.zeros(rows + 1, 4, dtype=torch.int64, device=device)

    send = staging(buffer_bytesize) if send_buffer else None
    return send, staging(receive_bytesize), metadata(), metadata()


def dist_device_bytes_required(max_chunk: int, rows: int) -> int:
    """What allocate_dist_staging() takes on the device WHEN THE RANKS STAGE.

    It is the gate in set_is_distributed, which runs before the group has a slot shape, so it cannot
    describe a rank that sends its ring slots: that rank allocates no send buffer, sizes its receive
    buffer from the agreed slot, and takes a device ring on top that this never counted. What bounds
    THAT rank is device_ring_budget, out of which agreed_slot_shape reserves the buffers it receives
    into - two where depth can pay for them, one where it cannot.

    So this stays the STAGED figure. On the direct path it is not even conservative: that rank
    receives into a buffer the size of the agreed slot, which is at least the largest range, while
    this counts dist_buffer_bytesize(max_chunk). The gate runs before the group has a slot shape,
    so it cannot know the real figure; what bounds that rank is device_ring_budget instead."""
    staging = dist_buffer_bytesize(max_chunk) + DIST_BUFFER_ALIGNMENT
    metadata = (rows + 1) * 4 * 8      # int64
    return 2 * staging + 2 * metadata


DEFAULT_BROADCAST_TIMEOUT = timedelta(seconds=600)

# GLOO-BACKED PROCESS GROUPS ARE CACHED FOR THE LIFE OF THE PROCESS, and that is a fix, not an
# optimization. gloo's group teardown can block inside the DESTRUCTOR waiting on the peer's sockets
# - after a matched barrier, and silently, since a destructor cannot raise - and a teardown that
# races a peer has been seen to corrupt the rank's TCPStore client, after which every group the rank
# tries to create fails with "Socket Timeout" no matter how long the timeout. Creating and
# destroying groups per stream rolled those dice on every load (and on every distributed test);
# reusing one group per topology and timeout takes teardown off the healthy path entirely. The
# topology cannot change within a torch job, so a cached group never goes stale - only a POISONED
# one, whose stream failed, is evicted and retired (see release_group), because its pairs may
# already be closed.
#
# ONLY gloo groups are cached. A device-backed group (nccl, xccl) holds a communicator on the
# device - about 630 MiB per rank on a B200 - taken during the load, BEFORE vLLM measures free
# memory for the KV cache; keeping it would shrink the cache for the life of the server. Its
# teardown is not gloo's, so destroying it per stream is safe, as master always did - PROVIDED the
# backend was named at creation: a group created without backend= copies the default group's
# backend map, which can be {cpu: gloo, cuda: nccl}, and then the "device" group owns a gloo
# backend whose teardown is the hazard above. See _new_distribution_groups.
#
# HIT OR MISS must be decided identically on every rank, because creating a group is a collective: a
# rank that misses while its peers hit waits for them until the timeout. The key components are
# job-global (the rank layout, the timeout env var) - and eviction, which is rank-local knowledge,
# is reconciled by the vote in cached_or_created before any entry is reused.
_topology_cache: Optional[Tuple[int, int, List[List[int]]]] = None
_group_cache: Dict[Tuple, Any] = {}

# The default process group the caches belong to. "The life of the process" above really means the
# life of the JOB: a process that destroys the default group and initializes a new one may come back
# with a different layout, and groups of the dead job must not serve the new one.
_cache_job: Any = None

# A group build runs on its own thread: without the lock the job could change between its check of
# _cache_job and the write that check allows. Never held across a collective, which can block.
_job_lock = threading.Lock()


def _caches_for_this_job() -> Any:
    """Reset the caches when the default process group has changed since they were filled, and
    return the current job's token.

    Called before every cache read. Comparison is by identity: init_process_group builds a new
    default group object, so a cache filled under another one belongs to a dead job. The dead job's
    groups are retired, not dropped, for the reason _retire gives. The returned token lets
    INSTANCE state - a discovered layout, a held distribution group - make the same staleness
    check, since an instance can outlive the job it was filled under just as the module can."""
    global _cache_job, _topology_cache
    current = dist.group.WORLD if dist.is_initialized() else None
    with _job_lock:
        if current is _cache_job:
            return current
        for key in list(_group_cache):
            if key != ("retired",):
                _retire(_group_cache.pop(key))
        _topology_cache = None
        _cache_job = current
    return current


class _JobChanged(RuntimeError):
    """The job a group was being built for is gone."""


def _require_job(job: Any) -> None:
    """Raise unless job is still the current one. Unlike _caches_for_this_job, safe on a build's thread."""
    # Both: the default group can be replaced before any load has switched the caches to it.
    live = dist.group.WORLD if dist.is_initialized() else None
    if job is not _cache_job or job is not live:
        raise _JobChanged("the default process group changed while a distribution group was being built")


# The job whose discovery machinery failed; a sentinel no job token ever is, until then. See
# _lose_distribution for why this is a one-way door for the job rather than a retry.
_distribution_lost_for_job: Any = object()


def _distribution_is_lost() -> bool:
    """Whether a discovery-machinery collective failed earlier in THIS job."""
    return dist.is_initialized() and dist.group.WORLD is _distribution_lost_for_job


# Not None, which is the token of a process with no default group.
_CURRENT_JOB: Any = object()


def _lose_distribution(job: Any = _CURRENT_JOB) -> None:
    """A discovery-group operation failed during discovery, a cache vote or a header exchange. Distribution
    stays OFF for the remainder of this job: set_is_distributed falls back to plain streaming,
    which posts no collectives and cannot hang.

    Deliberately NOT a retry path. A vote can fail on one rank after succeeding on a peer - gloo
    lets the peer complete once this rank's contribution is in, while this rank times out on the
    return leg - and recovery cannot be re-synchronized afterwards: torch consumes its
    group-creation ordinal BEFORE constructing a group and a failure does not restore it, so ranks
    that failed DIFFERENTLY hold mismatched ordinals and can never meet in a later new_group. Any
    rediscovery promise would be false.

    The rank that observes the failure falls back WITHIN its current load: the callers of the
    discovery and group-creation collectives catch the raise and stream plainly (see
    DistributedStreamer.stream_files and set_is_distributed). A rank that did not observe it
    times out ONCE against the missing peer - in its vote, in group creation, or in the stream's
    collectives - and lands here too; a timeout caught before the stream falls back within that
    load as well, while one inside the stream fails that load and every LATER load falls back. A
    new init_process_group is a new job: the token no longer matches, and streaming distributes
    again.

    job is the one the failed operation belonged to. A build can outlive its job, and its failure
    says nothing about the job that followed, so it leaves that job's state alone."""
    global _topology_cache, _distribution_lost_for_job
    with _job_lock:
        if job is not _CURRENT_JOB and job is not _cache_job:
            return
        # Mark lost before popping discovery so concurrent readers never see discovery missing while lost is still False.
        _distribution_lost_for_job = _cache_job
        discovery = _group_cache.pop(("discovery",), None)
        if discovery is not None:
            _retire(discovery)
        _topology_cache = None


def _has_discovery_group() -> bool:
    _caches_for_this_job()
    return _group_cache.get(("discovery",)) is not None


def _retire(entry: Any) -> None:
    """Keep a reference to a group (or list of them) that must never be used again.

    Deliberately a leak: dropping the last reference runs gloo's destructor, which is the blocking,
    store-corrupting teardown this module exists to avoid (see _group_cache). A retired group costs
    its sockets until the process ends, and retirement only happens after a failed stream, so the
    cost is bounded by failures."""
    _group_cache.setdefault(("retired",), []).append(entry)


_abandoned_builds: List[_GroupBuilder] = []


def _reap_abandoned_builds() -> None:
    """Release finished abandoned builds on the caller thread without blocking on running ones."""
    still_running: List[_GroupBuilder] = []
    while _abandoned_builds:
        build = _abandoned_builds.pop(0)
        if build.done():
            build.release_abandoned()
        else:
            still_running.append(build)
    _abandoned_builds.extend(still_running)


def _wait_for_abandoned_builds() -> None:
    """Wait for this job's abandoned builds so every rank creates groups in the same order, and destroy their device groups."""
    _reap_abandoned_builds()
    if _distribution_is_lost():
        return
    current = _caches_for_this_job()
    other_jobs: List[_GroupBuilder] = []
    while _abandoned_builds:
        build = _abandoned_builds[0]
        # A dead job's build starts no further group once the job has changed, and may block until its own timeout.
        if build.job is not current and not build.done():
            other_jobs.append(_abandoned_builds.pop(0))
            continue
        if not build.done():
            logger.info("[RunAI Streamer][Distributed] waiting for the group build of an earlier load "
                        "that failed, so every rank creates its groups in the same order")
            build.wait()
        _abandoned_builds.pop(0)
        build.release_abandoned()
    _abandoned_builds.extend(other_jobs)


def write_metadata_rows(metadata: torch.Tensor, ranges: List[SlotRange]) -> None:
    """Describe a filled slot for the ranks that will receive it.

    The row is [file, index, SIZE, OFFSET], which is not SlotRange's field order: broadcast() reads
    the size from column 2 and the offset from column 3. Row 0 carries the count.
    """
    if len(ranges) + 1 > metadata.shape[0]:
        # Raised before anything is written. Half a row set is worse than none: the collective is
        # posted either way, and the receivers decode whatever got there.
        raise ValueError(
            f"{len(ranges)} ranges need {len(ranges) + 1} metadata rows, and this tensor has "
            f"{metadata.shape[0]}"
        )

    metadata[0, 0] = len(ranges)
    if ranges:
        # ONE TENSOR FOR THE WHOLE BLOCK. A tensor built per row is a construction and a copy each
        # time, and a slot can carry tens of thousands of rows - and on a device metadata tensor
        # each of those copies is its own transfer.
        rows = torch.tensor([(r.file_id, r.range_index, r.size, r.offset) for r in ranges],
                            dtype=metadata.dtype)
        metadata[1:len(ranges) + 1].copy_(rows)


class AgreedRing(NamedTuple):
    """What the group agreed to build on every rank.

    buffer_size is the only part every rank must match: it is the broadcast unit and an input to the
    layout each rank computes for its peers. Depth and the receive count are local, and a rank that
    cannot afford what was agreed may lower either on its own."""

    buffer_size: int
    num_buffers: int
    receive_buffers: int

    @property
    def shape(self) -> Tuple[int, int]:
        """What stream_files takes: the ring, without the buffers received into."""
        return (self.buffer_size, self.num_buffers)


def agreed_slot_shape(min_free_bytes: Optional[int],
                      file_stream_requests: List[FileChunks],
                      bounds: SlotBounds = SENT_RING_BOUNDS) -> Optional[AgreedRing]:
    """The ring every rank of the group will send from, with what it receives into, or None when no
    ring fits.

    NO COLLECTIVE OF ITS OWN. It is a pure function of values that are already equal on every rank:
    the smallest free memory in the group, which get_min_device_free_memory has agreed, and the
    whole file list, which is the caller's request. Agreement comes from identical inputs, not from
    another reduction - and a second reduction would be a second place for the ranks to disagree.

    THE WHOLE LIST, never this rank's share. A share is floored by the largest range IN IT, so two
    ranks would answer differently. And the size is what a RECEIVER allocates too, so it has to hold
    the largest range any sender will broadcast - which only the whole list knows.

    THE SAME LIST. Not in the same order, any more: the size comes from the largest range and the
    total, and neither moves when the list is shuffled. It used to be packed in list order to score
    a candidate depth, which made ORDER part of the contract between ranks.

    NO CALLER-NAMED DEPTH anywhere on this path. A rank that chose its own would wait on
    collectives its peers never post, and the device ring no longer takes one from anybody: its
    depth is the two slots that let reading and sending overlap.

    EVERY INPUT IS READ PER RANK, and four of them still move the answer: the ring's minimum total
    and slot count, which say what the data asks for, and the device memory limit and its fraction,
    which only ever LOWER it. A rank given different ones sizes differently, which is what
    check_the_group_agreed is for.

    min_free_bytes may be None, where no agreement was reached - a group whose device torch cannot
    measure, or one not using a device backend at all. There is then no ring to agree on, and the
    answer is None.

    ONE SLOT OF THE BUDGET IS NOT THE RING'S. A rank that sends its slots also receives its peers',
    into a buffer of the same size, and get_chunks allocates that AFTER stream_files has already
    taken the ring. Sizing the ring to the whole budget would leave nothing for it, and the failure
    would be a raw allocation error on some ranks while the others wait in the collective.

    THE SLOT PAYS FOR IT, down to the largest range, and the depth only when the slot cannot. Two
    slots is the least that can overlap - the library refills a slot only once the collective has
    handed it back - and losing that is the one cliff both models measure, while a slot somewhat
    below what the data asked for is flat over a wide range. Shrinking is safe because every rank
    computes this from the same numbers and so shrinks together; what would break a peer is one
    rank alone choosing a different size.

    A one slot ring is still right when the stream fits inside it - there is nothing to overlap
    there - and it is still better than the host path when it does not. The host path copies every
    range, so what a single slot costs is the overlap, not the device ring. A caller that asks for a
    depth of 1 is taken at its word.
    """
    # TWO TO RECEIVE INTO, so a transfer lands while the clones out of the one before it still run.
    # Asked for as part of the shape, not reserved out of it afterwards: a reservation that shrank
    # a shape already chosen is a second solver, and the two disagree.
    for receive_buffers in (2, 1):
        shape = device_ring_sizing(min_free_bytes, file_stream_requests, bounds,
                                   extra_slots=receive_buffers)
        if shape is not None:
            return AgreedRing(shape[0], shape[1], receive_buffers)

    # Not even one slot and somewhere to receive into. Every rank reaches that from the same
    # numbers, so the whole group takes the host path together.
    return None


def get_backends() -> dict:
    """Map each device type of the default process group to the backend that serves it.

    dist.get_backend() returns the string given to init_process_group, so a device-prefixed one such as
    "cuda:nccl,cpu:gloo" never equals "nccl". dist.get_backend_config() (torch 2.0 and later) always
    uses the "device:backend[,device:backend]" form, whichever form was given.
    """
    return dict(entry.split(":", 1) for entry in dist.get_backend_config().split(","))


def get_backend_for_device(device: str) -> Optional[str]:
    """The backend of the default process group that serves device, or None if no backend does."""
    return get_backends().get(str(device).split(":", 1)[0])


class _BackendSelection(NamedTuple):
    backend: Optional[str]
    reason: Optional[str] = None


def _distribution_backend(device: str, mode: str) -> _BackendSelection:
    """Select a backend without creating groups or checking the tensor memory requirement."""
    if mode not in ("auto", "1"):
        return _BackendSelection(None)
    backend = get_backend_for_device(device)
    if backend is None:
        return _BackendSelection(
            None,
            f"Note: Torch distributed has no backend for {device} device ({dist.get_backend_config()}) - fallback to non distributed streaming",
        )
    # Torch 2.0 can list NCCL under CPU even though it cannot broadcast CPU tensors.
    if backend == "nccl" and device == "cpu":
        return _BackendSelection(
            None,
            f"Note: Torch distributed backend {backend} is not supported for CPU device - fallback to non distributed streaming",
        )
    if backend == "gloo" and device != "cpu":
        return _BackendSelection(
            None,
            f"Note: Torch distributed backend {backend} is not supported for {device} device - fallback to non distributed streaming",
        )
    if backend == "xccl" and torch.device(device).type != "xpu":
        return _BackendSelection(
            None,
            f"Note: Torch distributed backend {backend} is not supported for {device} device - fallback to non distributed streaming",
        )
    if mode == "auto" and backend not in ("nccl", "xccl"):
        return _BackendSelection(
            None,
            f"Note: Torch distributed backend {backend} is not supported by default for distributed streaming - To allow this backend, set RUNAI_STREAMER_DIST to `1`",
        )
    return _BackendSelection(backend)


class DistributedStreamer:
    def __init__(self) -> None:
        self.file_streamer = FileStreamer()
        self.params = _distributedStreamerParams()
        self.distributed_streamer = _distributedStreamer(self.file_streamer)
        self.is_distributed = False
        self._ring_info: Optional[Tuple[int, int, int, str]] = None
        self._plain_request: Optional[Tuple[Any, ...]] = None

    def __enter__(self) -> DistributedStreamer:
        self.file_streamer.__enter__()
        self.distributed_streamer.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        try:
            self.distributed_streamer.__exit__(exc_type, exc_value, traceback)
        finally:
            # Ensure the second __exit__ is always called
            self.file_streamer.__exit__(exc_type, exc_value, traceback)
        return
    
    def get_group_size(self) -> int:
        if not dist.is_initialized():
            return 1
        return dist.get_world_size()

    def get_device_free_memory(self, device: str) -> int:
        """Free bytes on this rank's device.

        Raises rather than returning "unknown", so the caller cannot put a non number into its
        reduction by accident. The caller catches this and reduces a sentinel instead - leaving the
        reduction is what strands the peers."""
        free = device_free_memory(device)
        if free is None:
            raise RuntimeError(
                f"torch cannot measure free memory on {device}, so this rank cannot enter the "
                f"reduction - can_measure_device_memory() must be checked first"
            )
        return free

    def get_min_device_free_memory(self, device: str) -> int:
        """The smallest free memory among the ranks of the distribution group: every rank under
        RUNAI_STREAMER_DIST_GLOBAL, otherwise the ranks on this node.

        The group is created here, by every rank, before anyone decides. That is what lets a node fall
        back while another distributes: creating a group is the only collective that needs every rank
        of the job, and everything after it runs inside the group. Every rank must call this, whatever
        its own free memory is."""
        group = self.distributed_streamer.create_group(self.params)

        # A RANK THAT CANNOT MEASURE STILL REDUCES, with -1. Raising here instead would leave its
        # peers in the all_reduce below until the group timeout, and they would wait for a reading
        # that is never coming. Free memory is never negative, so nothing else produces this value.
        try:
            mine = self.get_device_free_memory(device)
        except Exception as error:
            logger.warning(
                "[RunAI Streamer][Distributed] Warning: could not read the free memory on %s: %s",
                device, error)
            mine = -1

        # This is the first collective on the group, so it creates the NCCL communicator, and the
        # reading above does not yet show that memory - about 634 MiB on a B200. The memory comes
        # back when release_group destroys the device-backed group at the end of the stream, so it
        # is the LOAD that carries it, not the server's KV cache.
        #
        # LEFT UNCORRECTED, and the headroom is in the two readers of this figure, not here. A rank
        # that sends its ring slots is bounded by device_ring_budget, which takes half of what this
        # returns. A rank that stages is bounded by the gate in set_is_distributed, whose threshold
        # starts at two staging buffers - see dist_device_bytes_required - so it carries gibibytes
        # of slack against those megabytes. A warmup collective here would make the reading exact
        # and buy nothing either reader needs, while adding one more place for a group to stall.
        free_memory = torch.tensor([mine], dtype=torch.int64, device=device)
        dist.all_reduce(free_memory, op=dist.ReduceOp.MIN, group=group)
        smallest = int(free_memory.item())

        # TOGETHER, and not as a fallback. A device torch cannot read is a device the caller cannot
        # load on either, so there is nothing to fall back to - and every rank raises here, at the
        # same point, rather than one of them leaving the others behind. The rank that failed has
        # the cause in its own log.
        if smallest < 0:
            raise RuntimeError(
                "a rank of this distribution group could not read the free memory on its device - "
                "see that rank's log for the cause"
            )
        return smallest

    def agree_free_memory_before_the_group(self, device: str) -> int:
        """Agree minimum free device memory over the gloo discovery group without waiting for the distribution group."""
        _caches_for_this_job()
        discovery = _group_cache.get(("discovery",))
        if discovery is None:
            raise RuntimeError("there is no discovery group to agree the free memory over")

        try:
            mine = self.get_device_free_memory(device)
        except Exception as error:
            logger.warning(
                "[RunAI Streamer][Distributed] Warning: could not read the free memory on %s: %s",
                device, error)
            mine = -1
        # The gloo discovery group cannot carry a device tensor.
        readings = [torch.zeros(1, dtype=torch.int64, device="cpu")
                    for _ in range(dist.get_world_size())]
        try:
            dist.all_gather(readings, torch.tensor([mine], dtype=torch.int64, device="cpu"),
                            group=discovery)
        except BaseException:
            _lose_distribution()
            raise
        smallest = min(int(readings[rank].item()) for rank in self.params.distribution_members())

        if smallest < 0:
            raise RuntimeError(
                "a rank of this distribution group could not read the free memory on its device - "
                "see that rank's log for the cause"
            )
        return smallest

    def _distribution_backend(self, device: str) -> Optional[str]:
        enable_dist = os.environ.get("RUNAI_STREAMER_DIST", "auto")
        if not dist.is_initialized() or self.get_group_size() <= 1 or _distribution_is_lost():
            return None
        return _distribution_backend(device=device, mode=enable_dist).backend

    def set_is_distributed(self, is_distributed: bool, device: str) -> None:
        # check if distributed streaming should be used

        # CLEARED FIRST, because this object is reused across loads. A figure measured before the
        # last model occupied the device would size a ring far too large, and nothing downstream
        # can tell a stale reading from a fresh one.
        self.params.min_device_free_memory = None

        if not is_distributed:
            self.is_distributed = False
            return

        enable_dist = os.environ.get("RUNAI_STREAMER_DIST", "auto")
        if enable_dist == "0":
            self.is_distributed = False
        elif enable_dist == "1":
            self.is_distributed = True
        elif enable_dist == "auto":
            self.is_distributed = True
        else:
            raise ValueError(f"Invalid value for RUNAI_STREAMER_DIST: {enable_dist}")

        # check if torch distributed is initialized and there are more than one process
        if self.is_distributed:
            self.is_distributed = dist.is_initialized()
            if not self.is_distributed:
                logger.info("[RunAI Streamer][Distributed] Torch distributed is not initialized - fallback to non distributed streaming")
            self.is_distributed = self.is_distributed and self.get_group_size() > 1

        # A discovery-machinery collective failed earlier in this job, and group recovery cannot be
        # re-synchronized across the ranks (see _lose_distribution) - so this load, and every later
        # one in the job, streams plainly. EVERY RANK CONVERGES HERE: a rank that did not observe
        # the failure times out once against the missing peer and loses distribution too.
        if self.is_distributed and _distribution_is_lost():
            logger.warning(
                "[RunAI Streamer][Distributed] Warning: a distributed streaming collective failed "
                "earlier in this job and the ranks can no longer agree on group creation - "
                "fallback to non distributed streaming until the process group is reinitialized"
            )
            self.distributed_streamer.abandon_builder()
            self.distributed_streamer.release_group(poisoned=True)
            self.is_distributed = False

        backend_name = None
        if self.is_distributed:
            selection = _distribution_backend(device=device, mode=enable_dist)
            backend_name = selection.backend
            if backend_name is None:
                if selection.reason is not None:
                    logger.info("[RunAI Streamer][Distributed] %s", selection.reason)
                self.is_distributed = False

        # The backend the distribution group will be created with - ALWAYS NAMED, never the default
        # group's backend map (see the _group_cache comment for what an unnamed backend smuggles
        # in). It also decides the group's lifecycle: gloo groups are cached, device-backed groups
        # are destroyed per stream (release_group).
        if self.is_distributed:
            self.params.distribution_backend = backend_name

        # check if there is enough free memory on the device
        # Gated on whether torch can MEASURE this device, not on whether the streamer can read into
        # it: distributing moves torch tensors, so it has no such limit. mem_get_info is missing for
        # several devices torch otherwise supports, and skipping the check there is right - refusing
        # would fall back from a device that may well have the room.
        #
        # EVERY RANK TAKES THIS BRANCH OR NONE DOES, which the collectives below need. The ranks of
        # a distributed job run one kind of device under one backend, so both terms are facts about
        # the JOB - there is nothing here for the ranks to agree at runtime.
        if self.is_distributed and can_measure_device_memory(device) and backend_name in ("nccl", "xccl"):
            try:
                # The arms post different collectives, so the choice cannot rest on this rank's builder,
                # which may not have started. A lost job has no discovery group: that arm then raises
                # without posting anything.
                free_memory = (self.agree_free_memory_before_the_group(device)
                               if _has_discovery_group() or _distribution_is_lost()
                               else self.get_min_device_free_memory(device))
            except Exception:
                # ONLY a recorded loss of distribution falls back here - the group could not be
                # created, or the vote could not agree, and the job-wide loss is already where
                # recovery is impossible (_lose_distribution). THIS load must then still succeed:
                # vLLM loads once per worker, and a raise would kill the worker and the server.
                # The group this rank may hold is poisoned - its peers may never have joined it -
                # and every rank converges on the lost flag, so no rank asks for a group alone.
                #
                # Anything else re-raises as master did - above all the COMPLETED reduction that
                # reports a rank's failed memory query, which raises on EVERY rank together. That
                # node must keep its held group: destroying it here while its peers keep theirs
                # would send it into dist.new_group alone on the next read of the same context,
                # where it stalls until the timeout for peers that reuse their held handles.
                if not _distribution_is_lost():
                    raise
                logger.warning(
                    "[RunAI Streamer][Distributed] Warning: could not create or agree on the "
                    "distribution group - fallback to non distributed streaming", exc_info=True)
                self.distributed_streamer.abandon_builder()
                self.distributed_streamer.release_group(poisoned=True)
                self.is_distributed = False
                return
            # KEPT, not only compared. It is the one free-memory figure the group agrees on, and a
            # ring they all send from has to be sized from it rather than from each rank's own.
            self.params.min_device_free_memory = free_memory
            required = dist_device_bytes_required(self.params.max_chunk, self.params.metadata_rows)
            if free_memory < required:
                logger.warning(f"[RunAI Streamer][Distributed] Warning: Not enough memory on the device for distributed streaming - fallback to non distributed streaming, free memory: {free_memory} bytes, required minimun: {required} bytes")
                self.is_distributed = False
                # THE GROUP IS KEPT, although this rank will not stream through it. Creating one needs
                # every rank of the JOB, while this decision is taken per node - so a node that
                # released would ask for a new group alone on the next read, and block there until the
                # timeout. __exit__ releases it, where every rank does so together.

    def start_group(self, device: str, layout_is_set: bool = False) -> None:
        """Start building the distribution group on a background thread unless already building or held.

        layout_is_set says the caller has just run set_params, which discovers the ranks itself."""
        inner = self.distributed_streamer
        if inner.builder is not None and inner.builder.job is not _caches_for_this_job():
            inner.abandon_builder()
        if inner.builder is not None or inner.holds_group():
            return
        device = host_or_device(device)
        try:
            if not layout_is_set:
                self.params.set_layout(True)
            backend = self._distribution_backend(device)
        except Exception:
            logger.debug("[RunAI Streamer][Distributed] not building the group ahead", exc_info=True)
            return
        if backend is None:
            return
        params = copy.copy(self.params)
        params.distribution_backend = backend
        inner.builder = _GroupBuilder(params, resolve_device(device))

    def stream_files(
            self,
            file_stream_requests: List[FileChunks],
            credentials: Optional[S3Credentials],
            device: str,
            is_distributed: bool,
            owned: bool = True,
            discover_ranks: bool = True,
            ring_buffers: Optional[int] = None,
            memory_limit: Optional[int] = None,
    ) -> None:
        """discover_ranks=False skips the discovery of the local ranks, a collective over all the ranks of the process
        group, for a read that runs without its peers. Distributed streaming discovers them regardless.

        memory_limit is the bytes of host ring for THIS process. It overrides RUNAI_STREAMER_MEMORY_LIMIT, is
        never divided between the ranks on the node, and is floored at the largest range in the request. None
        keeps the environment variable or the default."""

        # Normalised HERE so no spelling of the host reaches a comparison against "cpu": those decide
        # whether a buffer is handed over and whether this host can broadcast, and None or
        # torch.device("cpu") silently answered no to both.
        device = host_or_device(device)

        # Cleared before dispatch, so a call that builds no ring - or raises before it does - reports
        # nothing rather than whatever the previous call left behind.
        self._ring_info = None
        self._plain_request = None
        _reap_abandoned_builds()

        # A discovery failure must not fail the load. Discovery runs a collective, and its failure
        # - gloo missing, no interface, a peer that never joined - already ended distribution for
        # the job (_lose_distribution, which is what the check below recognizes); this load still
        # has a working plain path, and vLLM loads once per worker, so raising here would kill the
        # worker over a stream that never needed its peers.
        try:
            self.params.set_params(file_stream_requests, discover_ranks or is_distributed)
        except Exception:
            if not _distribution_is_lost():
                raise
            logger.warning(
                "[RunAI Streamer][Distributed] Warning: local rank discovery failed - "
                "fallback to non distributed streaming", exc_info=True)
            self.params.set_rank_without_discovery()

        # check if distributed streaming can be used
        if is_distributed:
            self.start_group(device, layout_is_set=True)
        self.set_is_distributed(is_distributed, device)

        if not self.is_distributed:
            # Passed on as asked. Whether a device destination lets the ring be handed over is the
            # FileStreamer's to decide, because that is where the tensor is copied to the device.
            self.file_streamer.stream_files(
                file_stream_requests, credentials, device, owned=owned, ring_buffers=ring_buffers,
                memory_limit=host_memory_limit(memory_limit, self.params.max_chunk),
            )
            built_ring = True
        else:
            self._plain_request = (
                file_stream_requests, credentials, device, owned, ring_buffers,
                host_memory_limit(memory_limit, self.params.max_chunk),
            )
            try:
                self.distributed_streamer.stream_files(file_stream_requests, credentials, device,
                                                       self.params, owned=owned,
                                                       ring_buffers=ring_buffers,
                                                       memory_limit=memory_limit,
                                                       overlap=True)
            except Exception as error:
                # The exit gets no exception to go by when the caller catches this inside the with block.
                self.distributed_streamer.is_error = True
                builder = self.distributed_streamer.builder
                failure = builder.failure() if builder is not None else None
                if failure is None:
                    raise
                if error.__cause__ is None:
                    raise error from failure
                logger.warning("[RunAI Streamer][Distributed] the distribution group build failed as well",
                               exc_info=failure)
                raise
            else:
                # Empty-share ranks leave the metadata iterator on file_streamer, which is not a model ring.
                built_ring = self.distributed_streamer.reading_from_storage

        requests_iterator = getattr(self.file_streamer, "requests_iterator", None)
        if built_ring and requests_iterator is not None:
            self._ring_info = (
                self.params.my_global_rank,
                requests_iterator.num_buffers,
                requests_iterator.buffer_size,
                # What the slots are MADE of. A device ring and a host ring of the same shape read
                # very differently, and the line reporting them cannot tell them apart otherwise.
                requests_iterator.slots.label,
            )

    def ring_info(self) -> Optional[Tuple[int, int, int, str]]:
        """(rank, num_buffers, buffer_size, label) for the ring the last stream_files built, or
        None if it built none.

        Captured during stream_files rather than read from the streamer on demand. The FileStreamer is
        shared with the safetensors metadata reads, so its requests_iterator outlives the call that
        created it: asking it later answers "the last ring anyone built", which is a different question
        and gives a wrong answer on exactly the rank that read no model data.

        An accessor rather than letting callers walk into the streamer, because which layer performs the
        read depends on is_distributed. The rank belongs here too: it is the piece FileStreamer cannot
        know, which is why the ring is reported at INFO from the session boundary (SafetensorsStreamer)
        and only at DEBUG where it is built.

        None is normal, not an error: a rank whose share of the partition is empty reads nothing, and
        list_files-only use never streams at all."""
        return self._ring_info

    def get_chunks(self) -> Iterator:
        if not self.file_streamer:
            raise ValueError("Streamer not initialized")
        
        if not self.is_distributed:
            for item in self.file_streamer.get_chunks():
                yield item
            return

        try:
            for item in self.distributed_streamer.get_chunks():
                yield item
            return
        except GroupLost as lost:
            if self._plain_request is None:
                raise
            delivered = lost.delivered
            logger.warning(
                "[RunAI Streamer][Distributed] Warning: the distribution group was lost after "
                f"{len(delivered)} tensor(s) were handed over - streaming the rest without it",
                exc_info=True)

        # OUTSIDE the handler, whose traceback holds the failed stream's ring and buffers.
        self.distributed_streamer.release_group(poisoned=True)
        self.is_distributed = False
        requests, credentials, device, owned, ring_buffers, plain_memory_limit = self._plain_request
        self._plain_request = None
        self.file_streamer.stream_files(requests, credentials, device, owned=owned,
                                        ring_buffers=ring_buffers, memory_limit=plain_memory_limit)
        for file_id, chunk_index, buffer in self.file_streamer.get_chunks():
            if (file_id, chunk_index) not in delivered:
                yield file_id, chunk_index, buffer

class _distributedStreamerParams:
    def __init__(self) -> None:
        self.num_processes_on_node = None
        # The job the layout below was discovered under. An instance can be reused across
        # init_process_group cycles, and the new job's layout may differ, so the layout is
        # rediscovered when the token no longer matches (see discover_local_ranks).
        self.discovered_job = None
        self.my_global_rank = 0
        self.groups_by_ranks = []
        self.broadcast_timeout = DEFAULT_BROADCAST_TIMEOUT
        # The backend the distribution group is created with, named explicitly on every new_group
        # (set_is_distributed fills it from get_backend_for_device). None means no caller named one
        # - direct use of the inner streamer - and the group then copies the default backend map,
        # and is cached, as an unnamed backend may include gloo.
        self.distribution_backend = None
        self.max_chunk = 0
        # One row per range of the request, set by set_params. One row until then, which is the
        # smallest a metadata tensor can be - a request with nothing in it.
        self.metadata_rows = 1
        # The smallest free memory in the group, once it has been agreed; None where no agreement
        # was needed. A ring every rank sends from is sized from THIS, not from what this rank
        # happens to have free.
        self.min_device_free_memory = None
 
    def get_group_size(self) -> int:
        if not dist.is_initialized():
            return 1
        return dist.get_world_size()

    def get_broadcast_timeout(self) -> timedelta:
        timeout_val = os.environ.get("RUNAI_STREAMER_DIST_TIMEOUT")
        if timeout_val:
            return timedelta(seconds=int(timeout_val))
        else:
            return DEFAULT_BROADCAST_TIMEOUT

    def find_local_ranks(self) -> Tuple[int, int, List[List[int]]]:
        """
        Returns the number of processes on the node, global rank and the list of ranks on each node

        The answer cannot change within a torch job, so it is computed once per process and cached.

        The gather runs on a dedicated gloo subgroup rather than the global group: hostnames travel
        through host memory there, so no backend allocates device memory that the user application
        may never have allocated itself. The subgroup is KEPT, not destroyed - it costs a few
        sockets, and tearing a gloo group down is what _group_cache's comment warns about.
        """
        global _topology_cache
        if not dist.is_initialized():
            return 1, 0, [[0]]

        world_size = dist.get_world_size()

        if world_size == 1:
            return 1, 0, [[0]]

        _caches_for_this_job()
        if _topology_cache is not None:
            return _topology_cache

        my_global_rank = dist.get_rank()

        if _distribution_is_lost():
            # Discovery would create a group, and after a possibly-asymmetric failure the ranks can
            # no longer meet in one (see _lose_distribution). One process alone on its node is the
            # conservative layout: the CPP layer sizes safely from it, and nothing distributed runs
            # in this job anyway - set_is_distributed falls back.
            return 1, my_global_rank, [[my_global_rank]]

        # 1. Discover all peers on all nodes (this is a global collective)
        #
        # THE CONFIGURED TIMEOUT: the group is kept and serves every later load's cache vote, and
        # RUNAI_STREAMER_DIST_TIMEOUT is read from the environment on every load, so the first
        # load's value is the job's value - a vote that waited the 600 s default against a 120 s
        # setting would wait five times the bound the setting promises.
        # A leftover entry - a partial failure filled the group but not the topology - is retired,
        # not overwritten: overwriting would drop its last reference and run the destructor.
        stale = _group_cache.pop(("discovery",), None)
        if stale is not None:
            _retire(stale)
        try:
            discovery_group = dist.new_group(ranks=list(range(world_size)),
                                             timeout=self.broadcast_timeout, backend="gloo")
            _group_cache[("discovery",)] = discovery_group
            all_hostnames = [None] * world_size
            dist.all_gather_object(all_hostnames, socket.gethostname(), group=discovery_group)
        except BaseException:
            # Discovery itself failed, possibly on this rank alone - the same asymmetry the vote
            # can suffer, with the same consequence: no later group creation can be agreed.
            _lose_distribution()
            raise

        # 2. Create a list of rank lists, one for each unique host.
        # e.g., [[0,1,2,3,4,5,6,7], [8,9,10,11,12,13,14,15]]
        unique_hostnames = sorted(list(set(all_hostnames)))
        groups_by_ranks = []
        for hostname in unique_hostnames:
            ranks_on_host = [r for r, h in enumerate(all_hostnames) if h == hostname]
            groups_by_ranks.append(ranks_on_host)

        my_group_size = 1
        for i, ranks_list in enumerate(groups_by_ranks):
            if my_global_rank in ranks_list:
                my_group_size = len(ranks_list)
                break

        _topology_cache = (my_group_size, my_global_rank, groups_by_ranks)
        return _topology_cache

    def set_params(
            self,
            file_stream_requests: List[FileChunks], 
            discover_ranks: bool,
    ) -> None:

        # find the size of the maximal chunk for the reusable buffer
        max_chunks_per_file = (fc.max_chunk_size() for fc in file_stream_requests if fc.sizes)
        self.max_chunk = max(max_chunks_per_file, default=0)

        # Held beside max_chunk, because the two together are what the staging allocation costs.
        self.metadata_rows = metadata_rows(file_stream_requests)

        self.set_layout(discover_ranks)

    def set_layout(self, discover_ranks: bool) -> None:
        """What set_params sets that does not depend on the request: the timeout and the ranks."""
        self.broadcast_timeout = self.get_broadcast_timeout()
        if discover_ranks:
            # Every collective of a load comes after its discovery.
            _wait_for_abandoned_builds()
            self.discover_local_ranks()
        else:
            self.set_rank_without_discovery()

    def discover_local_ranks(self) -> None:
        # set the value of RUNAI_STREAMER_PROCESS_GROUP_SIZE to be the number of processes in the distribution group (or 1 if process group is not initialized)
        # This is useful for auto adjustments in the CPP layer, which depends on the number of processes of this workload
        current_job = _caches_for_this_job()
        if self.discovered_job is not current_job or _topology_cache is None:
            # Two ways the instance's layout can be stale. The job changed: the instance outlived
            # init_process_group, and the new job's layout may differ. Or the MODULE dropped its
            # topology (_retire_discovery, after a failed vote) while this instance kept its copy:
            # serving that copy would skip find_local_ranks, the discovery group would never be
            # recreated, and the next load's cache vote would silently not happen - reopening the
            # asymmetric-eviction hole the vote exists to close. Rediscovering is cheap when the
            # module cache is warm: find_local_ranks answers from it without a collective.
            self.num_processes_on_node = None
        if self.num_processes_on_node is None:
            self.num_processes_on_node, self.my_global_rank, self.groups_by_ranks = self.find_local_ranks()
            self.discovered_job = current_job
        if os.environ.get("RUNAI_STREAMER_PROCESS_GROUP_SIZE") is None:
            os.environ["RUNAI_STREAMER_PROCESS_GROUP_SIZE"] = str(self.num_processes_on_node)

    def set_rank_without_discovery(self) -> None:
        # RUNAI_STREAMER_PROCESS_GROUP_SIZE is not guessed, so the CPP layer defaults to 1: a count larger than the readers lowers their throughput
        if dist.is_initialized():
            self.my_global_rank = dist.get_rank()

    def distribution_members(self) -> List[int]:
        """Global ranks of this rank's distribution group in ascending order (matching dist.new_group)."""
        if is_global_distribution():
            return list(range(dist.get_world_size()))
        for ranks in self.groups_by_ranks:
            if self.my_global_rank in ranks:
                return sorted(ranks)
        raise RuntimeError(f"rank {self.my_global_rank} is in none of the discovered node groups "
                           f"{self.groups_by_ranks}")

class _distributedStreamer:
    # What every rank will send, per rank and per turn. None means the metadata still travels,
    # which is the safe answer: it is what a stream falls back to, and what any path that never
    # sized a ring to send from gets.
    predicted: Optional[List[List[List[SlotRange]]]] = None
    builder: Optional[_GroupBuilder] = None
    _join_params: Optional[_distributedStreamerParams] = None
    reading_ahead: Optional[DirectDistributionSource] = None

    def __init__(self, file_streamer : FileStreamer) -> None:
        self.file_streamer = file_streamer
        self.device = None
        self.sends_directly = False
        self.slot_shape = None
        self.receive_buffers = 0
        self.overlap_copies = 0
        self.rank_file_chunks_list = {} # post Partitioning FileChunks to be streamed by this rank
        self.rank_dicts_map = {} # maps post partitioning FileChunks.id and chunk index to the original FileChunks.id and chunk index and chunk size
        self.total_chunks_to_read = 0
        self.group_size = 1
        self.rank = 0
        self.original_group_rank = 0
        self.distribution_group = None
        # The job the held group belongs to; a handle held across init_process_group cycles is the
        # dead job's and must not be returned for the new one (see create_distribution_group).
        self.group_job = None
        # Set by _GroupBuilder: the job this instance may create groups for, wherever the caches move.
        self.build_job = _CURRENT_JOB
        # Set beside the group at creation: the backend it was created with, and whether it lives
        # in _group_cache (gloo) or is this stream's own, to destroy at release (device-backed).
        self.distribution_backend = None
        self.group_is_cached = True
        self.reading_from_storage = False
        self.local_group_global_ranks = []
        self.is_error = False
        self.my_global_rank = 0
        self.groups_by_ranks = []
        self.broadcast_timeout = DEFAULT_BROADCAST_TIMEOUT
        self.num_processes_on_node = 1
        self.max_chunk = 0
        self.memory_limit = None
        self.owned = True

    def __enter__(self) -> _distributedStreamer:
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self._join_params = None
        source, self.reading_ahead = self.reading_ahead, None
        if source is not None:
            # A caller can leave with get_chunks suspended, and the file streamer is torn down next.
            try:
                source.settle()
            except Exception:
                logger.debug("[RunAI Streamer][Distributed] the read of the next slot failed while "
                             "the streamer was closing", exc_info=True)
        builder, self.builder = self.builder, None
        if builder is not None:
            # Adopt on clean exit or finished build so exit barrier meets peers; unfinished failed builds are abandoned for caller-thread release.
            if (exc_type is None and not self.is_error) or builder.done():
                try:
                    builder.adopt(self)
                except Exception:
                    self.is_error = True
                    logger.debug("[RunAI Streamer][Distributed] the distribution group built ahead "
                                 "failed", exc_info=True)
            else:
                builder.abandon()
        try:
            if self.distribution_group:
                # A failed stream poisons the group: a timed-out collective closes gloo pairs, so the
                # next stream must not inherit it from the cache. The barrier's own failure counts -
                # and so does is_error: a broadcast failure the CALLER caught inside the with block
                # arrives here with exc_type None, yet the group's pairs are just as closed.
                poisoned = exc_type is not None or self.is_error
                try:
                    # Only attempt a barrier if there was no exception.
                    if not poisoned:
                        torch.distributed.barrier(group=self.distribution_group)
                except BaseException:
                    poisoned = True
                    raise
                finally:
                    # ALWAYS let go of the group; evict and retire it only when it is poisoned.
                    self.release_group(poisoned=poisoned)
        finally:
            _reap_abandoned_builds()
        return

    def create_distribution_group(self) -> Optional[dist.ProcessGroup]:
        # Never _caches_for_this_job() on a build's thread: it would switch the caches under the caller.
        current_job = _caches_for_this_job() if self.build_job is _CURRENT_JOB else self.build_job
        if self.distribution_group and self.group_job is current_job:
            return self.distribution_group
        # Either there is no group, or the held one belongs to a job that is gone - a reused
        # instance can outlive init_process_group. A dead CACHED handle is dropped, not retired:
        # the module cache held the reference, and _caches_for_this_job already retired it. An
        # uncached one was this instance's only reference, so it is retired here - dropping it
        # would run a dead job's destructor.
        if self.distribution_group is not None and not self.group_is_cached:
            _retire(self.distribution_group)
        self.distribution_group = None
        self.group_job = current_job

        # Only a gloo group is cached (see _group_cache: the destructor hazard is gloo's, the
        # device-memory cost of keeping a communicator is everyone else's). An unnamed backend may
        # include gloo, so it is treated as gloo. A group that is not cached needs no vote either:
        # the answer is always "miss", and the vote would charge every load a world-wide
        # all_reduce to learn it.
        self.group_is_cached = self.distribution_backend in (None, "gloo")

        if is_global_distribution():
            # create global group
            world_size = dist.get_world_size()

            all_ranks = list(range(world_size))
            self.local_group_global_ranks = all_ranks
            create = lambda: self._new_distribution_groups([all_ranks])[0]
            if self.group_is_cached:
                key = ("global", world_size, self.broadcast_timeout)
                group = self.cached_or_created(key, create, self.build_job)
            else:
                group = self._created_uncached(create, self.build_job)

        else:
            group = self.create_local_distribution_group()

        logger.debug(f"[RunAI Streamer][Distributed] Created distribution group with size {dist.get_world_size(group=group)}")
        return group

    def _new_distribution_groups(self, groups_by_ranks: List[List[int]]) -> List[Any]:
        """One new group per rank list, the backend NAMED on each - never the default group's
        backend map: that map can be {cpu: gloo, cuda: nccl}, and a group created from it owns a
        gloo backend whose teardown is the hazard _group_cache describes. None means no caller
        named a backend, and only then is the map taken.

        Built into a held list: if a later new_group raises, the groups already built must not
        lose their last reference while the exception unwinds - their destructors would run, which
        is the teardown this module avoids. They are retired instead; a device-backed group leaks
        its communicator then, but only on a failure that also ends distribution for the job."""
        kwargs = {} if self.distribution_backend is None else {"backend": self.distribution_backend}
        built = []
        try:
            for ranks in groups_by_ranks:
                self._require_build_job()
                built.append(dist.new_group(ranks=ranks, timeout=self.broadcast_timeout, **kwargs))
            # new_group can block for as long as its timeout, and the job can change meanwhile.
            self._require_build_job()
        except BaseException:
            if built:
                _retire(built)
            raise
        return built

    def _require_build_job(self) -> None:
        if self.build_job is not _CURRENT_JOB:
            _require_job(self.build_job)

    @staticmethod
    def _created_uncached(create, job: Any = _CURRENT_JOB) -> Any:
        """A fresh group with no cache entry and NO VOTE - the device-backed path.

        A failed creation still ends distribution for the job, exactly as in cached_or_created:
        the creation ordinal is consumed before the failure (see _lose_distribution), so the ranks
        can never meet in a later new_group whether or not a cache is involved."""
        if job is _CURRENT_JOB:
            job = _caches_for_this_job()
        try:
            return create()
        except BaseException:
            _lose_distribution(job)
            raise

    @staticmethod
    def cached_or_created(key: Tuple, create, job: Any = _CURRENT_JOB) -> Any:
        """The cached entry for key, or a fresh one from create() - AGREED ACROSS THE JOB.

        Hit or miss is voted, not read locally. A rank whose stream failed evicted its entry
        (release_group), while the ranks whose streams succeeded kept theirs - in per-node mode a
        failure on one node never reaches the others - and creating a group needs every rank of the
        job, so a rank that recreates alone waits for peers that never come. One MIN over the kept
        discovery group settles it: everyone reuses, or everyone retires its entry and recreates.
        The vote travels through host memory on gloo, so it allocates nothing on any device.
        """
        if job is _CURRENT_JOB:
            job = _caches_for_this_job()
        with _job_lock:
            _require_job(job)
            discovery = _group_cache.get(("discovery",))
            have = key in _group_cache
        if discovery is not None:
            # ON THE CPU EXPLICITLY: torch.set_default_device would otherwise put the vote on the
            # application's device, and the gloo discovery group cannot reduce a device tensor.
            vote = torch.tensor([1 if have else 0], dtype=torch.int64, device="cpu")
            try:
                dist.all_reduce(vote, op=dist.ReduceOp.MIN, group=discovery)
            except BaseException:
                # The vote itself failed, and it may have succeeded on a peer, so recovery cannot
                # be re-synchronized - distribution is lost for the job (see _lose_distribution),
                # and later loads fall back to plain streaming instead of retrying a group
                # creation the ranks can no longer agree on.
                _lose_distribution(job)
                raise
            have = bool(vote.item())
        with _job_lock:
            _require_job(job)
            if have:
                return _group_cache[key]
            stale = _group_cache.pop(key, None)
            if stale is not None:
                _retire(stale)
        try:
            created = create()
        except BaseException:
            # A rank can reach creation ALONE - a peer's vote may have failed or answered
            # differently - so a failed creation is possibly asymmetric, and it has consumed a
            # group-creation ordinal the ranks can no longer re-agree on (see _lose_distribution).
            _lose_distribution(job)
            raise
        with _job_lock:
            try:
                _require_job(job)
            except _JobChanged:
                _retire(created)
                raise
            _group_cache[key] = created
        return created

    def create_local_distribution_group(self) -> Optional[dist.ProcessGroup]:
        """This rank's node-local group: the one among the per-node subgroups that holds this rank.

        Every process must create ALL the subgroups, in the same order - each new_group is a
        collective over the whole job, whether or not this rank is a member - which is why the
        whole list is created (and cached, when the backend is gloo) as one unit.

        Note: find_local_ranks() must be called before this function.
        """

        if not dist.is_initialized():
            return None

        create = lambda: self._new_distribution_groups(self.groups_by_ranks)
        if self.group_is_cached:
            key = ("local", tuple(tuple(ranks) for ranks in self.groups_by_ranks), self.broadcast_timeout)
            created_groups = self.cached_or_created(key, create, self.build_job)
        else:
            created_groups = self._created_uncached(create, self.build_job)

        # Each process finds which of the newly created groups it belongs to.
        my_local_group = None
        for i, ranks_list in enumerate(self.groups_by_ranks):
            if self.my_global_rank in ranks_list:
                my_local_group = created_groups[i]
                self.local_group_global_ranks = ranks_list # Save the mapping
                break

        return my_local_group

    def holds_group(self) -> bool:
        return self.distribution_group is not None and self.group_job is _caches_for_this_job()

    def take_group(self, built: _distributedStreamer) -> None:
        if (self.distribution_group is not None and self.distribution_group is not built.distribution_group
                and not self.group_is_cached):
            _retire(self.distribution_group)
        for name in _GROUP_STATE:
            setattr(self, name, getattr(built, name))
        built.distribution_group = None

    def abandon_builder(self) -> None:
        builder, self.builder = self.builder, None
        if builder is not None:
            builder.abandon()

    def create_group(self, params: _distributedStreamerParams) -> dist.ProcessGroup:
        """The distribution group, created on first use. A gloo group is kept for the job; a
        device-backed one lives for this stream and is destroyed at release. Creating a group needs
        every rank of the job, so every rank must call this together."""
        self.my_global_rank = params.my_global_rank
        self.groups_by_ranks = params.groups_by_ranks
        self.broadcast_timeout = params.broadcast_timeout
        self.distribution_backend = params.distribution_backend
        self.distribution_group = self.create_distribution_group()
        return self.distribution_group

    def release_group(self, poisoned: bool = False) -> None:
        """Let go of the distribution group, if there is one. Local to this rank: no barrier.

        A group that is NOT cached - device-backed, its backend named at creation - is DESTROYED
        here, as master always did: its communicator holds device memory (about 630 MiB per rank on
        a B200) taken during the load, before vLLM measures free memory for the KV cache, and
        keeping it would shrink that cache for the life of the server. Destroying it is safe
        because it owns no gloo backend (see _new_distribution_groups).

        A gloo group is NOT destroyed in either case: it stays in _group_cache for the next stream,
        because tearing a gloo group down is the hazard that cache exists to avoid (see its
        comment). poisoned=True is the error path - the group's pairs may already be closed, so it
        is evicted and retired rather than handed to the next stream. The eviction is LOCAL
        knowledge: in per-node mode the other nodes' streams may have succeeded and kept their
        entries, which is why the next stream VOTES before reusing the cache (cached_or_created) -
        this rank's missing entry makes every rank recreate together."""
        group = self.distribution_group
        self.distribution_group = None
        if group is None:
            return
        if not self.group_is_cached:
            dist.destroy_process_group(group=group)
            return
        if not poisoned:
            return
        for key, cached in list(_group_cache.items()):
            if key == ("retired",):
                continue
            if cached is group or (isinstance(cached, list) and group in cached):
                del _group_cache[key]
                _retire(cached)

    def set_rank(self) -> None:
        self.rank = dist.get_rank(group=self.distribution_group)
        self.original_group_rank = dist.get_rank()

    def stream_files(
            self,
            file_stream_requests: List[FileChunks],
            credentials: Optional[S3Credentials],
            device: str,
            params : _distributedStreamerParams,
            owned: bool,
            ring_buffers: Optional[int] = None,
            memory_limit: Optional[int] = None,
            overlap: bool = False,
    ) -> None:
        """ring_buffers is the caller's depth. It reaches the HOST ring only.
        With overlap=True, reads start before the group is ready and get_chunks joins the group later.

        The agreed shape ignores it. That shape decides whether the group sends ring slots or stages
        through host memory, and the two post a different number of collectives per round, so a rank
        that answered differently would wait for messages its peers never send.

        owned=False hands the caller a view into a buffer the ring refills. It holds only while the
        caller uses each tensor before asking for the next, and keeps to one stream: the event that
        allows a refill is recorded when the caller asks again, so a tensor kept past that point can
        change under it."""

        # Resolved once, so the staging buffers and the stream an event is recorded on cannot
        # drift onto different devices.
        self.device = resolve_device(device)
        # Cleared per stream: it poisons the group at exit, and a reused instance must not carry
        # the last stream's failure into this one's verdict.
        self.is_error = False
        self._join_params = None
        self.owned = owned
        self.max_chunk = params.max_chunk
        self.memory_limit = memory_limit
        self.metadata_rows = params.metadata_rows
        # the ranks sharing this host: the divisor for the node-total memory limit (see rank_memory_limit)
        self.num_processes_on_node = params.num_processes_on_node

        if overlap:
            # join_group checks that the group gives this rank the position its share is cut for.
            members = params.distribution_members()
            self.group_size = len(members)
            self.rank = members.index(params.my_global_rank)
            self.original_group_rank = dist.get_rank()
        else:
            # create distribution group for configuring timeout and possibly broadcast locally in each node
            # The group must be created before partitioning the tensors, in case the group will be local
            self.create_group(params)
            self.group_size = dist.get_world_size(group=self.distribution_group)

            # set rank in the new distribution group
            self.set_rank()

        if self.original_group_rank == 0:
            logger.info(f"[RunAI Streamer][Distributed] Using distributed streaming between {self.group_size} processes")

        # Partition tensors between processes in the distribution group.
        #
        # Only THIS rank's share is built where the policy allows it. Every rank used to build all of
        # them and discard the rest, which on a 150k-tensor model is most of the work: 184 ms against
        # 113 ms for one share, and 702 ms for the `chunks` policy that does it the old way.
        #
        # The two things the discarded shares were needed for come back as plain numbers:
        # sizes_by_rank for the log, and total_chunks for the broadcast countdown.
        my_span = partition_for_rank(
            file_stream_requests,
            self.group_size,
            self.rank,
        )

        if self.rank == 0:
            log_partition_info(my_span.sizes_by_rank)

        # GLOBAL, not this rank's share. The broadcast loop counts it down as chunks are sent AND
        # received, so a rank that counted only its own would stop while others were still sending.
        self.total_chunks_to_read = my_span.total_chunks

        # read partition
        self.rank_file_chunks_list = []

        # map partitions's file chunks index to the index in the original file list
        self.rank_dicts_map = {}
        for fc, d in my_span.partition:
            self.rank_file_chunks_list.append(fc)
            self.rank_dicts_map[fc.id] = d

        log_rank_span_info(self.original_group_rank, my_span.partition)

        # Send the ring's own slots where the library can fill them, and stage through a host ring
        # where it cannot. agreed_slot_shape is a pure function of the free memory the group already
        # reduced and of the WHOLE file list, so every rank should answer the same - and the check
        # below is there because "should" is not "does".
        #
        # THE CALLER'S DEPTH IS NOT HONOURED HERE, and that is the point. The shape decides which
        # path the whole group takes, so a rank that answered differently would wait for collectives
        # its peers never post. Depth is the one input a caller can set per rank, and it buys little
        # past a few slots, so the group agrees without asking.
        agreed = agreed_slot_shape(params.min_device_free_memory, file_stream_requests)
        self.slot_shape = agreed.shape if agreed else None
        self.receive_buffers = agreed.receive_buffers if agreed else 0
        self.sends_directly = (
            device_support(self.device) is not None and self.slot_shape is not None
        )
        if not overlap:
            self.check_the_group_agreed()

        # A device that COULD be filled, with no shape the group can send from. Said once, by one
        # rank, because every rank reaches it from the same numbers - and said at all because the
        # stream otherwise stages through host memory with nothing to show why.
        if (self.original_group_rank == 0
                and not self.sends_directly
                and device_support(self.device) is not None):
            if params.min_device_free_memory is None:
                why = "the group agreed no free memory figure to size one from"
            else:
                budget = device_ring_budget(params.min_device_free_memory, file_stream_requests)
                largest = device_ring_floor(file_stream_requests) // 2
                why = (f"{humanize.naturalsize(budget, binary=True)} does not hold a slot to send, "
                       f"one to receive and the largest range "
                       f"({humanize.naturalsize(largest, binary=True)})")
            logger.info(
                f"[RunAI Streamer][Distributed] no ring fits on {self.device} that a slot can be "
                f"broadcast from: {why} - staging through host memory instead"
            )

        # WHAT EVERY RANK WILL SEND, worked out instead of received. A receiver knows the ranges and
        # where they sit before anything arrives, so the batch metadata never has to travel.
        #
        # NO COLLECTIVE, and this is a REQUIREMENT, not a convenience: every rank must be given the
        # same file list, in the same order, and the same streamer settings. That is what makes the
        # answer here already equal everywhere. Agreeing it over the wire would add a wait to a loop
        # whose whole point is to remove one, and a second place for the ranks to disagree.
        #
        # BEFORE the empty-share return below. A rank with nothing to read still receives from its
        # peers, so it needs the prediction as much as a rank that reads.
        self.predicted = None
        self.overlap_copies = 0
        if self.sends_directly:
            # ONE PASS over the file list, not one per rank. Working a share out reads every
            # tensor of the model, and the cut points are the same for everyone, so asking rank by
            # rank would repeat the whole pass for an answer already in hand.
            shares = partition(file_stream_requests, self.group_size)

            # WHOLE PLANS, not streams. The loop that sends them posts one collective and consumes
            # the one before it, so it has to know how many turns there are before it starts.
            self.predicted = [
                list(predicted_slots(file_stream_requests, self.group_size, rank,
                                     self.slot_shape[0], SENT_RING_BOUNDS.max_ranges,
                                     shares[rank]))
                for rank in range(self.group_size)
            ]

        if overlap:
            self._join_params = params

        if len(self.rank_file_chunks_list) == 0:
            self.reading_from_storage = False
            logger.debug(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: No chunks to read from storage")
            return

        # read files
        #
        # owned=False whatever the caller asked for: this ring is internal. Nobody outside holds a
        # slot - a staged source copies each range out of it, and a sent slot is broadcast and then
        # cloned - so giving one away would only buy a fresh allocation per submission. Ownership on
        # both paths is the per tensor clone the loop makes.
        if self.sends_directly:
            # memory_limit is not passed: it caps HOST memory, and this ring is on the device. The
            # shape is what bounds it, and sent_from refuses a ring the library cannot write into.
            #
            # The same max_ranges_per_slot the metadata tensor has rows for. The ring packs by
            # bytes, so without it a slot of small tensors holds more ranges than a peer can be told
            # about, and write_metadata_rows refuses the batch.
            shallower = None
            try:
                self.file_streamer.stream_files(
                    self.rank_file_chunks_list, credentials, str(self.device),
                    owned=False, slot_shape=self.slot_shape, sent_from=True,
                    max_ranges_per_slot=SENT_RING_BOUNDS.max_ranges,
                )
            except RunaiStreamerMemoryLimitException as error:
                # SHALLOWER, never smaller, and never a host ring. The slot size is what the group
                # broadcasts, so a rank that changed it would send something its peers cannot
                # receive, and a host ring cannot be broadcast from at all - NCCL does not send host
                # memory. Depth is the only part of the shape this rank may decide alone.
                #
                # The shape was sized from the group's MINIMUM free memory, so reaching here means
                # something took device memory on this rank after the group agreed. The broadcasts
                # are synchronous, so the overlap this gives up slows every peer, not just this one.
                # ONLY THE RING'S OWN OOM. That exception also carries a dictated shape this
                # layer refused outright, and a packing failure raised after the submissions are
                # already live - retrying either asks for the same refusal again, and the second
                # trips the streamer's "a stream is still live" guard, which would replace the real
                # diagnosis. The allocator's error is what a shallower ring can answer.
                if not isinstance(error.__cause__, torch.cuda.OutOfMemoryError):
                    raise

                if self.slot_shape[1] <= 1:
                    raise

                shallower = (self.slot_shape[0], 1)

            # OUTSIDE the handler, so the attempt that failed has let go of its memory. The pool
            # allocates every slot up front, and while an exception is being handled its traceback
            # keeps the slots it did manage to take - retrying in there asks for one more on top of
            # them, and can fail where this succeeds.
            if shallower is not None:
                self.slot_shape = shallower
                logger.warning(
                    f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: not enough "
                    f"device memory for the ring the group agreed - retrying with one slot of "
                    f"{humanize.naturalsize(self.slot_shape[0], binary=True)}, which reads and "
                    f"sends in turn instead of together"
                )
                self.file_streamer.stream_files(
                    self.rank_file_chunks_list, credentials, str(self.device),
                    owned=False, slot_shape=self.slot_shape, sent_from=True,
                    max_ranges_per_slot=SENT_RING_BOUNDS.max_ranges,
                )
            elif overlap:
                # Not after a shallower retry: this rank is already short of device memory.
                self.overlap_copies = overlap_copies(params.min_device_free_memory,
                                                     file_stream_requests, agreed)
        else:
            # The caller's depth reaches the host ring and only the host ring. The device path
            # ignores it on purpose - its shape is agreed across the group - so this is the one
            # call that forwards it.
            self.file_streamer.stream_files(
                self.rank_file_chunks_list, credentials, "cpu",
                memory_limit=self.rank_memory_limit(), owned=False,
                ring_buffers=ring_buffers,
            )
        self.reading_from_storage = True

    def join_group(self, params: _distributedStreamerParams,
                   settle: Optional[Callable[[], None]] = None) -> None:
        """Adopt or create the distribution group, verify rank placement, and agree slot shape; settle() runs before draining on error."""
        try:
            builder, self.builder = self.builder, None
            if builder is not None:
                builder.adopt(self)
            else:
                self.create_group(params)
            planned = (self.group_size, self.rank)
            self.group_size = dist.get_world_size(group=self.distribution_group)
            self.set_rank()
            if (self.group_size, self.rank) != planned:
                raise RuntimeError(
                    f"the distribution group placed this rank at {self.rank} of {self.group_size}, "
                    f"but its share was cut for rank {planned[1]} of {planned[0]}"
                )
            self.check_the_group_agreed()
        except BaseException:
            # Wait for in-flight reads to land before draining or replacing the ring.
            self.is_error = True
            self.reading_from_storage = False
            if settle is not None:
                try:
                    settle()
                except Exception:
                    logger.debug("[RunAI Streamer][Distributed] the read of the next slot failed "
                                 "while the group was lost", exc_info=True)
            self.file_streamer.drain_live_submissions()
            raise

    def check_the_group_agreed(self) -> None:
        """Every rank packs to the same slot size, or they read each other at the wrong offsets.

        The inputs are meant to be equal everywhere, but some are read per rank - the ring's
        minimum total and slot count, the device memory limit and its fraction - and any of them
        moves the slot size. A rank that packed differently is not an error anyone would see: the
        load finishes and the weights are wrong.

        Zero where this rank stages through host memory, so a group that split between the two
        paths is caught here rather than in a collective its peers never post.

        ONE COLLECTIVE PER STREAM, carrying the value and its negation so a single MAX answers both
        ends.

        NOT BEFORE THE GROUP IS HELD, so stream_files runs it only without overlap and join_group runs
        it otherwise. It compares the members of the distribution group, and slot sizes may differ
        between node groups, so the discovery group could answer only by gathering and slicing. The
        slots handed over before join_group are this rank's own reads, given to its own caller and
        broadcast only after this check, so no peer reads a slot it has not covered."""
        if self.distribution_group is None:
            return

        size = self.slot_shape[0] if self.sends_directly else 0
        both = torch.tensor([size, -size], dtype=torch.int64, device=self.device)
        dist.all_reduce(both, op=dist.ReduceOp.MAX, group=self.distribution_group)
        largest, smallest = int(both[0].item()), -int(both[1].item())
        if largest != smallest:
            raise RuntimeError(
                f"the ranks of this group did not agree on the slot size - {smallest} to {largest} "
                f"bytes - so they would lay their ranges out differently. It is part of the "
                f"contract between ranks, not a local choice: check that every rank was given the "
                f"same {RUNAI_STREAMER_DEVICE_RING_MIN_TOTAL_GIB_ENV_VAR_NAME}, "
                f"{RUNAI_STREAMER_DEVICE_RING_SLOTS_ENV_VAR_NAME}, "
                f"{RUNAI_STREAMER_DEVICE_MEMORY_LIMIT_ENV_VAR_NAME} and "
                f"{RUNAI_STREAMER_DEVICE_MEMORY_FRACTION_ENV_VAR_NAME}"
            )

    def rank_memory_limit(self) -> int:
        """This rank's share of RUNAI_STREAMER_MEMORY_LIMIT, which is a NODE total.

        The ranks sharing a host share its RAM, so reading the variable per rank silently multiplies it
        by the number of ranks on the node - which is how a 40 GB setting becomes hundreds of GB
        resident. Divide by the ranks on THIS node, not the world size: with tensor parallelism spanning
        hosts, world size counts ranks whose RAM sits on other machines, and every buffer would be
        shrunk by the number of nodes for no benefit. It is also the denominator that matches the
        partitioning, which is done within the node group - so the ranks sharing a host are exactly the
        set that collectively reads one copy of the data.

        -1 (unlimited) and 0 (largest range) are modes rather than quantities, and pass through unchanged.

        This replaces the previous forced -1. Unlimited sized the host buffer to the whole of this rank's
        share, which is the model-sized allocation the ring buffer exists to remove; the ring makes a
        bounded limit cheap, so there is no longer a reason to opt out of one by default.

        A memory_limit passed to stream_files is already this rank's share: it replaces the variable and
        is not divided."""
        if self.memory_limit is not None:
            return host_memory_limit(self.memory_limit, self.max_chunk)
        configured = os.environ.get(RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME)
        limit = int(configured) if configured is not None else int(DEFAULT_MEMORY_LIMIT_STRING)
        if limit <= 0:
            return limit

        ranks = max(1, self.num_processes_on_node or 1)
        # Floored at the largest range: a rank has to be able to buffer one whole tensor or streaming
        # cannot progress, and with many ranks on a node the plain share can fall below that. A rank
        # driven down to that floor usually gets exactly ONE buffer - its share pays for a single
        # largest-range buffer and no more, i.e. the sequential drain-then-refill path - so ring depth on
        # such a node needs a larger node total, not a larger floor. "Usually" because max_chunk is the
        # largest range across ALL ranks: a rank holding nothing that big, or less data than the floor,
        # can still get a deeper ring.
        per_rank = max(limit // ranks, self.max_chunk)

        if self.original_group_rank == 0:
            logger.info(
                f"[RunAI Streamer][Distributed] CPU memory limit "
                f"{humanize.naturalsize(limit, binary=True)} is a node total: {ranks} rank(s) on this "
                f"node -> {humanize.naturalsize(per_rank, binary=True)} per rank"
            )
        return per_rank

    def get_chunks(self) -> Iterator:
        if not self.file_streamer:
            raise ValueError("Streamer not initialized")
        
        BUFFER_BYTESIZE = dist_buffer_bytesize(self.max_chunk)

        # The receive buffer must hold the LARGEST slot any peer will broadcast. Where the ranks send
        # their ring slots that is the agreed slot size, not this rank's staging size - and a receive
        # buffer that is too small does not raise, because slicing it CLAMPS, so the mismatch would
        # reach the collective as a size disagreement.
        #
        # Allocated THERE, not here, so the free-memory check in set_is_distributed measures the same
        # allocations this loop makes.
        (data_buffer, received_buffer,
         batch_metadata_tensor, received_metadata_tensor) = allocate_dist_staging(
            self.max_chunk, self.device, self.metadata_rows,
            receive_bytesize=self.slot_shape[0] if self.sends_directly else None,
            # Only a rank that STAGES something needs one. A rank sending its ring slots has no use
            # for it, and a rank with an empty share sends nothing at all.
            send_buffer=self.reading_from_storage and not self.sends_directly,
        )
        
        if not self.reading_from_storage:
            source = EmptyDistributionSource()
        elif self.sends_directly:
            source = DirectDistributionSource(self.file_streamer, self.rank_dicts_map)
            self.reading_ahead = source
        else:
            # Opened HERE, not above: the direct source pulls whole slots through get_slots instead,
            # and starting this generator as well would leave two of them live on one streamer.
            source = StagedDistributionSource(
                self.file_streamer.get_chunks(),
                data_buffer[:BUFFER_BYTESIZE],
                self.rank_dicts_map,
                # THE METADATA'S OWN HEIGHT, so a slot ends on its bytes and never on its rows.
                # These were two numbers, and the smaller one silently shaped every slot.
                self.metadata_rows,
            )

        # The stream the clones and the collective run on. Held so slot_is_free can see it move,
        # and only where a source refills its slots - a staged source ignores the event.
        send_stream = None
        if self.sends_directly:
            support = device_support(self.device)
            if support is not None:
                send_stream = support.current_stream(self.device)

        chunks_to_read = [self.total_chunks_to_read]

        # The slot this rank is holding, in a cell so the finally below and the predicted loop -
        # which is a generator of its own - name the same one.
        outstanding = [None]
        early: Deque[Filled] = deque()

        try:
            if self._join_params is not None:
                params, self._join_params = self._join_params, None
                delivered: Set[Tuple[int, int]] = set()
                builder = self.builder
                # A held or finished group has nothing to overlap, and the borrowed-view copy below would be pure cost.
                pending = builder is not None and not builder.done()
                copies = self.overlap_copies if pending else 0
                while pending and self.reading_from_storage:
                    filled = source.next_slot()
                    if filled is None:
                        break
                    outstanding[0] = filled
                    # Borrowed views read from the idle receive buffer so caller edits cannot corrupt filled.memory before broadcast.
                    if self.owned:
                        source_memory = filled.memory
                    else:
                        source_memory = received_buffer[:len(filled.memory)]
                        source_memory.copy_(filled.memory)
                    for row in filled.ranges:
                        delivered.add((row.file_id, row.range_index))
                        view = source_memory[row.offset: row.offset + row.size]
                        yield row.file_id, row.range_index, self.own(view) if self.owned else view
                    copied_out = (self.copy_out(filled, send_stream)
                                  if len(early) < copies and not builder.done() else None)
                    if copied_out is None:
                        early.append(filled)
                        break
                    copied, done = copied_out
                    source.release_ahead(filled, done)
                    outstanding[0] = None
                    early.append(copied)
                    if not self.next_slot_before_group(source, builder):
                        break
                if early:
                    logger.debug(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: "
                                 f"handed over {len(early)} slot(s) of its own before taking the "
                                 f"group, {len(early) - (outstanding[0] is not None)} of them copied out of "
                                 f"the ring")
                try:
                    self.join_group(params, getattr(source, "settle", None))
                except Exception as error:
                    # Closed, not released: a release resumes the ring, which reads another slot.
                    outstanding[0] = None
                    early.clear()
                    source.close()
                    if _distribution_is_lost():
                        raise GroupLost(delivered) from error
                    raise

            if self.predicted is not None:
                # The rounds are known, so they can be pipelined. The metadata loop below cannot:
                # a receiver there learns the size of the next transfer from the transfer before it.
                for file_id, chunk_index, buffer in self.stream_predicted(
                        source, received_buffer, send_stream, outstanding, early):
                    yield file_id, chunk_index, self.own(buffer) if self.owned else buffer
                return

            while chunks_to_read[0] > 0:
                # --- Fill the send buffer ---
                yield_own = not early
                if early:
                    filled = early.popleft()
                else:
                    filled = source.next_slot()
                    outstanding[0] = filled
                ranges = filled.ranges if filled else []
                chunk_count_in_batch = len(ranges)
                current_data_size = len(filled.memory) if filled else 0

                write_metadata_rows(batch_metadata_tensor, ranges)

                logger.debug(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: Prefilled buffer with {chunk_count_in_batch} chunks and total size {humanize.naturalsize(current_data_size)}")

                # --- Broadcast ---
                #
                # Owned here rather than at broadcast()'s two yields, so there is no second site to
                # miss - a missed one is a tensor that looks right and is overwritten next round.
                #
                # The staged source needs no event and ignores the one it is given: the slot is
                # next written by its copy_ on this same stream, and received_buffer by
                # dist.broadcast on NCCL's, which torch orders against this one - a dependency
                # master already relies on for borrowed views. A source the library refills has no
                # such ordering, and that is what release() takes an event for.
                for file_id, chunk_index, buffer in self.broadcast(
                    chunks_to_read,
                    batch_metadata_tensor,
                    received_metadata_tensor,
                    filled.memory if filled else None,
                    received_buffer,
                    chunk_count_in_batch,
                    yield_own=yield_own):
                    yield file_id, chunk_index, self.own(buffer) if self.owned else buffer

                # AFTER the yields. The slot is this rank's send buffer, and broadcast() hands out
                # views into it, so releasing earlier would let the next fill overwrite them.
                if filled:
                    source.release(filled, self.slot_is_free(send_stream))
                    outstanding[0] = None

        except GroupLost:
            self.is_error = True
            raise
        except RuntimeError as e:
            # Check if the error is a timeout
            self.is_error = True
            if "timed out" in str(e).lower() or "timeout" in str(e).lower():
                logger.exception(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: broadcast timed out - Could not complete broadcast.")
            else:
                logger.exception(f"[RunAI Streamer][Distributed] rank {self.original_group_rank} error: {e}")
            raise e
        except Exception as e:
            self.is_error = True
            logger.exception(f"[RunAI Streamer][Distributed] rank {self.original_group_rank} error: {e}")
            raise e
        except GeneratorExit:
            # A caller that walked away. The slot is NOT given back here: releasing resumes the
            # library's own generator, which reads a whole further slot before it returns, and a
            # generator nobody kept is closed by the collector - so that read would happen at an
            # arbitrary moment, possibly during interpreter shutdown.
            #
            # Nothing is lost by skipping it, and the bytes are safe for a reason worth stating,
            # because it is NOT that the collective runs on this stream - an async_op send runs on
            # NCCL's own. A slot nobody releases is never refilled, stream_predicted joins the send
            # it posted on the way out, and the slot is a torch allocation that NCCL recordStreams,
            # so the allocator will not hand that block to anyone else while the send reads it.
            outstanding[0] = None
            raise
        finally:
            # Join any background release_ahead read before touching or tearing down the streamer.
            settle = getattr(source, "settle", None)
            if settle is not None:
                try:
                    settle()
                except Exception:
                    logger.exception(
                        f"[RunAI Streamer][Distributed] rank {self.original_group_rank}: the read "
                        f"of the next slot failed while the stream was ending"
                    )
            if self.reading_ahead is source:
                self.reading_ahead = None
            # A FINALLY, because an exception from the broadcast leaves the slot held with no
            # other path back. A source the library refills is resumed BY the release, and the
            # event goes with it, so the pool can wait on that event instead of the whole stream.
            if outstanding[0] is not None:
                try:
                    # NO GUARD HERE, deliberately. Asking it again would re-raise whatever stopped
                    # the loop - a caller that moved streams fails the check at the release above,
                    # leaves the slot held, and would fail it a second time here, so the slot is
                    # never given back and the ring is stranded by the very code meant to save it.
                    #
                    # STILL ON send_stream. Dropping the check does not change which stream the
                    # event belongs on: the broadcast is already enqueued there and still reads the
                    # slot. A caller that moved has lost its own clones either way, and it has the
                    # ValueError; the peers have no such warning.
                    source.release(outstanding[0], self.slot_is_free(send_stream, guard=False))
                except Exception:
                    # NEVER RAISES OUT OF HERE. This runs while another exception is on its way up,
                    # or while the generator is being closed, and replacing either with a failure to
                    # tidy up would hide what actually went wrong.
                    logger.exception(
                        f"[RunAI Streamer][Distributed] rank {self.original_group_rank}: could not "
                        f"release the slot that was in flight"
                    )

    def slot_is_free(self, send_stream: Any = None, guard: bool = True) -> Optional[Any]:
        """An event marking the end of this round, or None where the device has no events.

        RECORDED ON send_stream, the stream the broadcast was enqueued on. That broadcast
        reads the slot as this rank's send buffer, so it is the work a refill must wait for. An
        event on any other stream lets the next fill overwrite bytes NCCL is still sending, which
        reaches the peers as wrong data and raises nothing.

        Recorded after both the collective and the clones are enqueued, so it follows both. It does
        NOT cover what a caller does later with a borrowed view: under owned=False the yields are
        views into the slot, and the caller may still hold them. Releasing after the yields is what
        bounds that, not this event.

        send_stream is None on the staged path, which has no broadcast to follow and ignores the
        event. guard=False asks for the event without the check below, which the cleanup path
        needs: see the finally in get_chunks.
        """
        support = device_support(self.device)
        if support is None:
            return None

        # NO SEND STREAM is the staged path, which has no broadcast of its own to follow and
        # ignores the event it is given: the slot is next written by its own copy_ on this stream.
        # There is nothing for a move to break and nothing but the current stream to record on.
        if send_stream is None:
            done = support.new_event()
            done.record(support.current_stream(self.device))
            return done

        # One event marks the work on ONE stream. A caller that moves leaves clones on a stream
        # this event never covers, and the library refills the slot while they still read it -
        # wrong bytes, nothing raised. The non-distributed ring refuses the same move.
        #
        # SAMPLED AT RELEASE, so it catches a caller that moved and stayed, not one that moved and
        # came back before releasing. The other site checks no more than this.
        if guard and support.current_stream(self.device) != send_stream:
            raise ValueError(
                "get_chunks moved to another stream part way through - every range of one stream "
                "must be read on the stream it started on, because one event per slot can only "
                "mark the work on one"
            )

        # AFTER the check, so a move that is refused leaves no event behind.
        done = support.new_event()
        done.record(send_stream)
        return done

    @staticmethod
    def own(buffer: torch.Tensor) -> torch.Tensor:
        """A private copy of buffer.

        A PLAIN CLONE, and the simplicity is the point. An earlier version over-allocated and sliced
        to an aligned address, to carry the staging alignment across the copy. The tensor it returned
        starts part way into a larger storage, and vLLM died with an illegal address in its first
        forward pass as soon as it stopped cloning our tensors for us.

        The slot layout is not lost, because it was never a promise about this tensor: it says
        where ranges sit INSIDE the staging buffers, so that one rank's offsets are usable on every
        other, and that layout is unchanged. What a caller needs is alignment for the dtype, which
        SafetensorsStreamer checks on every tensor whatever path produced it.
        """
        return buffer.clone()

    def copy_out(self, filled: Filled, send_stream: Any) -> Optional[Tuple[Filled, Any]]:
        """Copy filled to a separate device buffer so its ring slot can be refilled; None on OOM."""
        size = len(filled.memory)
        try:
            copied = aligned_device_buffer(size, self.device)[:size]
        except OUT_OF_MEMORY_ERROR:
            logger.warning(
                f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: not enough device "
                f"memory to copy a slot out of the ring before the group - keeping it in the ring"
            )
            return None
        copied.copy_(filled.memory)
        # The event marks this copy, not a broadcast; on another stream the ring would not wait for it.
        done = self.slot_is_free(send_stream)
        # Synchronize before releasing so the ring slot can be refilled immediately.
        if done is not None:
            done.synchronize()
        return Filled(memory=copied, ranges=filled.ranges), done

    @staticmethod
    def next_slot_before_group(source: DirectDistributionSource, builder: Any) -> bool:
        while not source.wait_ahead(OVERLAP_POLL_SECONDS):
            if builder.done():
                return False
        return not builder.done()

    def stream_predicted(self, source, received_buffer: torch.Tensor, send_stream,
                         outstanding: List, early: Deque[Filled]) -> Iterator:
        """Post one broadcast, then consume the one before it; `early` holds own slots already handed over, oldest first.

        A transfer runs while the caller is still working through the tensors of the slot before it.
        ONE turn of lookahead, not two: a second live post would need a second ring slot, and the
        source hands out one at a time.

        A rank with fewer slots than its peers is skipped on the turns it has nothing for. Every
        rank holds the same prediction, so they skip the same turns and no collective is half
        posted."""
        support = device_support(self.device)
        turns = max((len(plan) for plan in self.predicted), default=0)

        # AS MANY AS THE GROUP AGREED ROOM FOR. Two are used in turn, so a transfer lands while the
        # clones out of the one before it still run. One means no overlap, which is what a budget
        # with no room for a second buffer buys.
        receiving = [received_buffer]
        if turns and self.receive_buffers > 1:
            try:
                receiving.append(aligned_device_buffer(received_buffer.numel(), self.device))
            except OUT_OF_MEMORY_ERROR:
                # THIS RANK ALONE, and nothing has to agree. The count changes no collective - every
                # rank still posts the same transfers in the same order - so a rank short of memory
                # gives up the overlap and keeps loading instead of failing the whole group.
                logger.warning(
                    f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: not enough "
                    f"device memory for a second receive buffer - receiving into one, which reads "
                    f"and sends in turn instead of together"
                )
        single = len(receiving) == 1
        # The clones out of that buffer. Posting into it again waits for them.
        reusable = [None] * len(receiving)

        posted = None
        pending_event = None
        from_ring = False
        receives = 0

        def consume(entry):
            """Wait for a posted transfer, hand its ranges over, and return the slot's event."""
            work, buffer, rows, mine, index = entry
            # Does not block the host: it makes this stream wait on the collective, so the clones
            # the caller makes below are ordered after it.
            work.wait()
            for row in rows:
                yield row.file_id, row.range_index, buffer[row.offset: row.offset + row.size]
            if mine:
                return self.slot_is_free(send_stream)
            # The clones out of this receive buffer. Posting into it again waits here.
            event = support.new_event()
            event.record(support.current_stream(self.device))
            reusable[index] = event
            return None

        try:
            for turn in range(turns):
                for broadcasting_rank in range(self.group_size):
                    plan = self.predicted[broadcasting_rank]
                    rows = plan[turn] if turn < len(plan) else []
                    if not rows:
                        continue

                    total = rows[-1].offset + rows[-1].size
                    global_broadcasting_rank = self.local_group_global_ranks[broadcasting_rank]
                    mine = global_broadcasting_rank == self.original_group_rank

                    # A SEND NEEDS ITS SLOT FIRST, and asking for one gives the previous one back. If
                    # the posted turn is also a send, consuming it here is what keeps this to one live
                    # slot.
                    #
                    # With ONE receive buffer the posted transfer is still in it, so it has to be
                    # consumed before anything posts into it again.
                    if posted is not None and (single or (mine and posted[3])):
                        done = yield from consume(posted)
                        if posted[3]:
                            pending_event = done
                        posted = None

                    handed_over = False
                    if mine:
                        if from_ring:
                            from_ring = False
                            source.release(outstanding[0], pending_event)
                            # CLEARED AS IT GOES BACK. next_slot below can raise, and the finally in
                            # get_chunks would otherwise hand the same slot back a second time.
                            outstanding[0] = None
                        if early:
                            filled = early.popleft()
                            handed_over = True
                        else:
                            filled = source.next_slot()
                            outstanding[0] = filled
                        from_ring = filled is not None and outstanding[0] is filled
                        self.check_fill_matches_prediction(rows, filled.ranges if filled else [],
                                                           filled.memory if filled else None)
                        buffer = filled.memory
                        # NOT an index: a send has no receive buffer. -1 would be a valid one.
                        index = None
                    else:
                        index = receives % len(receiving)
                        receives += 1
                        if reusable[index] is not None:
                            support.current_stream(self.device).wait_event(reusable[index])
                            reusable[index] = None
                        buffer = receiving[index][:total]

                    work = dist.broadcast(buffer, global_broadcasting_rank,
                                          group=self.distribution_group, async_op=True)

                    # RECORDED BEFORE THE CONSUME BELOW, which yields to the caller and can raise
                    # there. Until this assignment our own send exists only as a local, and the
                    # cleanup on the way out would have nothing to join.
                    previous, posted = posted, (work, buffer, () if handed_over else rows, mine, index)

                    if previous is not None:
                        done = yield from consume(previous)
                        if previous[3]:
                            pending_event = done

            if posted is not None:
                done = yield from consume(posted)
                if posted[3]:
                    pending_event = done
                # JOINED, so the cleanup below has nothing left to do on the way out.
                posted = None

            if from_ring:
                source.release(outstanding[0], pending_event)
                outstanding[0] = None

            # THE NET UNDER THE WHOLE SCHEME. A peer reads these bytes at offsets it computed instead of
            # received, so a slot the ring filled and no rank expected is never sent, and the weights in
            # it go missing with nothing raised.
            leftover = early[0] if early else source.next_slot()
            if leftover is not None:
                if not early:
                    # Held, so the finally in get_chunks hands it back instead of stranding the ring.
                    outstanding[0] = leftover
                raise RuntimeError(
                    "the ring had a slot left that no rank predicted - the prediction and the stream "
                    "disagree about how much this rank reads"
                )
        finally:
            # OUR OWN SEND MAY STILL BE READING THE SLOT. A send is posted with async_op=True, so
            # NCCL runs it on its own stream: posting makes NCCL wait on this stream, never the
            # other way round. Only wait() puts the dependency back, and on the way out of a
            # failed round nothing else has.
            #
            # HERE, not in get_chunks. Closing this generator runs this finally FIRST, so the
            # release event recorded there lands after the collective.
            #
            # wait() enqueues a stream wait rather than blocking the host, and it does not yield,
            # so it is safe while the generator is being closed. Its own failure is swallowed: this
            # is cleanup, and replacing the exception that brought us here would hide it.
            #
            # CARRIED TO send_stream, because wait() orders the stream that is CURRENT and the
            # release event is recorded on send_stream. The two are the same stream until a caller
            # moves, and this path is reached after exactly that - so without the bridge the join
            # would land on the stream the caller moved to and the release event would cover
            # nothing. An event and a wait_event, which order streams without blocking the host.
            if posted is not None and posted[3]:
                try:
                    posted[0].wait()
                    if support is not None and send_stream is not None:
                        joined = support.new_event()
                        joined.record(support.current_stream(self.device))
                        send_stream.wait_event(joined)
                except Exception:
                    logger.debug(f"[RunAI Streamer][Distributed] Rank "
                                 f"{self.original_group_rank}: could not join the outstanding send "
                                 f"while cleaning up")

    def check_fill_matches_prediction(self, rows: List[SlotRange],
                                      ranges: List[SlotRange],
                                      sent: Optional[torch.Tensor]) -> None:
        """The ring filled exactly what this rank's peers predicted it would.

        RANGE BY RANGE, not a byte count. The peers read these bytes at the offsets they predicted
        and name them by the ids they predicted, so an id or an offset that differs sends the right
        bytes under the wrong names - and every peer agrees, so nothing downstream can notice. The
        real layout is in hand here, which makes the exact comparison the cheap one."""
        if list(rows) != list(ranges):
            raise RuntimeError(
                f"rank {self.original_group_rank}: the ring laid out {list(ranges)} and the "
                f"prediction said {list(rows)}. The packer and the prediction disagree, so the "
                f"peers would read these bytes under the wrong names"
            )

        # The peers size their receive from the prediction, so this one is a hang if it is wrong.
        expected = rows[-1].offset + rows[-1].size if rows else 0
        actual = len(sent) if sent is not None else 0
        if actual != expected:
            raise RuntimeError(
                f"rank {self.original_group_rank}: the ring filled {actual} bytes and the "
                f"prediction said {expected}"
            )

    def broadcast(self,
                  chunks_to_read: List[int],
                  batch_metadata_tensor: torch.Tensor,
                  received_metadata_tensor: torch.Tensor,
                  sent: Optional[torch.Tensor],
                  received_buffer: torch.Tensor,
                  chunk_count_in_batch: int,
                  yield_own: bool = True) -> Iterator:
        """sent is this rank's outgoing slot, or None when it has nothing to send this round.
        yield_own=False sends it without handing its ranges over, which get_chunks already did.

        It comes from the distribution source, so it is already the used prefix and already on the
        device the collective sends from. A direct source is read into its slot, so there is no
        buffer of ours to take a view of."""

        total_broadcast_chunks = 0

        for broadcasting_rank in range(self.group_size):
            # Map the local rank to its corresponding GLOBAL rank
            global_broadcasting_rank = self.local_group_global_ranks[broadcasting_rank]

            # self.original_group_rank is the GLOBAL rank of the current process
            if global_broadcasting_rank == self.original_group_rank:
                logger.debug(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: Broadcasting")
                chunks_to_read[0] -= chunk_count_in_batch
                total_broadcast_chunks += chunk_count_in_batch
                # broadcast metadata
                dist.broadcast(batch_metadata_tensor, global_broadcasting_rank, group=self.distribution_group)

                # broadcast data
                if chunk_count_in_batch > 0:
                    logger.debug(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: Broadcasting data of size {humanize.naturalsize(len(sent))}")
                    dist.broadcast(sent, global_broadcasting_rank, group=self.distribution_group)

                # yield
                    if yield_own:
                        for orig_req_idx, orig_chunk_idx, chunk_size, chunk_offset in batch_metadata_tensor[1 : chunk_count_in_batch + 1].tolist():
                            yield orig_req_idx, orig_chunk_idx, sent[chunk_offset : chunk_offset + chunk_size]
            else:
                # receive metadata
                logger.debug(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: Receiving metadata from rank {global_broadcasting_rank}")
                dist.broadcast(received_metadata_tensor, global_broadcasting_rank, group=self.distribution_group)

                received_chunk_count_in_batch = received_metadata_tensor[0, 0].item()

                if received_chunk_count_in_batch == 0:
                    logger.debug(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: No chunks to receive from rank {global_broadcasting_rank}")
                    continue

                total_broadcast_chunks += received_chunk_count_in_batch

                # receive data
                logger.debug(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: Receiving data from rank {global_broadcasting_rank}")
                last_meta = received_metadata_tensor[received_chunk_count_in_batch]
                total_data_size = last_meta[3].item() + last_meta[2].item() # offset plus size of last chunk in batch

                chunks_to_read[0] -= received_chunk_count_in_batch

                # CHECKED, because the slice would otherwise clamp: a receive buffer smaller than
                # what the sender broadcasts becomes a size mismatch inside the collective, which is
                # an abort under gloo and a hang under NCCL.
                if total_data_size > len(received_buffer):
                    raise RuntimeError(
                        f"rank {global_broadcasting_rank} is broadcasting {total_data_size} bytes "
                        f"and this rank's receive buffer holds {len(received_buffer)}; the ranks "
                        f"did not agree on a slot size"
                    )

                received_data_buf_view = received_buffer[:total_data_size]

                dist.broadcast(received_data_buf_view, global_broadcasting_rank, group=self.distribution_group)
                logger.debug(f"[RunAI Streamer][Distributed] Rank {self.original_group_rank}: Received data of size {humanize.naturalsize(total_data_size)}")

                for orig_req_idx, orig_chunk_idx, chunk_size, chunk_offset in received_metadata_tensor[1 : received_chunk_count_in_batch + 1].tolist():
                    yield orig_req_idx, orig_chunk_idx, received_data_buf_view[chunk_offset : chunk_offset + chunk_size]

        if total_broadcast_chunks == 0 and chunks_to_read[0] > 0:
            logger.error(f"[RunAI Streamer][Distributed] Error: rank {self.rank} is missing {chunks_to_read[0]} chunks")
            raise RuntimeError("No chunks to read")


# Must stay in sync with the attributes create_group sets.
_GROUP_STATE = ("distribution_group", "group_job", "distribution_backend", "group_is_cached",
                "local_group_global_ranks", "my_global_rank", "groups_by_ranks", "broadcast_timeout")


class _GroupBuilder:
    """Builds the distribution group on a private _distributedStreamer so the worker does not mutate the caller's instance.

    THE BUILD HAS NO DEADLINE OF ITS OWN: a device communicator waits for its peers before any work is
    enqueued, and the group timeout covers only enqueued work, so adopt() can wait forever. What bounds
    the common case, a peer lost after discovery, is the free-memory vote on the gloo discovery group,
    which times out and abandons the build. A timeout here could only be taken by every rank together:
    a rank that gave up alone would leave its peers waiting for a bootstrap that never completes.
    """

    def __init__(self, params: _distributedStreamerParams, device: torch.device) -> None:
        self._streamer = _distributedStreamer(None)
        self._params = params
        self._device = device
        self.job = self._streamer.build_job = _caches_for_this_job()
        self._lock = threading.Lock()
        self._finished = False
        self._abandoned = False
        self._error: Optional[BaseException] = None
        self._thread = threading.Thread(target=self._run, name="runai-streamer-group", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            # A new thread starts on device 0, whatever device the load is for.
            set_device = getattr(getattr(torch, self._device.type, None), "set_device", None)
            if self._device.type != "cpu" and set_device is not None:
                set_device(self._device)
            group = self._streamer.create_group(self._params)
            if self._params.distribution_backend in ("nccl", "xccl"):
                warm = torch.zeros(1, dtype=torch.int64, device=self._device)
                dist.all_reduce(warm, group=group)
                warm.item()
        except BaseException as error:
            _lose_distribution(self.job)
            self._error = error
        with self._lock:
            self._finished = True
            abandoned = self._abandoned
        if abandoned:
            self._retire()

    @property
    def backend(self) -> str:
        return self._params.distribution_backend

    def done(self) -> bool:
        return not self._thread.is_alive()

    def wait(self) -> None:
        self._thread.join()

    def failure(self) -> Optional[BaseException]:
        return self._error if self.done() else None

    def adopt(self, target: _distributedStreamer) -> None:
        self._thread.join()
        if self._streamer.distribution_group is not None:
            target.take_group(self._streamer)
        if self._error is not None:
            raise self._error

    def abandon(self) -> None:
        with self._lock:
            if not self._finished:
                self._abandoned = True
                _abandoned_builds.append(self)
                return
        self.release_abandoned()

    def release_abandoned(self) -> None:
        """Release an abandoned build's group on the caller thread after the worker finishes."""
        self._thread.join()
        if self._streamer.distribution_group is None:
            return
        if self._streamer.group_is_cached or self._streamer.holds_group():
            try:
                self._streamer.release_group(poisoned=True)
            except Exception:
                logger.warning("[RunAI Streamer][Distributed] failed to release abandoned "
                               "distribution group", exc_info=True)
        else:
            # The torch job that owned this group is gone; destroying it would raise.
            _retire(self._streamer.distribution_group)
            self._streamer.distribution_group = None

    def _retire(self) -> None:
        # Never destroy from this thread: mutates torch's global group state; uncached device groups
        # stay held on self._streamer until release_abandoned() runs on the caller thread.
        if self._streamer.distribution_group is None:
            return
        if self._streamer.group_is_cached:
            self._streamer.release_group(poisoned=True)
