# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Google LLC
# SPDX-FileCopyrightText: Copyright (c) 2026 Hari
# SPDX-License-Identifier: Apache-2.0

from typing import Any, Callable, Dict, List, Iterator, Optional, Tuple, Union
from runai_model_streamer.libstreamer.libstreamer import (
    UINT32_LIMIT,
    UINT64_LIMIT,
    runai_probe_direct_block_size,
    runai_fs_readers_per_mount,
    SUCCESS_ERROR_CODE,
    UNKNOWN_ERROR_CODE,
    runai_start,
    runai_end,
    runai_set_credentials,
    runai_request,
    runai_response,
    runai_response_str,
    runai_list_files,
)
from runai_model_streamer.libstreamer import RUNAI_FILE_STREAMER_DEVICE_CPU
from runai_model_streamer.file_streamer.yield_order import UnorderedYield, yield_order_for
from runai_model_streamer.file_streamer.device_support import device_support
from runai_model_streamer.torch_device.torch_device import device_free_memory
from runai_model_streamer.file_streamer.requests_iterator import (
    DIRECT_IO_BLOCK,
    FilesRequestsIteratorWithBuffer,
    FilesRequest,
    FileChunks,
    HOST_SLOTS,
    SlotMemory,
    device_ring_budget,
    device_ring_floor,
    device_ring_sizing,
    SlotBounds,
    _largest_range,
    RunaiStreamerMemoryLimitException,
)
from runai_model_streamer.file_streamer.slot_pool import Slot

from runai_model_streamer.s3_utils.s3_utils import (
    S3Credentials,
    is_s3_path,
    is_gs_path,
    is_azure_path,
    get_s3_credentials_module,
)

import torch
from functools import partial
from humanize import naturalsize

import logging


def reads_object_storage(path: str) -> bool:
    """Whether this path is served by the object storage pool rather than a file system mount."""
    return is_s3_path(path) or is_gs_path(path) or is_azure_path(path)


logger = logging.getLogger(__name__)

# Resolved on FIRST USE, not at import. get_s3_credentials_module() already looks the module up
# lazily, but calling it here undid that: it imports runai_model_streamer_s3, which imports boto3,
# and building boto3's resource model costs ~160 ms of the ~170 ms this package takes to import -
# paid by every process, including a local load that never touches S3.
#
# _UNRESOLVED rather than None, because None is the answer when the module is not installed and must
# not send us looking again on every path.
_UNRESOLVED = object()
_s3_credentials_module = _UNRESOLVED


def s3_credentials_module():
    global _s3_credentials_module
    if _s3_credentials_module is _UNRESOLVED:
        _s3_credentials_module = get_s3_credentials_module()
    return _s3_credentials_module

class RunaiStreamerInvalidInputException(Exception):
    pass

# Enough for every dtype a safetensors file can carry - the widest element is 8 bytes. Torch's
# caching allocator is expected to hand back 512-byte blocks already, but slicing to an aligned start
# does not rely on that.
DEVICE_SLOT_ALIGNMENT = 512


def alloc_device_slot(slot_size: int, device: str) -> Slot:
    """One ring slot in DEVICE memory, for a caller streaming straight to a GPU.

    Over-allocated and sliced to an aligned start, so every range placed from the base keeps whatever
    alignment its own offset gives it.

    Here rather than beside the host allocator because this is the layer that knows the device, and
    the ring takes the allocator as a parameter for exactly that reason."""
    raw = torch.empty(slot_size + DEVICE_SLOT_ALIGNMENT, dtype=torch.uint8, device=device)
    shift = (-raw.data_ptr()) % DEVICE_SLOT_ALIGNMENT
    buffer = raw[shift: shift + slot_size]
    # From the BASE, not from the view: torch answers 0 for a zero-element tensor's data_ptr(), and a
    # ring of no ranges is a real case (an empty shard, or stream_files([])). numpy returns the true
    # pointer there, so taking it from the view would hand the library a null only on this path.
    return Slot(buffer, raw.data_ptr() + shift)


def device_slots(device: str, new_event: Callable[[], Any],
                 current_stream: Callable[[str], Any]) -> SlotMemory:
    """A ring made of device memory. direct_io=False because nothing reads straight into a device:
    the library fills these by copying out of its own host staging.

    `device` is BOUND into both the allocator and the stream, so the slots and the event that frees
    them cannot name different devices. Caller resolves it first - "cuda" with no ordinal answers
    differently each time it is asked.

    new_event and current_stream are passed in rather than looked up, so this names no vendor and a
    test can supply its own. Production takes both from DeviceSupport."""
    return SlotMemory(partial(alloc_device_slot, device=device), direct_io=False,
                      label=torch.device(device).type.upper(), new_event=new_event,
                      current_stream=partial(current_stream, device))


def host_or_device(device: Optional[Union[str, torch.device]]) -> str:
    """The device as a string. Every spelling of the host becomes "cpu".

    Two decisions read this: whether the ring hands its buffer over, and whether get_chunks copies.
    They have to agree. Comparing the string makes them disagree for torch.device("cpu"), which is
    not equal to "cpu" but which .to() returns unchanged - so the buffer would be recycled under the
    caller and never copied. Only the host needs settling - a device destination copies either way,
    so its spelling is passed on as the caller wrote it rather than rewritten.

    Raises RunaiStreamerInvalidInputException for a device torch does not know. It used to travel as
    far as the first .to(), which is after a whole submission has been read."""
    if device is None:
        return "cpu"
    try:
        resolved = torch.device(device)
    except (RuntimeError, TypeError) as error:
        raise RunaiStreamerInvalidInputException(f"Unusable device {device!r}: {error}") from error
    return "cpu" if resolved.type == "cpu" else str(device)

def resolve_device(device: Union[str, torch.device]) -> torch.device:
    """The device with its ordinal filled in.

    RESOLVED, not just parsed. "cuda" with no ordinal means whichever device is current, and that
    can answer differently later, so two reads of the same spelling can name different devices.
    Asking torch for a tensor on it and taking that tensor's device pins the ordinal once.
    torch.device("cuda") only parses, and leaves index None."""
    return torch.empty(0, device=device).device


def homogeneous_paths(paths: List[str]) -> bool:
    if not paths:
        return True  # Empty list is homogeneous by default

    def path_type_fn(path: str):
        if is_s3_path(path):
            return is_s3_path
        elif is_gs_path(path):
            return is_gs_path
        elif is_azure_path(path):
            return is_azure_path
        else:
            return None

    first_type = path_type_fn(paths[0])
    for path in paths[1:]:
        if path_type_fn(path) != first_type:
            return False
    return True

class _DirectRequestsIterator:
    """Minimal stand-in for FilesRequestsIteratorWithBuffer when streaming directly
    into caller-owned CPU destination tensors (zero staging ring allocation)."""

    slots: SlotMemory = HOST_SLOTS
    num_buffers: int = 0
    buffer_size: int = 0

    def __init__(self, dst_views: Dict[Tuple[int, int], torch.Tensor]) -> None:
        self._dst_views = dst_views

    def has_free_buffer(self) -> bool:
        return True

    def next_request(self) -> Optional[FilesRequest]:
        return None

    def release(self, request: FilesRequest, ready_event: Any = None) -> None:
        return

    def get_global_file_and_range(
        self, request: FilesRequest, local_file_index: int, local_range_index: int
    ) -> Tuple[int, int, torch.Tensor]:
        file_id = request.files[local_file_index].id
        global_range_index = request.global_range_index(local_file_index, local_range_index)
        return file_id, global_range_index, self._dst_views[(file_id, global_range_index)]


class FileStreamer:
    def __init__(self) -> None:
        # Initialized here (not only in __enter__) so methods such as list_files
        # can be used without entering the context manager
        self.streamer = None
        self.s3_session = None
        self.s3_credentials = None    # resolved credentials (from handle_object_store)
        self._credentialed_streamer = None   # the C++ handle we already applied credentials to
        # Live submissions: id -> the request whose buffer it is filling. Several are in flight at once,
        # so responses are demuxed by id rather than assumed to belong to a single current submission.
        self.live_requests: Dict[int, FilesRequest] = {}
        self.outstanding = 0          # responses still owed across ALL live submissions
        # Here as well as in stream_files, so get_chunks on a streamer that never streamed can report
        # nothing rather than raise on its way out.
        #
        # The order comes from a stream's file list, so there is none yet. Unordered parks nothing,
        # which is what the drain on the way out asks it to drop.
        self.yield_order = UnorderedYield([])
        # The ring, for as long as one is in use. None outside a stream: __exit__ frees it, so a
        # device ring does not hold device memory after the load it was built for.
        self.requests_iterator: Optional[FilesRequestsIteratorWithBuffer] = None
        # Where the ring's slots live, as runai_request needs it. Host until stream_files decides
        # otherwise: a wrong value here has the library write device addresses as host memory.
        self._device: Tuple[int, int] = (RUNAI_FILE_STREAMER_DEVICE_CPU, 0)
        # The stream the copies out of the ring are enqueued on, and the event of the last slot
        # released, so the ring can be dropped once the copies out of it have finished.
        self._clone_stream = None
        self._clone_event = None
        # Caller-owned CPU destination tensors kept alive until runai_end() returns (see
        # libstreamer.runai_request lifetime contract).
        self._direct_dst_refs: List[Any] = []
        self._zero_sentinel = torch.empty(1, dtype=torch.uint8, device="cpu")
        # Set when any response reports UnknownError: an async backend read may still
        # be writing into a previously submitted destination until runai_end() joins
        # the workers, so direct destinations stay unavailable until __exit__ returns.
        self._unknown_error = False

    def __enter__(self) -> "FileStreamer":
        self.streamer = runai_start()
        self.device_str = None
        self.s3_session = None
        self.s3_credentials = None
        self._credentialed_streamer = None
        return self

    def __exit__(self, exc_type: any, exc_value: any, traceback: any) -> None:
        # Overall throughput is logged by SafetensorsStreamer (the user-facing session), not here: one session
        # spans multiple FileStreamer requests (already so under a memory limit, and more so with the ring
        # buffer's concurrent submissions), so it is not a property of any single request. __exit__ only does
        # the C++ handle cleanup.
        #
        # End AND clear the handle: list_files() now reuses self.streamer when set, so a call after the
        # context must not pass the freed C++ pointer to runai_list_files (a dangling handle -> crash/UAF).
        # Clearing makes post-context listing start a fresh temporary streamer (the owns_streamer path).
        if self.streamer:
            runai_end(self.streamer)
            self.streamer = None
            self._credentialed_streamer = None

        self._wait_for_copies_out_of_the_ring()

        # The ring too, and only AFTER runai_end: it has joined the workers, so no range can still be
        # writing into these slots - freeing them before that is a use after free. Dropped rather
        # than kept because a device ring holds up to its whole budget in device memory, and would
        # hold it for the life of this object, competing with the model it has just loaded.
        self.requests_iterator = None
        # Safe to drop caller destination refs and allow destination reuse only
        # after runai_end() has joined workers.
        self._direct_dst_refs.clear()
        self._unknown_error = False
        # And whatever is parked, which points INTO those slots and would keep them alive after the
        # ring is dropped. The drain does this too, but it runs when the generator is resumed - a
        # generator still held and still paused here has not reached it.
        self.yield_order.discard_parked()

    def _wait_for_copies_out_of_the_ring(self) -> None:
        """Before the ring is dropped, wherever that happens.

        A slot is freed into the pool of the stream that ALLOCATED it, which is the one stream_files
        ran on - so a caller that copied on another stream could have a slot handed to the next
        allocation while those copies still read it.

        ON THE EVENT where there is one, because a stream carries the caller's own work too and
        waiting for that would hold this up for whatever they queued after the last tensor. A slot
        that is still TAKEN has no event, so a stream that stopped part way through falls back to
        the stream - it waits for more than it has to, on a load that is being abandoned anyway."""
        if self._clone_event is not None and not self.live_requests:
            self._clone_event.synchronize()
        elif self._clone_stream is not None:
            self._clone_stream.synchronize()
        self._clone_event = None
        self._clone_stream = None

    def handle_object_store(self, path: str, streamer, credentials: Optional[S3Credentials] = None) -> str:
        # Two independent concerns, deliberately gated separately so they can't desync:
        #   1. Resolve the credentials ONCE (self.s3_session is None). boto3 resolution is AWS-only, so it runs
        #      only for S3 paths (is_s3_path) - the backend type is only known from the path.
        #   2. Apply them ONCE PER C++ handle (streamer is not self._credentialed_streamer). Credentials are
        #      streamer-scoped state in the C++ layer, so a new handle (e.g. a temporary streamer created by an
        #      out-of-context list_files) needs its own set - the resolution flag must NOT suppress that.
        # Nothing is applied when there is nothing to apply (no credentials -> the C++ default/ambient provider
        # chain is used, and the streamer's set-once credentials stay free).
        # The PATH is tested first: resolving the module imports boto3, so asking about it for a local
        # path would pay that cost to answer a question the path has already settled.
        if is_s3_path(path) and s3_credentials_module():
            if self.s3_session is None:
                self.s3_session, self.s3_credentials = s3_credentials_module().get_credentials(credentials)
            if streamer is not None and self._has_credentials() and streamer is not self._credentialed_streamer:
                runai_set_credentials(streamer, self.s3_credentials)
                self._credentialed_streamer = streamer
        return path

    def _has_credentials(self) -> bool:
        # True when the resolved credentials carry at least one value (else there is nothing to set)
        c = self.s3_credentials
        return c is not None and any(
            v is not None for v in (c.access_key_id, c.secret_access_key, c.session_token, c.region_name, c.endpoint)
        )


    def list_files(
        self,
        prefix: str,
        is_recursive: bool = True,
        allow_patterns: Optional[List[str]] = None,
        ignore_patterns: Optional[List[str]] = None,
    ) -> List[Tuple[str, int]]:
        # Listing reuses the streamer (its object-storage clients / backend handle / credentials).
        # When called outside the context manager (self.streamer is None), start a temporary
        # streamer just for this call and end it afterwards.
        owns_streamer = self.streamer is None
        streamer = runai_start() if owns_streamer else self.streamer

        results: List[Tuple[str, int]] = []
        try:
            # first object-storage path (the prefix): under RUNAI_STREAMER_NO_BOTO3_SESSION=0 this resolves S3
            # credentials from the environment via boto3 and applies them once; else the C++ default chain is
            # used. Inside the try so a temp streamer is still ended if credential resolution/apply throws.
            self.handle_object_store(prefix, streamer)
            runai_list_files(
                streamer,
                prefix,
                lambda path, size: results.append((path, size)),
                is_recursive=is_recursive,
                allow_patterns=allow_patterns,
                ignore_patterns=ignore_patterns,
            )
        finally:
            if owns_streamer:
                runai_end(streamer)
        return results

    def stream_files(
            self,
            file_stream_requests: List[FileChunks],
            credentials: Optional[S3Credentials] = None,
            device: Optional[str] = "cpu",
            memory_limit: Optional[int] = None,
            owned: bool = True,
            ring_buffers: Optional[int] = None,
            slot_shape: Optional[Tuple[int, int]] = None,
            sent_from: bool = False,
            max_ranges_per_slot: Optional[int] = None,
) -> None:
        """owned applies to a HOST destination only, and memory_limit to the host ring only.

        sent_from says this caller will BROADCAST the ring's slots, so the ranges are packed one
        after another and a peer can work out where each one is without being told.

        max_ranges_per_slot caps how many ranges a slot may hold. A caller that describes a slot to
        its peers has a fixed number of rows to describe it in, and the byte budget does not bound
        the count - a four byte range takes a whole row. Without it the ring packs by bytes alone
        and a slot of small tensors overflows whatever the peers agreed to read.

        It needs a dictated slot_shape and is REFUSED without one, on either ring. A ring sized
        here from a byte budget would be sized without the cap and then packed under it, which is
        a slot the ring can never fill.

        It asks two things of the caller, and refuses rather than give back a ring that cannot be
        sent. A DEVICE the library can write into, because a host ring places its ranges congruent
        with their file offsets - a layout that depends on the mount and on this rank's address. And
        a DICTATED slot_shape, because agreeing where a range sits inside a slot is worth nothing
        without agreeing which ranges are in it. That shape also settles the depth, so ring_buffers
        says nothing here, as owned and memory_limit already do not.

        A caller of THIS ring always owns what it receives: to a device the tensor is a copy, by
        .to() out of a host ring or by a clone out of a device one, so the slot is never handed over
        and owned=False saves nothing here. It cannot be honoured literally either - yielding views
        would make a range's dtype view depend on its offset lining up with its element size, which
        the packing does not promise across mixed dtypes.

        A caller that takes slots through get_slots instead makes its own arrangement, and may hand
        views on. Ownership there belongs to that caller, not to this method.

        memory_limit caps HOST memory, and says nothing about a GPU. A device ring is bounded by a
        fraction of free DEVICE memory, with RUNAI_STREAMER_DEVICE_MEMORY_LIMIT as a target that the
        largest range can raise - so the ring can exceed that setting, but never the fraction. That
        bound does NOT apply to a dictated slot_shape: see below.

        slot_shape is (buffer_size, num_buffers) DICTATED by the caller, in place of sizing the ring
        from this request list. Distributed streaming needs it: the sizes derived here are floored by
        the largest range in THIS caller's share, so they differ between peers - and peers that pack
        to different slot sizes lay their ranges out differently.

        It says what SIZE, never WHERE. A device the C++ layer cannot write into still falls back to
        the host ring, and takes the dictated shape there instead - unless sent_from is set, which
        refuses instead of falling back.

        A dictated shape REPLACES the sizing, and with it both of the sizing's safety nets. The
        free-memory fraction is not consulted, so a device that cannot hold the shape raises an
        allocation error here rather than quietly using the host ring; and the host memory limit is
        not consulted either. A caller that dictates has taken both decisions, and a shape that will
        not fit is REFUSED here rather than quietly falling back to the host ring - a rank that fell
        back alone would lay its ranges out differently from the peers it broadcasts to.

        (The intended caller is distributed streaming, which will agree a shape from a reading of
        free memory taken across the group. Nothing implements that yet.)

        What is still checked is the one invariant a ring cannot do without: a buffer must hold the
        largest range. FilesRequestsIteratorWithBuffer raises if it does not."""
        # The previous stream has to be drained before another can start, because two things here are
        # single slots rather than per submission:
        #
        #   1. self.requests_iterator. Assigning the new one below drops the ONLY reference to the
        #      previous ring's pool - live_requests, which holds the other handle, is cleared a few
        #      lines after it - so numpy frees it while the C++ workers still hold raw range_dsts
        #      pointers into it. A use after free into reallocated heap, not merely a lost response.
        #   2. get_global_file_and_range resolves a response through self.requests_iterator. Even with
        #      the old pool kept alive, an earlier submission's buffer_index would be looked up against
        #      the NEW ring's buffer list: a different buffer, plausible looking bytes, and no error.
        #
        # Submission ids are unique and the responder demuxes by them, so attribution is not what
        # breaks - lifetime and ownership are. To lift this restriction and allow overlapping
        # streams: keep live_requests and outstanding across calls, hang the owning iterator off the
        # FilesRequest instead of off self, release buffers to that owner, and let each iterator live
        # until its last submission drains. Then delete this check.
        #
        # OUTSTANDING ALONE IS NOT ENOUGH. It counts responses not yet read from the library, and
        # ordered yield can read every one of them while the generator is still parked on its first
        # range - nothing outstanding, a whole stream still to hand over. live_requests is what is
        # still owed to the caller: it empties on a clean end, and the drain clears it on every other
        # one.
        if self.live_requests or self.outstanding > 0:
            raise ValueError(
                f"cannot start a new stream while {len(self.live_requests)} submission(s) and "
                f"{self.outstanding} response(s) are still live from the previous one - consume or "
                f"close get_chunks() before calling stream_files again"
            )

        if not homogeneous_paths([file_stream_request.path for file_stream_request in file_stream_requests]):
            raise RunaiStreamerInvalidInputException("Cannot stream files from multiple source types in parallel")

        # Normalised here too because this entry point is public in its own right.
        self.device_str = host_or_device(device)

        for file_stream_request in file_stream_requests:
            # first object-storage path resolves + applies the credentials to the streamer, once
            file_stream_request.path = self.handle_object_store(file_stream_request.path, self.streamer, credentials)

        # Free the previous ring FIRST. Two reasons, and the order matters for both: assigning below
        # evaluates the new ring before dropping the old, so without this both exist at the peak -
        # two device rings is twice the budget - and the free memory read below would count the
        # previous ring's slots as taken, sizing the next one against a device that is not as full as
        # it looks. Safe here because the guard above proved nothing is in flight.
        #
        # IN FLIGHT means in the library. The copies out of the previous ring are only ENQUEUED, and
        # the guard above cannot see them, so they are waited for here as they are on the way out.
        self._wait_for_copies_out_of_the_ring()
        self.requests_iterator = None

        # A ring in DEVICE memory when the destination is one the C++ layer can write into and it has
        # the room; otherwise the host ring and a copy per range, as before. The device ARGUMENT is
        # the switch - an engine asks for this by naming its device, which it has to do anyway, so
        # there is no second setting that could disagree with it. Decided before the probe below,
        # which it does not depend on: free memory and the range sizes name no mount.
        if slot_shape is not None:
            # CHECKED HERE, where the untrusted value arrives, rather than inside the ring. Every
            # other way to a ring goes through a sizing function that FLOORS the buffer at the
            # largest range; a dictated shape has no such floor, so this is the only path that can
            # carry a buffer too small to hold one.
            #
            # And a buffer that cannot hold a range reads it as NOTHING: next_chunks() can only
            # return an empty slice for it, next_request() then returns None, and the stream ends
            # with those bytes missing. Silent wrong weights, not an error.
            dictated_buffer, dictated_count = slot_shape
            largest = _largest_range(file_stream_requests)
            if dictated_buffer < largest:
                raise RunaiStreamerMemoryLimitException(
                    f"the ring shape asked for has {dictated_buffer}-byte buffers, which cannot "
                    f"hold the largest range ({largest} bytes); it would be read as nothing at all"
                )
            if dictated_count < 1:
                raise RunaiStreamerMemoryLimitException(
                    f"a ring needs at least one buffer, got {dictated_count}"
                )

        if sent_from and slot_shape is None:
            # A derived size is floored by the largest range in THIS rank's share, so peers derive
            # different sizes, split the range list across slots differently, and each decodes the
            # other's slot with the wrong list of ranges. The alignment alone does not save them:
            # agreeing where a range sits inside a slot is worth nothing without agreeing which
            # ranges are in it.
            raise ValueError(
                "a ring that will be sent from needs the slot shape its peers agreed, and this "
                "stream dictated none"
            )

        if max_ranges_per_slot is not None and slot_shape is None:
            # REFUSED, not ignored. A ring sized here from a byte budget would pack under the cap
            # but be SIZED without it, so the chosen slot is one the ring can never fill - the
            # split SlotBounds exists to prevent. The cap also only means anything to a caller
            # describing its slots to peers, and such a caller always dictates the shape.
            raise RunaiStreamerInvalidInputException(
                f"max_ranges_per_slot={max_ranges_per_slot} needs a dictated slot_shape: a ring "
                f"sized from a byte budget would be sized without the cap and packed under it"
            )

        support = device_support(self.device_str)
        free = device_free_memory(self.device_str) if support else None
        sizing = None
        if support is not None:
            if slot_shape is not None:
                sizing = slot_shape
            else:
                # ASKED OF THE LIBRARY, not read from the environment: the reader count is node wide
                # and divided between the processes on the node, and a ring sized from a second copy
                # of that rule would drift from the readers that fill it.
                #
                # ONLY WHERE THOSE READERS FILL THE RING. Object storage is served by its own pool,
                # sized by RUNAI_STREAMER_OBJ_CONCURRENCY, and a file system reader count there would
                # grow the ring for threads nothing builds. Any such path is enough: the rest of the
                # request cannot be drained by readers it does not have.
                readers = (1 if any(reads_object_storage(fc.path) for fc in file_stream_requests)
                           else runai_fs_readers_per_mount(
                               self.streamer, [fc.path for fc in file_stream_requests]))

                # THE SAME max_ranges_per_slot THE RING BELOW IS BUILT WITH. A size chosen without
                # it is a size for a packing the ring cannot produce.
                sizing = device_ring_sizing(free, file_stream_requests,
                                            SlotBounds(max_ranges=max_ranges_per_slot),
                                            readers=readers)

        if sizing is not None:
            buffer_size, num_buffers = sizing
            # DIRECT_IO_BLOCK rather than a probe: pread cannot target device memory, so the library
            # reads into its own pinned host staging and copies on from there. Nothing direct ever
            # lands on these slots, and the ring reads the block only when slots.direct_io is set.
            #
            # owned=False always, and memory_limit unread - see this method's docstring. A device
            # slot is reused, and the pool refuses an owned slot that is released with an event.
            #
            # Resolved ONCE, here, so the slots, the stream their event is recorded on, and the
            # index the library is told all take one value instead of re-resolving the spelling.
            resolved = resolve_device(self.device_str)

            try:
                self.requests_iterator = FilesRequestsIteratorWithBuffer(
                    buffer_size, num_buffers, file_stream_requests, DIRECT_IO_BLOCK, owned=False,
                    slots=device_slots(str(resolved), support.new_event, support.current_stream),
                    sent_from=sent_from,
                    max_ranges_per_slot=max_ranges_per_slot,
                )
            except torch.cuda.OutOfMemoryError as error:
                if slot_shape is None:
                    # A shape THIS LAYER derived, so there is no agreement to explain and no caller
                    # to tell what it asked for. Left as the allocator raised it: an engine that
                    # catches OutOfMemoryError to retry at a lower memory fraction must keep
                    # catching it.
                    raise
                # REFUSE, do not fall back. A dictated shape is an agreement between peers, and a
                # rank that quietly took the host ring instead would lay its ranges out differently
                # from everyone it is broadcasting to - the exact failure the shape exists to
                # prevent. So the stream ends here.
                #
                # Named rather than re-raised bare: the allocator's own message says nothing about
                # the shape, the device or what was free, and this lands after credentials, the
                # block probe and the device resolution have already run. It also usually means
                # something GREW on this device since the shape was agreed, because the group takes
                # the MINIMUM free memory across ranks before deciding - an anomaly worth naming.
                asked = buffer_size * num_buffers
                raise RunaiStreamerMemoryLimitException(
                    f"cannot build the ring this stream asks for on {resolved}: "
                    f"{num_buffers} x {naturalsize(buffer_size, binary=True)} = "
                    f"{naturalsize(asked, binary=True)}, with "
                    f"{naturalsize(free, binary=True) if free is not None else 'unknown'} free"
                ) from error
            # A vendor with no ordinals at all reports None, and 0 is then the only device there is.
            self._device = (support.api_type, 0 if resolved.index is None else resolved.index)

            # These slots may be CACHED blocks whose previous owner still has work queued on this
            # stream. Torch reuses them relying on stream order, and the C++ layer writes on its own
            # stream, which that order does not cover. Once is enough: the pool allocates every slot
            # here, and an unowned pool never allocates again.
            support.current_stream(str(resolved)).synchronize()
        else:
            if sent_from:
                # REFUSE, never fall back, WHATEVER brought us here. This branch is every route to
                # a host ring, and a host ring is read into directly: its ranges are placed
                # congruent with their file offsets, a layout that depends on the mount and on this
                # rank's address, which a peer computing the layout cannot reproduce. A rank that
                # took it alone would send bytes its peers decode at the wrong offsets.
                #
                # Guarded on sent_from alone rather than on the cause, so a later change that opens
                # a new way into this branch cannot quietly give a sender a ring it cannot send.
                why = ("the library cannot read into that device" if support is None
                       else "no ring fits on it")
                raise ValueError(
                    f"no ring on {self.device_str} that this stream can be sent from: {why}"
                )

            if support is not None:
                # The BUDGET, not free memory: it is the number that refused the ring, and a limit
                # far below free memory is the usual reason.
                why = ("torch cannot measure its free memory" if free is None else
                       f"its ring budget is "
                       f"{naturalsize(device_ring_budget(free, file_stream_requests), binary=True)} "
                       f"of the {naturalsize(free, binary=True)} free")
                logger.warning(
                    f"[RunAI Streamer] no device ring on {self.device_str}: {why}, and a ring needs "
                    f"at least {naturalsize(device_ring_floor(file_stream_requests), binary=True)}"
                    f" - reading into host memory and copying to the device instead"
                )
            # The ring is laid out to the block the mounts require, measured by the library.
            #
            # A submission is all filesystem or all object storage - mixing them is rejected with
            # UnsupportedBackendMix, and homogeneous_paths() above says the same thing on this side -
            # so the first path decides for the whole list. An object-storage submission has no mount,
            # no O_DIRECT and no alignment requirement, so it skips the probe entirely rather than
            # asking a question that can only answer "nothing to measure".
            #
            # Asked AFTER handle_object_store() above, so these paths are the ones that will be read.
            paths = [request.path for request in file_stream_requests]
            object_storage = bool(paths) and (is_s3_path(paths[0]) or is_gs_path(paths[0])
                                              or is_azure_path(paths[0]))

            direct_block = (DIRECT_IO_BLOCK if object_storage or not paths
                            else runai_probe_direct_block_size(self.streamer, paths))

            # Only a host ring read to a host destination hands its slots over, because that is the
            # only case where the caller receives the SLOT itself. A device destination gets a copy -
            # .to() out of this ring - so the slot is reused and handing it over would throw away a
            # buffer per submission and fault a fresh one in, for nothing.
            #
            # Keyed on the DESTINATION, never on "the caller cannot see the slot because we yield
            # tensor.to(device)": .to() RETURNS SELF when the device already matches, so that reading
            # hands the live slot back on any ring whose memory is already on the target.
            self._device = (RUNAI_FILE_STREAMER_DEVICE_CPU, 0)
            hands_over = owned and self.device_str == "cpu"
            if slot_shape is not None:
                # The memory limit is not consulted - see the docstring. Note what is ALLOCATED is
                # larger than what is dictated on this ring: a host slot reserves pad room so a
                # direct read can land congruently, so each slot costs buffer_size plus up to
                # RUNAI_STREAMER_MAX_PADS_PER_BUFFER blocks. The device branch above does not, since
                # nothing reads directly into a device.
                buffer_size, num_buffers = slot_shape
                self.requests_iterator = FilesRequestsIteratorWithBuffer(
                    buffer_size, num_buffers, file_stream_requests, direct_block, owned=hands_over,
                    max_ranges_per_slot=max_ranges_per_slot,
                )
            else:
                self.requests_iterator = FilesRequestsIteratorWithBuffer.with_memory_mode(
                    file_stream_requests, memory_limit, direct_block, hands_over, ring_buffers,
                )
        # Built from the request list, which is where the file order is defined.
        self.yield_order = yield_order_for(file_stream_requests)

        self.live_requests = {}
        # Ranges of each live submission not yet HANDED OVER, which is not the same as not yet
        # received once responses are reordered. See the release in get_chunks.
        self.ranges_not_yielded = {}
        # Submissions the library has reported complete. Only to check our own counting - see the
        # release in get_chunks.
        self.reported_done = set()
        # When each submission's last RESPONSE arrived. Its slot is full from that moment but cannot
        # be refilled until the last range has been handed over, and the wait between the two is what
        # coarse recycling costs: one straggler pins the whole slot.
        self.outstanding = 0

        self._submit_while_buffers_free()

    def stream_files_into(
        self,
        file_stream_requests: List[FileChunks],
        dst_tensors: List[List[torch.Tensor]],
        credentials: Optional[S3Credentials] = None,
    ) -> None:
        """Stream file ranges directly into caller-provided contiguous CPU tensors.

        Bypasses the staging ring buffer completely: zero extra host staging memory
        and no memory-limit rejection even when a single range exceeds
        RUNAI_STREAMER_MEMORY_LIMIT. Destination tensor references are kept alive
        until __exit__ (runai_end()) returns.
        """
        if self._unknown_error:
            raise ValueError(
                "cannot start a new stream after UnknownError - exit the FileStreamer "
                "context (runai_end()) before reusing destination buffers"
            )
        if self.live_requests or self.outstanding > 0:
            raise ValueError(
                f"cannot start a new stream while {len(self.live_requests)} submission(s) and "
                f"{self.outstanding} response(s) are still live from the previous one - consume or "
                f"close get_chunks() before calling stream_files_into again"
            )
        if len(file_stream_requests) != len(dst_tensors):
            raise ValueError(
                f"file_stream_requests ({len(file_stream_requests)}) and dst_tensors "
                f"({len(dst_tensors)}) must have the same length"
            )
        if not homogeneous_paths([req.path for req in file_stream_requests]):
            raise RunaiStreamerInvalidInputException(
                "Cannot stream files from multiple source types in parallel"
            )

        # Validate every input (including duplicate file IDs and range offsets)
        # before mutating streamer state or initializing object-store clients.
        yield_order = yield_order_for(file_stream_requests)
        direct_dst_refs: List[Any] = []
        dst_views: Dict[Tuple[int, int], torch.Tensor] = {}
        dst_byte_ranges: List[Tuple[int, int, str, int]] = []
        flat_dsts: List[int] = []
        non_empty_files: List[FileChunks] = []
        sentinel_ptr = self._zero_sentinel.data_ptr()

        for file_chunks, file_dsts in zip(file_stream_requests, dst_tensors):
            if len(file_chunks.offsets) != len(file_chunks.sizes):
                raise ValueError(
                    f"file {file_chunks.path!r} has {len(file_chunks.offsets)} offsets "
                    f"but {len(file_chunks.sizes)} sizes"
                )
            if len(file_chunks.sizes) != len(file_dsts):
                raise ValueError(
                    f"file {file_chunks.path!r} has {len(file_chunks.sizes)} ranges "
                    f"but {len(file_dsts)} destination tensors"
                )
            if len(file_chunks.sizes) >= UINT32_LIMIT:
                raise ValueError(
                    f"file {file_chunks.path!r} range count {len(file_chunks.sizes)} "
                    f"exceeds uint32 limit"
                )
            if not file_chunks.sizes:
                continue
            non_empty_files.append(file_chunks)
            for range_idx, (offset, size, dst) in enumerate(
                zip(file_chunks.offsets, file_chunks.sizes, file_dsts)
            ):
                if isinstance(offset, bool) or not isinstance(offset, int) or not (0 <= offset < UINT64_LIMIT):
                    raise ValueError(
                        f"range offset ({offset}) for {file_chunks.path!r} range {range_idx} "
                        f"must fit an unsigned 64-bit integer"
                    )
                if isinstance(size, bool) or not isinstance(size, int) or not (0 <= size < UINT64_LIMIT):
                    raise ValueError(
                        f"range size ({size}) for {file_chunks.path!r} range {range_idx} "
                        f"must fit an unsigned 64-bit integer"
                    )
                if not torch.is_tensor(dst) or dst.device.type != "cpu":
                    raise ValueError(
                        f"destination tensor for {file_chunks.path!r} range {range_idx} "
                        f"must be a CPU torch.Tensor"
                    )
                if not dst.is_contiguous():
                    raise ValueError(
                        f"destination tensor for {file_chunks.path!r} range {range_idx} "
                        f"must be contiguous"
                    )
                if dst.is_conj() or dst.is_neg():
                    raise ValueError(
                        f"destination tensor for {file_chunks.path!r} range {range_idx} "
                        f"must not be a conjugate or negative view"
                    )
                if dst.nbytes != size:
                    raise ValueError(
                        f"destination tensor byte size ({dst.nbytes}) does not match "
                        f"range size ({size}) for {file_chunks.path!r} range {range_idx}"
                    )
                direct_dst_refs.append(dst)
                if size == 0:
                    dst_views[(file_chunks.id, range_idx)] = torch.empty(
                        0, dtype=torch.uint8, device="cpu"
                    )
                    flat_dsts.append(dst.data_ptr() or sentinel_ptr)
                else:
                    # Contiguous singletons (e.g. torch.empty(2)[::2], stride (2,)) keep
                    # their non-unit stride under reshape(-1), which makes view(uint8)
                    # fail. Build a unit-stride alias of the same storage first.
                    unit_stride_view = torch.as_strided(
                        dst.detach(),
                        (dst.numel(),),
                        (1,),
                        dst.storage_offset(),
                    )
                    dst_views[(file_chunks.id, range_idx)] = unit_stride_view.view(torch.uint8)
                    ptr = dst.data_ptr()
                    dst_byte_ranges.append((ptr, ptr + size, file_chunks.path, range_idx))
                    flat_dsts.append(ptr)

        if len(dst_byte_ranges) > 1:
            dst_byte_ranges.sort()
            for (
                (_, prev_end, prev_path, prev_idx),
                (cur_start, _, cur_path, cur_idx),
            ) in zip(dst_byte_ranges, dst_byte_ranges[1:]):
                if cur_start < prev_end:
                    raise ValueError(
                        f"destination buffers for {prev_path!r} range {prev_idx} and "
                        f"{cur_path!r} range {cur_idx} overlap in memory"
                    )

        resolved_paths = [
            self.handle_object_store(req.path, self.streamer, credentials)
            for req in file_stream_requests
        ]
        for req, resolved_path in zip(file_stream_requests, resolved_paths):
            req.path = resolved_path

        self.device_str = "cpu"
        self._device = (RUNAI_FILE_STREAMER_DEVICE_CPU, 0)
        self._wait_for_copies_out_of_the_ring()
        self.requests_iterator = _DirectRequestsIterator(dst_views)
        # Accumulate rather than replace: runai_request requires every submitted
        # destination buffer to stay alive until runai_end() joins all workers.
        self._direct_dst_refs.extend(direct_dst_refs)
        self.yield_order = yield_order
        self.live_requests = {}
        self.ranges_not_yielded = {}
        self.reported_done = set()
        self.outstanding = 0

        request = FilesRequest()
        for file_chunks in non_empty_files:
            request.append(file_chunks, 0)

        if request.num_ranges == 0:
            return

        request.range_dsts = flat_dsts
        try:
            submission_id = runai_request(
                self.streamer,
                [file_request.path for file_request in request.files],
                [len(file_request.sizes) for file_request in request.files],
                [offset for file_request in request.files for offset in file_request.offsets],
                [size for file_request in request.files for size in file_request.sizes],
                request.range_dsts,
                *self._device,
            )
        except ValueError as exc:
            error_code = getattr(exc, "error_code", None)
            if error_code == UNKNOWN_ERROR_CODE:
                self._unknown_error = True
            elif error_code is None:
                unknown_msg = runai_response_str(UNKNOWN_ERROR_CODE)
                unknown_text = (
                    unknown_msg.decode("utf-8", errors="replace")
                    if isinstance(unknown_msg, (bytes, bytearray))
                    else str(unknown_msg)
                )
                if unknown_text in str(exc):
                    self._unknown_error = True
            raise
        self.live_requests[submission_id] = request
        self.ranges_not_yielded[submission_id] = request.num_ranges
        self.outstanding = request.num_ranges

    def _submit_while_buffers_free(self) -> None:
        """Fill the ring: build and submit a request for every free buffer, until the data runs out.

        Keeping every buffer busy is the whole point - the C++ layer then always has work queued behind
        the submission being consumed, so the request boundary stops being a barrier. It is not extra
        parallelism: one submission already spans every worker (Assigner::assign divides its bytes across
        _num_workers).

        Removing that barrier is not the whole story, though, and the comment used to claim it was.
        Depth also helps when there is NO barrier to remove - a model small enough that the ring spans it
        and never recycles. Measured on Llama-3-8B over S3, 4 buffers beat 1 by 2.06% (n=11/10,
        permutation p=0.0043). The mechanism is not established; candidates are per-worker work
        granularity and interleaving at workload boundaries. Keep the depth, do not trust an argument
        that says it cannot matter here.

        The three range arrays are flat and grouped by file, in the order of paths - which is the order
        the request's files are in, and the order range_dsts was built in, so they pass through as is.

        range_dsts are RAW ADDRESSES into the ring's buffers: they keep nothing alive. A buffer must
        outlive its submission, until that submission's last response has been consumed - which is
        exactly when get_chunks releases it back to the pool."""
        while True:
            if not self.requests_iterator.has_free_buffer():
                if self.outstanding > 0:
                    return    # a response will free one; do not block the drain
                # Nothing in flight and nothing free: every slot is waiting on its clones. Returning
                # here would end the stream with data unsent - the caller's loop runs while
                # live_requests is non-empty, and we just emptied it.
                self.requests_iterator.wait_for_free_buffer()

            request = self.requests_iterator.next_request()
            if request is None:
                return    # no data left to submit; the live submissions still have to be drained

            submission_id = runai_request(
                self.streamer,
                [file_request.path for file_request in request.files],
                [len(file_request.sizes) for file_request in request.files],
                [offset for file_request in request.files for offset in file_request.offsets],
                [size for file_request in request.files for size in file_request.sizes],
                request.range_dsts,
                *self._device,
            )
            self.live_requests[submission_id] = request
            self.ranges_not_yielded[submission_id] = request.num_ranges
            self.outstanding += request.num_ranges

    # This function iterates over the ready ranges of every live submission, in whatever order the C++
    # layer completes them. The indexes in a response are relative to its own submission and need to be
    # translated to the global index in the chunks list, which is what the response's request does.
    def get_chunks(self) -> Iterator:
        """ITERATE ON ONE STREAM, for a device destination.

        A clone is enqueued on whatever stream is current at the yield that produced it, and ONE event
        per slot is recorded when that slot's last range is handed over. Both are the caller's stream
        on purpose: torch's allocator is stream scoped, so a clone enqueued elsewhere cannot reuse the
        memory the consumer is freeing.

        A caller that moves to another stream part way through is REFUSED, when the slot it is on is
        released. One event marks the copies on one stream, so the slot would be refilled while copies
        on the first stream still read it - wrong bytes, nothing raised. Covering it instead would mean
        an event per stream per slot, which nothing asks for: a rank loads a model on one stream.

        The DEVICE needs no such care. It is resolved once in stream_files and bound into the ring."""
        if not self.streamer:
            raise ValueError("Streamer not initialized")

        try:
            # Asked once: the ring's memory does not change under a stream. Inside the try and behind
            # the live_requests check, because there is no iterator at all until stream_files has run
            # - get_chunks() before it is an empty generator, not an error.
            new_event = (self.requests_iterator.slots.new_event if self.live_requests else None)
            device_ring = new_event is not None
            current_stream = (self.requests_iterator.slots.current_stream if device_ring else None)
            if device_ring:
                self._clone_stream = current_stream()

            # self.streamer too: __exit__ ends the handle and clears it, and a generator can be
            # resumed after that - which passed a freed handle to the library and crashed. Closing
            # one is safe either way: GeneratorExit lands at the yield, so this loop is not re-entered.
            while self.live_requests and self.streamer:
                # runai_response blocks indefinitely (timeout 0) and returns None only on teardown. It
                # serves whichever submission completed a range first, so responses INTERLEAVE.
                response = runai_response(self.streamer)
                if response is None:
                    return    # teardown: no further responses are coming
                # Not the release trigger any more: under reordering a submission's last response
                # can arrive before its earlier ranges have been handed over. Kept as a check on the
                # counting below, because the library sets it exactly once per submission.
                ret, submission_id, file_relative_index, range_relative_index, done = response
                self.outstanding -= 1

                # Demux: the response names its own submission, and that submission names the request
                # whose frozen bases interpret it. An unknown id means a response from a submission this
                # streamer never made or has already retired - reading it would return wrong data. Use
                # if/raise (not assert) so this data-integrity check is not stripped under `python -O`.
                request = self.live_requests.get(submission_id)
                if request is None:
                    raise ValueError(f"response for unknown submission {submission_id}")

                if done:
                    self.reported_done.add(submission_id)

                # any per-sub-range error fails the whole stream (fail-fast); the finally below then
                # drains every live submission, not just this one
                if ret != SUCCESS_ERROR_CODE:
                    if ret == UNKNOWN_ERROR_CODE:
                        self._unknown_error = True
                    raise ValueError(
                        f"Could not receive response from libstreamer due to: {runai_response_str(ret)}"
                    )

                file_id, range_index, range_buffer = self.requests_iterator.get_global_file_and_range(
                    request, file_relative_index, range_relative_index
                )
                # One dimensional, shape (1, n), uint8 as the requests_iterator made it. Built from
                # whatever the slot is MADE of: a host ring hands out a numpy view, a device ring a
                # torch one, and from_numpy accepts only the first.
                tensor = (range_buffer if torch.is_tensor(range_buffer)
                          else torch.from_numpy(range_buffer)).view(1, -1)

                # Park it, or take back the run it completes. Nothing is handed over for a response
                # that arrived early, so a response and a yield stop being one to one.
                #
                # The move to the device happens below, at the yield. A parked view costs nothing;
                # a parked device tensor would be a copy.
                #
                # Parking cannot stall the stream only because submissions are ISSUED in ordinal
                # order - next_request takes files in list order - so whatever the parked views are
                # waiting for is already in flight. Issue them out of that order and parked views
                # could hold every slot while the range they wait for has not been submitted.
                ready = self.yield_order.arrived(
                    file_id, range_index, (submission_id, request, file_id, range_index, tensor)
                )

                for ready_id, ready_request, ready_file, ready_index, ready_tensor in ready:
                    if device_ring:
                        # The owned tensor. Enqueued on the CALLER's stream and not waited on: stream
                        # order already puts it before whatever they do with the tensor next. It is
                        # also what makes the slot reusable at all - .to() below would return self.
                        ready_tensor = ready_tensor.clone()
                    elif self.device_str != "cpu":
                        ready_tensor = ready_tensor.to(self.device_str)
                    yield ready_file, ready_index, ready_tensor

                    # Resumed past the yield, so the consumer is done with this tensor. The buffer may
                    # be recycled once its LAST RANGE HAS BEEN HANDED OVER - not when its last response
                    # arrived, which under reordering is earlier and would recycle a slot that parked
                    # views still point into. Refilling here is also what provides backpressure: no new
                    # I/O is issued until a buffer actually comes free.
                    self.ranges_not_yielded[ready_id] -= 1
                    if self.ranges_not_yielded[ready_id] == 0:
                        # Our arithmetic against the library's own count. They can only disagree if
                        # this side is wrong, and the symptom would otherwise be a stuck generator:
                        # a slot never released, so no submission ever retires.
                        if ready_id not in self.reported_done:
                            raise ValueError(
                                f"submission {ready_id} ran out of ranges before the library "
                                f"reported it complete"
                            )
                        self.reported_done.discard(ready_id)
                        del self.ranges_not_yielded[ready_id]
                        del self.live_requests[ready_id]
                        # The clones out of this slot are enqueued, not finished. The event marks the
                        # last of them, and the pool holds the slot until it completes - nothing else
                        # orders the C++ layer's next write against our stream.
                        ready_event = None
                        if device_ring:
                            stream = current_stream()
                            # The contract this docstring states, CHECKED rather than trusted. One
                            # event marks the copies on one stream, so copies left on another are
                            # never waited for: the slot is refilled while they still read it, and
                            # the caller's tensors change under it with nothing raised.
                            if stream != self._clone_stream:
                                raise ValueError(
                                    "get_chunks moved to another stream part way through - every "
                                    "range of one stream must be read on the stream it started on, "
                                    "because one event per slot can only mark the copies on one"
                                )
                            ready_event = new_event()
                            # ON THE RING'S OWN DEVICE, which the ring bound when it was built. An
                            # event given no stream records on whichever device is current instead,
                            # and would clear at once rather than when the clones finish - freeing
                            # the slot while they are still reading it.
                            ready_event.record(stream)
                            # It serves the teardown as well as the pool. Recorded after this slot's
                            # last copy, so on a stream that runs to the end the newest one is after
                            # every copy there is.
                            self._clone_event = ready_event
                        # The ring is gone once the context has exited, and a generator can still be
                        # resumed past that point. Nothing to hand the slot back to, and nothing will
                        # write into it again - runai_end joined the workers before it was freed.
                        if self.requests_iterator is not None:
                            self.requests_iterator.release(ready_request, ready_event)
                            self._submit_while_buffers_free()
        finally:
            self.drain_live_submissions()

    def get_slots(self) -> Iterator:
        """WHOLE SLOTS instead of ranges, in the order they were submitted.

        The distributed path broadcasts a slot, so it wants the slot and not its contents one at a
        time. Two differences from get_chunks, and both matter:

        A slot is handed over once every range in it has ARRIVED. get_chunks releases on the last
        range being HANDED OVER, which is a later moment - there is no per range handover here, so
        the slot is ready as soon as it is full.

        IN SUBMISSION ORDER, never completion order. Submissions interleave, so a later slot can
        fill first, while a peer reading this stream expects slot 0 then slot 1. A full slot waits
        for its turn, the way yield_order parks a range. live_requests is written when a submission
        is issued and deleted when it retires, so its first key is the oldest one still live.

        Send an event back - gen.send(event) - to say when the slot may be refilled. The slot goes
        back to the pool on that resume, so the consumer must have finished reading it by then: for
        a device ring that means an event recorded after the broadcast AND after any copy out of the
        slot. A host ring takes None, because nothing there is only enqueued.

        ORDERING ACROSS STREAMS IS THE CALLER'S. get_chunks records the event itself, so it can
        refuse a caller that moved to another stream. Here the event arrives already recorded and
        nothing can ask which stream that was. A caller that records slot N on one stream and N+1 on
        another leaves the teardown waiting on the second while the first is still reading.

        It yields the REQUEST, not a description of what is in the slot. Which ids those ranges
        carry for the consumer is the caller's business - this layer never saw a partition.
        """
        if not self.streamer:
            raise ValueError("Streamer not initialized")

        received: Dict[int, int] = {}
        finished: Dict[int, Any] = {}

        try:
            # INSIDE the try and behind the live_requests check, as in get_chunks. A raise out here
            # would leave every submission undrained, and the workers writing into a ring the next
            # stream_files frees. Nothing is live when there is no iterator either, so the stream
            # this records would belong to work that is not ours.
            #
            # The teardown reads it. __exit__ frees the ring, and the last slot's readers - a copy
            # out of it, and on the distributed path a broadcast - are only ENQUEUED.
            if self.live_requests and self.requests_iterator is not None:
                slot_memory = self.requests_iterator.slots
                if slot_memory.new_event is not None:
                    self._clone_stream = slot_memory.current_stream()

            # self.streamer too: __exit__ ends the handle and clears it, and a generator can be
            # resumed after that. Asking a freed handle for a response is a use after free, and the
            # answer could not arrive anyway - runai_end has joined the workers.
            while self.live_requests and self.streamer:
                response = runai_response(self.streamer)
                if response is None:
                    return    # teardown: no further responses are coming

                ret, submission_id, _, _, done = response
                self.outstanding -= 1

                request = self.live_requests.get(submission_id)
                if request is None:
                    raise ValueError(f"response for unknown submission {submission_id}")

                if done:
                    self.reported_done.add(submission_id)

                if ret != SUCCESS_ERROR_CODE:
                    if ret == UNKNOWN_ERROR_CODE:
                        self._unknown_error = True
                    raise ValueError(
                        f"Could not receive response from libstreamer due to: {runai_response_str(ret)}"
                    )

                received[submission_id] = received.get(submission_id, 0) + 1
                if received[submission_id] == request.num_ranges:
                    if submission_id not in self.reported_done:
                        raise ValueError(
                            f"submission {submission_id} received every range before the library "
                            f"reported it complete"
                        )
                    finished[submission_id] = request

                # Oldest first, stopping at the first that is not full.
                while self.live_requests:
                    ready_id = next(iter(self.live_requests))
                    if ready_id not in finished:
                        break
                    if self.requests_iterator is None:
                        # The context exited while this generator was parked at a yield. There is no
                        # ring left to describe a slot with, and nothing will write into one again.
                        return

                    ready_request = finished.pop(ready_id)

                    # BEFORE the release, which clears the request's buffer index.
                    slot = self.requests_iterator.slot_memory_of(ready_request)
                    ready_event = yield ready_request, slot

                    # Serves the teardown as well as the pool: the newest one is after every read of
                    # every slot handed over so far.
                    if ready_event is not None:
                        self._clone_event = ready_event

                    self.reported_done.discard(ready_id)
                    del received[ready_id]
                    self.ranges_not_yielded.pop(ready_id, None)
                    del self.live_requests[ready_id]

                    # Checked again: the resume above is where the context can have exited, and it
                    # is this yield that resumes.
                    if self.requests_iterator is not None:
                        self.requests_iterator.release(ready_request, ready_event)
                        self._submit_while_buffers_free()
        finally:
            self.drain_live_submissions()

    def drain_live_submissions(self) -> None:
        """Consume the responses still owed by every live submission, however this generator ended.

        range_dsts are raw addresses into the ring's buffers, so a range still in flight writes into
        memory the next stream_files has already freed and handed to another submission - and its late
        response is then delivered to that submission's loop, which rejects it as unknown and abandons
        ITS responses in turn, so the streamer never recovers. A finally covers every exit: the
        fail-fast raises above, and a caller abandoning the generator (break, or raising inside its for
        loop - which safetensors_pytorch does), since closing a generator resumes it there."""
        # self.streamer is already cleared if the generator is collected after __exit__; runai_end has joined
        # the workers by then, so there is nothing left to wait for and the handle must not be touched.
        if self.streamer:
            while self.outstanding > 0:
                response = runai_response(self.streamer)
                if response is None:
                    break   # teardown: no further responses are coming
                if response[0] == UNKNOWN_ERROR_CODE:
                    self._unknown_error = True
                self.outstanding -= 1
        # Zero it even when the loop above could not run. Safe, and that needs saying, because this is
        # the counter stream_files' use-after-free guard reads: both paths that skip the loop mean the
        # responder is gone (runai_end has joined the workers), so no range can still be writing into
        # the pool. Leaving a stale count instead makes the guard reject every later stream_files on
        # this object - a FileStreamer re-entered after a generator outlived its context is bricked.
        self.outstanding = 0
        # BEFORE live_requests is cleared, which is the only record that a slot was still taken -
        # and a taken slot's copies have no event of their own. Without this the teardown would wait
        # on the event of some earlier slot, which completes before those copies.
        if self.live_requests:
            self._clone_event = None
        self.live_requests = {}
        self.ranges_not_yielded = {}
        self.reported_done = set()
        # A parked payload is a VIEW into a ring slot, so these are not only counters: a stream that
        # ended with ranges still parked would hold those slots after the ring itself is dropped.
        # Here, because both paths above end with the library no longer writing into them.
        self.yield_order.discard_parked()

