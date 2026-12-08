# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2025 Roman Baron
# SPDX-FileCopyrightText: Copyright (c) 2026 Jan Bernlöhr
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from typing import Any, Callable, List, NamedTuple, Tuple, Optional
from collections import deque
from functools import partial
import bisect
import ctypes
import enum
import numpy as np
import os
import humanize

from runai_model_streamer.file_streamer.slot_pool import Slot, SlotPool
from runai_model_streamer.libstreamer.libstreamer import runai_probe_direct_block_size

import logging

logger = logging.getLogger(__name__)

RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME = "RUNAI_STREAMER_MEMORY_LIMIT"
DEFAULT_MEMORY_LIMIT_STRING = "40000000000" # 40 GB

RUNAI_STREAMER_RING_BUFFERS_ENV_VAR_NAME = "RUNAI_STREAMER_RING_BUFFERS"

# The depth also sets the buffer size, which under owned=True is how much a retained tensor keeps
# alive: a tensor is a view into its buffer, so holding one holds all of it. Deep and small beats
# shallow and large for that, and costs no throughput.
DEFAULT_RING_BUFFERS = 18

# A HARD CAP, and only when it is set. It used to default to 8 GiB and act as a TARGET the data
# could raise, which made a configured number decide the slot size while the model decided nothing.
RUNAI_STREAMER_DEVICE_MEMORY_LIMIT_ENV_VAR_NAME = "RUNAI_STREAMER_DEVICE_MEMORY_LIMIT"

# Two slots is where reading and sending overlap at all: a slot is refilled only once it has been
# handed over, so one slot never overlaps anything.
#
# The total is split between them, so more slots means smaller ones, and a slot is released only
# once its LAST range has been handed over - so a large slot waits for its slowest range.
#
# PART OF THE CONTRACT BETWEEN RANKS, through the size rather than the count: the total is split
# by this, so ranks given different counts agree different sizes and check_the_group_agreed raises.
# The COUNT they end up with may still differ - a rank that cannot allocate the agreed depth drops
# to one slot by itself, which changes no collective.
RUNAI_STREAMER_DEVICE_RING_SLOTS_ENV_VAR_NAME = "RUNAI_STREAMER_DEVICE_RING_SLOTS"
DEFAULT_DEVICE_RING_SLOTS = 4

# Capped rather than refused, as the C++ side caps its worker counts: a number far above this is a
# typo, not a request worth failing a load over. The depth is walked down one slot at a time where
# the allowance is short, and every slot is allocated before the first read.
MAX_DEVICE_RING_SLOTS = 1024

# The least a device ring may hold IN TOTAL, whatever the ranges are. A ring below this cannot cover
# the round trip of filling a slot, handing it over and refilling it, so the readers wait on the ring
# rather than on the storage. A model of small tensors would otherwise get a slot of kilobytes.
#
# A TOTAL, not a per-slot floor. What a ring can sustain follows the bytes it holds, and the same
# bytes split two ways or eight measure the same; a per-slot number only matched a total by accident
# of the slot count.
#
# SETTABLE, unlike the limit and the fraction beside it, which can only ever LOWER the ring. How
# much a ring must hold depends on the storage behind it, and that is not known here: storage that
# answers slowly needs more bytes in flight to keep the device busy, and object storage answers far
# more slowly than a local disk.
#
# IN GIBIBYTES, and the name says so. The ring is sized in gibibytes whatever anyone types, and a
# byte count for a figure of this size is a row of digits nobody can read back.
RUNAI_STREAMER_DEVICE_RING_MIN_TOTAL_GIB_ENV_VAR_NAME = "RUNAI_STREAMER_DEVICE_RING_MIN_TOTAL_GIB"
DEFAULT_DEVICE_RING_MIN_TOTAL_GIB = 8

# Added per reader above that minimum. More readers reach a higher rate, and a higher rate empties
# the ring sooner, so the bytes it must hold grow with them.
DEVICE_RING_PER_READER = 1 << 30

# Of what the device has FREE, not of what it has. The ring is transient and the caller is about to
# fill the rest with the model it is loading.
RUNAI_STREAMER_DEVICE_MEMORY_FRACTION_ENV_VAR_NAME = "RUNAI_STREAMER_DEVICE_MEMORY_FRACTION"
DEFAULT_DEVICE_MEMORY_FRACTION = 0.5

RUNAI_STREAMER_MAX_PADS_PER_BUFFER_ENV_VAR_NAME = "RUNAI_STREAMER_MAX_PADS_PER_BUFFER"
DEFAULT_MAX_PADS_PER_BUFFER = 1024

class RunaiStreamerMemoryLimitException(Exception):
    pass


class MemoryCapMode(enum.Enum):
    unlimited = 1
    limited = 2
    largest_chunk = 3

class FileChunks:
    """One file plus the ranges to read from it. A range is an arbitrary (offset, size) within the
    file: ranges need not be contiguous with each other and need not be ordered.

    offsets and sizes are parallel lists rather than a list of (offset, size) pairs because they are
    exactly the C layer's range_offsets / range_sizes arrays - they pass through with no per-range
    object, which matters at a few hundred thousand tensors per model."""

    def __init__(self, id: int, path: str, offsets: List[int], sizes: List[int],
                 dst_overrides: Optional[List[Optional[int]]] = None) -> None:
        if len(offsets) != len(sizes):
            raise ValueError(
                f"offsets ({len(offsets)}) and sizes ({len(sizes)}) must be parallel"
            )
        self.id = id # the id of the file chunk must be unique in the context of a single stream_files request
        self.path = path
        self.offsets = offsets
        self.sizes = sizes

        # [S3-GIANT-SPLIT] Optional per-range absolute destinations. None = land in a ring
        # slot as before; an integer = that exact host address (a pre-allocated final
        # buffer segment), bypassing the ring entirely. The C layer takes absolute
        # addresses per range, so an override only swaps the landing zone.
        self.dst_overrides = dst_overrides if dst_overrides is not None else [None] * len(sizes)

    @staticmethod
    def contiguous(id: int, path: str, offset: int, sizes: List[int]) -> "FileChunks":
        """The common case: sizes laid out back to back in the file, starting at offset."""
        offsets = []
        running = offset
        for size in sizes:
            offsets.append(running)
            running += size
        return FileChunks(id, path, offsets, sizes)

    def total_size(self) -> int:
        return sum(self.sizes)

    def ring_binary_size(self) -> int:
        """Bytes this FileChunks occupies in the ring: overridden ranges land elsewhere."""
        return sum(s for s, o in zip(self.sizes, self.dst_overrides) if o is None)

    def max_chunk_size(self) -> int:
        return max(self.sizes)

    def __repr__(self) -> str:
        """Provides a clear string representation for the object."""
        return (f"FileChunks(id='{self.id}', path='{self.path}', "
                f"num_ranges={len(self.sizes)}, total_size={self.total_size()})")

class FilesRequest:
    """One submission: the files to read, plus a destination for every range.

    range_dsts is flat and in flattened range order (file 0's ranges, then file 1's, ...) - it IS the
    array handed to runai_request, and the same array response-time lookup indexes. file_base holds
    each file's first flat position, so mapping a response's (file_index, range_index) to a
    destination is O(1) rather than a prefix-sum walk per response.

    range_base is the other half of that mapping: each file's first GLOBAL range index, i.e. how many
    of that file's ranges earlier requests already covered. Both bases are frozen when the file is
    appended, which is what makes a request self-describing - everything needed to interpret one of
    its responses is in the request object, not in iterator state that has since moved on. That is the
    prerequisite for keeping several submissions in flight at once."""

    def __init__(self) -> None:
        self.files: List[FileChunks] = []
        self.file_base: List[int] = []
        self.range_base: List[int] = []
        self.num_ranges = 0
        self.range_dsts: List[int] = []
        # Which ring buffer this request was packed into. None once released - a request outlives its
        # buffer, since the caller may still hold the request object after the data has been consumed.
        self.buffer_index: Optional[int] = None

    def append(self, file_chunks: FileChunks, range_base: int) -> None:
        self.file_base.append(self.num_ranges)
        self.range_base.append(range_base)
        self.num_ranges += len(file_chunks.sizes)
        self.files.append(file_chunks)

    def flat_index(self, file_index: int, range_index: int) -> int:
        return self.file_base[file_index] + range_index

    def global_range_index(self, file_index: int, range_index: int) -> int:
        return self.range_base[file_index] + range_index


# The block size a direct read must line up with.
#
# ASKED OF THE LIBRARY, never restated here. This side pads the ring so each range's destination is
# congruent with its file offset; the library tests that congruence against its own number. A second
# copy could drift, and the mismatch would raise nothing - destinations would simply stop being
# congruent and direct reads would quietly become buffered ones.
#
# Not per path. Alignment belongs to the mount, and different mounts are served by different engines -
# but congruence at a power of two implies congruence at every smaller one, so this one value covers
# every mount a request touches. The library treats it as a ceiling it stays under.
#
# Resolved at import, like the library handle it comes from (libstreamer/__init__.py opens the .so at
# module scope). It must not change under a running streamer: the ring is laid out against it once.
# The layout block, resolved PER REQUEST from the mounts the paths actually live on - see
# direct_block_for() in the library. This module-level value is only the fallback used when no
# streamer handle is available to ask with, and equals the host page size.
DIRECT_IO_BLOCK = os.sysconf("SC_PAGESIZE")

def _alloc_slot(slot_size: int) -> Slot:
    """A fresh slot, with room for the pads a direct read needs.

    The extra room is what _place() moves an address within to match its file offset. Without it no
    range could be read directly.

    The base is aligned only as a convenience - _place() works in absolute addresses, so it reaches a
    congruent address from any base. That is why the page size serves here while the pads use the
    probed block.

    A free function, not a method: the pool keeps the allocator it is given, and a bound method would
    make it reference the iterator that owns it - a cycle refcounting cannot break.
    """
    raw = np.empty(slot_size + DIRECT_IO_BLOCK, dtype=np.uint8)
    shift = (-raw.ctypes.data) % DIRECT_IO_BLOCK
    array = raw[shift: shift + slot_size]
    return Slot(array, array.ctypes.data)





def next_offset(cursor: int, alignment: int) -> int:
    """Where the next range starts. An alignment of 1 packs them one after another."""
    return cursor + -cursor % alignment


def advance(cursor: int, size: int, alignment: int) -> Tuple[int, int]:
    """Where this range starts, and where the cursor ends after it.

    A ZERO-SIZED RANGE TAKES NO PAD. It has no bytes to align, and a pad for it would spend slot
    room a real range could use. An empty tensor in a shard is a real case, and the C++ layer
    answers a zero-sized range like any other, so it still gets a destination."""
    if size == 0:
        return cursor, cursor
    at = next_offset(cursor, alignment)
    return at, at + size


class SlotMemory(NamedTuple):
    """What a ring's slots are made of, and what that implies.

    ONE OBJECT, for the reason Slot gives one level down: the facts are paired once here and cannot
    drift. A host allocator marked direct_io=False would quietly stop direct reads - destinations
    would simply stop being congruent - and a device allocator marked direct_io=True would reserve
    pad room nothing can ever use."""

    # Called with the slot size in bytes.
    alloc: Callable[[int], Slot]
    # Whether a direct read can land on these slots. Pads and congruent placement both exist for
    # that, so one fact drives both: device slots are filled by a copy out of host staging.
    direct_io: bool
    # What the ring's debug line calls this memory.
    label: str
    # Makes a fresh event, or None when this ring needs none. A host ring needs none: the copy out of
    # it finishes before tensor.to() returns. A device ring does - the clone out of it is only
    # ENQUEUED, and the next writer is the C++ layer's own stream, which torch orders against nothing -
    # so its release carries an event and the slot stays pending until that event clears.
    #
    # The FACTORY rather than a flag, so the two cannot disagree and no consumer has to name a vendor
    # to build one. It comes from DeviceSupport, which is the one table that knows per-vendor calls.
    new_event: Optional[Callable[[], Any]]

    # The stream current on THIS RING'S DEVICE when the submission retired, which is what its event
    # is recorded on. None when the ring needs no event.
    #
    # Carried BECAUSE AN EVENT DEFAULTS TO THE CURRENT DEVICE. A clone runs on the device of the
    # tensor it copies, while an event given no stream records on whichever device is current - and
    # a device named "cuda" with no ordinal is resolved afresh each time it is asked. Binding the
    # device here settles it once, so the slots, the stream and the index the library is told cannot
    # name different devices.
    #
    # NO DEFAULT, paired with new_event: a ring that needs an event and has no stream would raise
    # mid-generator, after its I/O is already in flight, rather than where it was built.
    current_stream: Optional[Callable[[], Any]]

    @property
    def reuse_needs_event(self) -> bool:
        return self.new_event is not None


HOST_SLOTS = SlotMemory(_alloc_slot, direct_io=True, label="CPU", new_event=None, current_stream=None)


class FilesRequestsIteratorWithBuffer:
    def __init__(self, buffer_size: int, num_buffers: int, files_chunks: List[FileChunks],
                 direct_block: int = DIRECT_IO_BLOCK, owned: bool = True,
                 slots: SlotMemory = HOST_SLOTS, range_alignment: int = 1,
                 sent_from: bool = False,
                 max_ranges_per_slot: Optional[int] = None) -> None:
        # This request's block, measured by the library from the mounts these paths live on. Held per
        # instance, not per module: two requests can touch different mounts, and a value fixed at
        # import could only ever be a guess about the first one.
        self.direct_block = direct_block

        # 0 divides by zero inside the rule, and a negative one moves the cursor BACKWARDS - Python's
        # % follows the sign of the divisor - which overlaps two ranges in one slot. Both would show
        # up far from here, as wrong bytes rather than as a bad argument.
        if range_alignment < 1:
            raise ValueError(f"range_alignment must be at least 1, got {range_alignment}")

        # A ring that is SENT FROM lays its ranges out by a rule, so a peer can work out where each
        # one is without being told. A ring that is READ INTO directly places each range congruent
        # with its file offset instead. The two cannot both hold, and silently preferring one would
        # give a peer the wrong offsets.
        if range_alignment > 1 and slots.direct_io:
            raise ValueError(
                f"a {slots.label} ring is read into directly, so its ranges are placed congruent "
                f"with their file offsets and cannot also be aligned to {range_alignment}"
            )
        self._range_alignment = range_alignment

        # A RING WHOSE SLOTS GO ON THE WIRE. Its ranges are packed one after another, so a peer
        # works out where each one is from the sizes alone. Both of these would move a range
        # somewhere that peer will not look, and neither shows up as anything but wrong weights.
        if sent_from:
            if slots.direct_io:
                raise ValueError(
                    f"a {slots.label} ring is read into directly, so its ranges sit congruent with "
                    f"their file offsets and cannot be sent from"
                )
            if range_alignment != 1:
                raise ValueError(
                    f"a ring that is sent from packs its ranges one after another, not by "
                    f"{range_alignment}"
                )
        self._sent_from = sent_from

        self.files_requests_iterator = FilesRequestsIterator(buffer_size, files_chunks,
                                                             range_alignment,
                                                             max_ranges_per_slot)
        self.max_ranges_per_slot = max_ranges_per_slot
        self.buffer_size = buffer_size
        self.num_buffers = num_buffers
        # DEBUG, not INFO: this class cannot know which rank it is on, and every rank builds its own
        # ring, so at INFO a distributed load emits one unattributable copy of this line per rank. It
        # also runs once per stream_files, and two of the three per model load describe the safetensors
        # metadata reads (`1 x 8 Bytes`). SafetensorsStreamer reports the ring at INFO instead - once per
        # load, with the rank - via DistributedStreamer.ring_info(). Keep this line: it is per file list,
        # so it is still the way to see an individual request's ring when debugging.
        logger.debug(
            f"[RunAI Streamer] {slots.label} ring: {num_buffers} x {humanize.naturalsize(buffer_size, binary=True)} "
            f"= {humanize.naturalsize(buffer_size * num_buffers, binary=True)} for files: "
            f"{[file_chunks.path for file_chunks in files_chunks]}"
        )
        self._slot_memory = slots
        # Pads make a destination congruent with its file offset so a direct read can land on it, so
        # only a ring that can be read into directly reserves room for them.
        self._slot_size = buffer_size + (self.direct_block * _max_pads_per_buffer() if slots.direct_io else 0)

        # One allocation per slot, so a slot that has been given away can die on its own. A view into
        # a shared pool would keep the whole pool alive while the caller held any one slot.
        #
        # What a slot is MADE OF belongs to the path using the ring - host memory here, device memory
        # when the caller streams straight to a GPU - while how many there are and where each range
        # lands belongs to this class either way.
        self._pool = SlotPool(num_buffers, partial(slots.alloc, self._slot_size), owned)

    def _place(self, request: FilesRequest, base: int, aligned: bool) -> Optional[List[int]]:
        """Addresses for this request's ranges, or None if an aligned layout does not fit.

        With aligned=True a range may be pushed forward a few bytes so that its address and its file
        offset leave the same remainder. With aligned=False the ranges follow range_alignment, which
        is 1 - one after another.
        """
        dsts = []
        cursor = base
        limit = base + self._slot_size

        for file_chunks in request.files:
            for offset, size, override in zip(file_chunks.offsets, file_chunks.sizes, file_chunks.dst_overrides):
                # [S3-GIANT-SPLIT] an overridden range already has its absolute destination;
                # it consumes no slot space and needs no alignment (object storage, not O_DIRECT).
                if override is not None:
                    dsts.append(override)
                    continue
                if aligned:
                    # 0 when they already line up, which is the usual case after the first range of a
                    # file.
                    cursor += (offset - cursor) % self.direct_block
                    if cursor + size > limit:
                        return None

                    dsts.append(cursor)
                    cursor += size
                    continue

                # FROM THE BASE, not the address: the rule reads sizes only, so two ranks whose
                # slots sit at different addresses still lay the same ranges out the same way.
                at, after = advance(cursor - base, size, self._range_alignment)

                # The packer walks the same way against the same limit, so this cannot trip while
                # the two agree. It is the net if they ever stop agreeing.
                if base + at + size > limit:
                    return None

                dsts.append(base + at)
                cursor = base + after

        return dsts

    @property
    def range_alignment(self) -> int:
        """The rule this ring's ranges are placed by. 1 means one after another.

        A sender reads `sent_from` rather than this: both rings pack one after another now, so the
        number no longer tells them apart. Kept because the placement still follows it."""
        return self._range_alignment

    @property
    def sent_from(self) -> bool:
        """Whether this ring was built for its slots to be broadcast.

        The mark a sender checks. The constructor refuses the layouts that would break it, so this
        is a true statement about the ranges and not only about what the caller asked for."""
        return self._sent_from

    def range_offsets_of(self, request: FilesRequest) -> List[int]:
        """Each range's offset INSIDE its slot.

        What a receiver can use: it reads its own copy at its own address, so only the offset inside
        the slot means the same thing on both sides.

        ASKED OF THE RING, not derived from range_dsts[0]. That is the layout's own first element,
        so a layout shifted down the slot would still read as starting at 0."""
        if request.buffer_index is None:
            raise RuntimeError("range_offsets_of on a request whose slot has already been released")

        base = self._pool.slot(request.buffer_index).address
        return [dst - base for dst in request.range_dsts]

    def slot_memory_of(self, request: FilesRequest):
        """The USED prefix of this request's slot, as the slot is made of.

        What a caller broadcasts or copies out. The whole slot would also be correct and is simpler,
        but it sends the unused tail - and the last slot of a stream is usually part full, so that
        tail is most of it.

        MEASURED FROM THE PLACEMENT, not summed from the sizes. An aligned layout pushes ranges
        forward to stay congruent with their file offsets, so it leaves gaps: the sum of the sizes
        is then SHORTER than the extent, and a caller sending that many bytes would truncate the
        last range. Reading the end of the furthest range cannot make that mistake, and is right for
        a tight layout too.

        AGREEING A SLOT SIZE IS NOT ENOUGH to make this the same on two ranks. On a host ring the
        extent also depends on RUNAI_STREAMER_MAX_PADS_PER_BUFFER, which distributed streaming
        assumes is equal across ranks, and on the probed direct_block, which is NOT an assumption -
        it is measured per mount, so ranks reading different mounts can differ. Either one changes
        the pad width, which can make _place(aligned=True) refuse on one rank and fall back to tight
        packing while its peers stay aligned: same ranges, same dictated shape, different layout and
        a different length here.

        A DEVICE ring is immune - direct_io=False, so there are no pads and the extent is just the
        data."""
        if request.buffer_index is None:
            raise RuntimeError("slot_memory_of on a request whose slot has already been released")

        slot = self._pool.slot(request.buffer_index)

        # THE LAST RANGE ENDS FURTHEST, so this is O(1) rather than a walk over every range - which
        # matters, because a model brings a few hundred thousand of them. _place only ever ADVANCES
        # its cursor, aligned or not, so range_dsts is non-decreasing and nothing placed earlier can
        # reach past the last one. A placement that reordered ranges would break this, and would
        # break the file-order yield as well.
        used = request.range_dsts[-1] + request.files[-1].sizes[-1] - slot.address
        return slot.memory[:used]

    def has_free_buffer(self) -> bool:
        return self._pool.has_free()

    def release(self, request: FilesRequest, ready_event=None) -> None:
        """Hand a drained request's slot back to the pool, which decides whether it survives.

        ready_event, when given, marks the last reader of that slot: the pool keeps the slot pending
        until it completes. Required for a ring whose slots.reuse_needs_event is set."""
        if request.buffer_index is None:
            raise ValueError("request has no buffer to release (released twice?)")

        if ready_event is None and self._slot_memory.reuse_needs_event:
            raise ValueError(
                f"a {self._slot_memory.label} ring slot needs an event to be released: the copy out "
                f"of it is still running, and nothing orders the next write against it"
            )

        self._pool.release(request.buffer_index, ready_event)
        request.buffer_index = None

    def wait_for_free_buffer(self) -> None:
        """Block until a slot is free. For the caller that has nothing left to submit and nothing in
        flight - returning instead would leave it waiting for a response that can never arrive."""
        self._pool.wait_for_free()

    @property
    def slots(self) -> SlotMemory:
        """What this ring's slots are made of, for a caller that must handle them accordingly."""
        return self._slot_memory

    def get_global_file_and_range(
        self, request: FilesRequest, local_file_index: int, local_range_index: int
    ) -> Tuple[int, int, Any]:
        """(file id, range index, a view of that range inside its slot).

        The view's type is whatever the slot is MADE of - a numpy array for a host ring, a torch
        tensor for a device one - so it is only ever handed back, never assumed. The caller turns it
        into a tensor knowing which it has."""
        file_id, global_range_index = self.files_requests_iterator.get_global_file_and_range(
            request, local_file_index, local_range_index
        )
        size = request.files[local_file_index].sizes[local_range_index]
        # [S3-GIANT-SPLIT] overridden ranges are served from their external buffer directly.
        override = request.files[local_file_index].dst_overrides[local_range_index]
        if override is not None:
            arr = (ctypes.c_uint8 * size).from_address(override)
            return file_id, global_range_index, np.ctypeslib.as_array(arr)
        slot = self._pool.slot(request.buffer_index)
        start = (request.range_dsts[request.flat_index(local_file_index, local_range_index)]
                 - slot.address)
        return file_id, global_range_index, slot.memory[start: start + size]

    def next_request(self) -> Optional[FilesRequest]:
        if not self._pool.has_free():
            raise RuntimeError("no free ring buffer - release a drained request before building another")

        request = self.files_requests_iterator.next_request()
        if request is None or len(request.files) == 0:
            return None

        # Take the buffer only once there is a request to put in it, so end of stream does not consume one.
        request.buffer_index = self._pool.take()

        # Place this request's ranges in its buffer, one absolute address per range. Each range carries
        # its own destination, so placement is free - it is just a running cursor.
        #
        # Where possible a range is placed so that its ADDRESS and its FILE OFFSET leave the same
        # remainder when divided by the block. That is what lets the reader use a direct read. Skipping
        # a few bytes is all it takes, and once the first range of a file lines up, the ranges after it
        # follow by themselves as long as they are laid out one after another in the file.
        base = self._pool.slot(request.buffer_index).address
        aligned = self._slot_memory.direct_io
        dsts = self._place(request, base, aligned=aligned)

        if dsts is None and aligned:
            # Too many pads for the room reserved. Pack tightly instead: correct, and read buffered.
            # This is better than making every buffer big enough for the worst case, which would only
            # ever be reached by a request whose ranges jump around inside the file.
            #
            # Guarded on `aligned`: a tight layout that did not fit cannot be retried into fitting,
            # and repeating the same call would hand the caller None instead of saying so.
            dsts = self._place(request, base, aligned=False)

        if dsts is None:
            # Back to the pool first: the ring would otherwise be one buffer poorer for good, and the
            # message below invites a retry.
            #
            # STRAIGHT TO THE POOL, not through release(): a ring whose slots.reuse_needs_event is set
            # refuses a release without one, and raising there would both lose the slot and replace
            # the message below with an event-ordering error. No event is owed anyway - nothing was
            # ever written into this slot, so there is no reader to order the next write against.
            self._pool.release(request.buffer_index)
            request.buffer_index = None
            raise RunaiStreamerMemoryLimitException(
                f"{request.num_ranges} ranges do not fit a {self._slot_size} byte slot. "
                f"next_request packs to the buffer size, so this means the ring was built from a "
                f"different size than the one being packed against."
            )

        request.range_dsts = dsts

        return request

    @staticmethod
    def with_memory_cap(
        memory_mode: MemoryCapMode,
        files_chunks: List[FileChunks],
        user_memory_limit: Optional[int] = None,
        direct_block: int = DIRECT_IO_BLOCK,
        owned: bool = True,
        ring_buffers: Optional[int] = None,
    ) -> FilesRequestsIteratorWithBuffer:
        """The HOST ring. A device ring is sized by device_ring_sizing(), which answers a different
        question - how much the device can spare, and whether it can spare enough at all - so it
        builds the iterator directly rather than borrowing this host-shaped limit."""
        buffer_size, num_buffers = _ring_sizing(memory_mode, files_chunks, user_memory_limit, ring_buffers)
        return FilesRequestsIteratorWithBuffer(
            buffer_size, num_buffers, files_chunks, direct_block, owned
        )

    @staticmethod
    def with_memory_mode(
        files_chunks: List[FileChunks],
        memory_limit: Optional[int] = None,
        direct_block: int = DIRECT_IO_BLOCK,
        owned: bool = True,
        ring_buffers: Optional[int] = None,
    ) -> FilesRequestsIteratorWithBuffer:
        """memory_limit, when given, overrides the environment.

        The distributed path derives a PER RANK limit from the node total, which cannot be passed via
        the environment without mutating process state that other ranks and later calls also read."""
        if memory_limit is None:
            configured = os.getenv(RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME)
            memory_limit = int(configured if configured is not None else DEFAULT_MEMORY_LIMIT_STRING)
        return FilesRequestsIteratorWithBuffer.with_memory_cap(
            _get_memory_mode(memory_limit), files_chunks, memory_limit, direct_block, owned,
            ring_buffers
        )

class FilesRequestsIterator:
    def __init__(self, memory_limit: int, files_chunks: List[FileChunks],
                 range_alignment: int = 1, max_ranges_per_request: Optional[int] = None) -> None:
        if max_ranges_per_request is not None and max_ranges_per_request < 1:
            raise ValueError(
                f"max_ranges_per_request must be at least 1, got {max_ranges_per_request}"
            )
        self.memory_limit = memory_limit
        self.range_alignment = range_alignment
        self.max_ranges_per_request = max_ranges_per_request
        self.q = deque(FileChunksIterator(file_chunks)
            for file_chunks in files_chunks)
        
        # Per file, how many of its ranges have already been assigned to some request. Updated as each
        # request is BUILT, so nothing reads it at response time - a request carries its own frozen
        # range_base instead. Counting here rather than retroactively on the following call is what lets
        # several requests be in flight: the map belongs to request construction, not to draining.
        self.file_to_assigned_ranges = {}
        for file_chunks in files_chunks:
            self.file_to_assigned_ranges[file_chunks.id] = 0

    def get_global_file_and_range(
        self, request: FilesRequest, local_file_index: int, local_range_index: int
    ) -> Tuple[int, int]:
        # Answered entirely from the request, so a response can be resolved against its own submission
        # however far the iterator has moved on since. The first element is the caller-assigned
        # FileChunks.id, not a path.
        return (
            request.files[local_file_index].id,
            request.global_range_index(local_file_index, local_range_index),
        )

    def next_request(self) -> Optional[FilesRequest]:
        if not self.q:
            return None

        files_request = FilesRequest()
        current_request_memory_size = 0
        while self.q:
            # Spent across the files of ONE request, not per file: the cap describes the request,
            # which is what a peer receives.
            remaining_ranges = (None if self.max_ranges_per_request is None
                                else self.max_ranges_per_request - files_request.num_ranges)
            if remaining_ranges is not None and remaining_ranges <= 0:
                break

            file_chunks_iterator = self.q[0]
            file_chunks = file_chunks_iterator.next_chunks(
                self.memory_limit - current_request_memory_size,
                current_request_memory_size,
                self.range_alignment,
                remaining_ranges,
            )
            finished = file_chunks_iterator.is_finished()
            if finished:
                self.q.popleft()
            
            if len(file_chunks.sizes) == 0:
                if finished:
                    # The file itself has no range to stream (e.g. an empty
                    # safetensors shard): skip it and keep packing from the
                    # next file. Terminating here would silently drop every
                    # remaining file in the queue.
                    continue
                # The next range does not fit into this request's remaining
                # buffer budget: close this request; the file stays queued
                # for the next request.
                break

            # Note the condition above is on the RANGE COUNT, not the byte total: a file that
            # contributed only zero-sized ranges is a real contribution. The C++ layer answers a
            # zero-sized range like any other, and the caller's tensor indexing counts on exactly
            # one response per range.
            files_request.append(file_chunks, self.file_to_assigned_ranges[file_chunks.id])
            self.file_to_assigned_ranges[file_chunks.id] += len(file_chunks.sizes)
            # WHAT THE PACKER ALREADY DECIDED, not a second walk of the same ranges. The two are
            # one layout, and recomputing it here made them two things that had to agree.
            # [S3-GIANT-SPLIT] budget only what lands in the ring.
            current_request_memory_size += file_chunks.ring_binary_size()

        if len(files_request.files) == 0:
            files_request = None
        return files_request

class FileChunksIterator:
    """Hands out prefixes of a file's ranges, each fitting a caller-supplied byte budget. Ranges carry
    their own offsets now, so this is a slice of both parallel lists - no running offset to track."""

    def __init__(
        self, file_chunks: FileChunks
    ) -> None:
        self.id = file_chunks.id
        self.path = file_chunks.path
        self.offsets = file_chunks.offsets
        self.sizes = file_chunks.sizes
        self.dst_overrides = file_chunks.dst_overrides
        self.next_index = 0
        # Nothing has been handed out yet, so no request has a cursor from this file.
        self.cursor_after = 0

    def is_finished(self) -> bool:
        return self.next_index >= len(self.sizes)

    def next_chunks(self, size: int, cursor: int = 0, alignment: int = 1,
                    max_ranges: Optional[int] = None) -> FileChunks:
        """The next ranges that fit in `size` bytes, laid out from `cursor` by `alignment`.

        cursor is where this file's first range would land inside the request, which the rule needs:
        the pad before a range depends on where the ranges before it ended, including those from an
        earlier file in the same request.

        max_ranges stops the packing by COUNT as well as by bytes. A caller that describes a slot to
        someone else has a fixed number of rows to describe it in, and bytes alone do not bound the
        count: a range of any size takes one row, and small ranges pack by the thousand.

        Leaves `cursor_after` holding where the request's cursor ends. The caller used to walk these
        same ranges a second time to work that out, which made two computations of one layout that
        had to agree - and doubled the cost of every packing pass."""
        start = self.next_index
        end = start
        limit = cursor + size
        stop_at = len(self.sizes) if max_ranges is None else min(len(self.sizes), start + max_ranges)
        while end < stop_at:
            # [S3-GIANT-SPLIT] overridden ranges cost no ring budget: they do not land in a slot.
            if self.dst_overrides[end] is not None:
                end += 1
                continue
            at, after = advance(cursor, self.sizes[end], alignment)
            if at + self.sizes[end] > limit:
                break
            cursor = after
            end += 1
        self.next_index = end
        # VALID UNTIL THE NEXT CALL, like next_index: both describe the hand-out just made.
        self.cursor_after = cursor
        return FileChunks(self.id, self.path, self.offsets[start:end], self.sizes[start:end],
                          self.dst_overrides[start:end])

def _largest_range(files_chunks: List[FileChunks]) -> int:
    """The largest single range across all the files, or 0 when there is none.

    Both defaults are load bearing: a file may carry no ranges at all (an empty safetensors shard),
    and the file list itself may be empty (stream_files([])). This is the buffer's lower bound - a
    request must be able to hold at least one range, or next_request would return an empty request,
    which the caller reads as end of stream."""
    # [S3-GIANT-SPLIT] overridden ranges never occupy a ring buffer, so they cannot raise
    # the floor either: the ring only has to hold what actually lands in it.
    return max(
        (
            max((s for s, o in zip(fc.sizes, fc.dst_overrides) if o is None), default=0)
            for fc in files_chunks
        ),
        default=0,
    )


def _ring_sizing(
    memory_mode: MemoryCapMode,
    files_chunks: List[FileChunks],
    user_memory_limit: Optional[int],
    ring_buffers: Optional[int] = None,
) -> Tuple[int, int]:
    """(buffer_size, num_buffers) for the ring.

    The DEPTH is the configured quantity and the buffer size is derived - the reverse of what this used
    to do. Depth saturates: measured on a 207 GiB model over object storage at a fixed 10 GiB limit,
    going from 1 buffer to 2 was worth 6.2% and 2 to 4 a further 1.5%, with nothing beyond. A saturating
    quantity has a meaningful default; a good buffer size does not, since it depends on the model and the
    budget.

    The buffer size is made as large as the depth allows (budget // N), floored by the largest single
    range because a range carries one destination address and so cannot span two buffers. That floor is
    what caps the reachable depth at budget // largest_range.

    RAM: N x B never exceeds the limit, but it is NOT pinned to it, so depth is not a free choice. Under
    a binding limit N x B is the budget and depth really is pure shape. When the stream is SMALLER than
    the limit the span search below buys buffers slightly larger than budget // N, and the total then
    varies with the depth target: Llama-3-8B at a 40 GB limit (budget 14.958 GiB) allocates 14.958 GiB at
    depth 1, 15.06 at depth 4 and 15.66 at depth 8. Raising the depth on a small model costs real RAM."""
    largest = _largest_range(files_chunks)
    total = sum(file_chunks.total_size() for file_chunks in files_chunks)

    # Explicit minimal-memory mode: one buffer holding exactly one range. Deriving a ring here would
    # defeat the only reason to ask for this mode.
    if memory_mode == MemoryCapMode.largest_chunk:
        return largest, 1

    if memory_mode == MemoryCapMode.unlimited:
        budget = total
    else:
        if user_memory_limit is None:
            raise RunaiStreamerMemoryLimitException(
                f"MemoryCapMode is Limited, but no limit supplied"
            )
        if user_memory_limit < largest:
            raise RunaiStreamerMemoryLimitException(
                f"Memory limit supplied: {user_memory_limit} cannot be smaller than: {largest}"
            )
        budget = min(user_memory_limit, total)

    # The caller's depth when it gave one, else the configured default. A caller that knows its
    # stream cannot use depth asks for 1: the safetensors header sweep is 17 ranges of 8 bytes, and at
    # the default depth the span search below gives each range its own buffer, so reading 90 KB of
    # headers costs 34 round-trips through the C++ layer.
    target = ring_buffers if ring_buffers else _ring_buffers()

    # As large as the depth allows, floored by the largest range. Both terms are <= budget (the limit is
    # validated against largest above, and total >= largest always), so THIS buffer size can never take
    # the ring past the limit - which is why there is no longer a warning for that case. The span search
    # below can raise it, and is separately capped at limit // target for the same reason.
    buffer_size = max(largest, budget // target)

    # Nothing to read at all (no ranges, or only zero-sized ones): one empty buffer, as before.
    if buffer_size == 0:
        return 0, 1

    # A stream smaller than the limit is already meant to be spanned entirely by the ring - budget is
    # total in that case, so N x B is the whole model and no buffer is ever recycled. It misses, always:
    # B = total // target leaves not one byte for packing waste, and tensors are indivisible, so every
    # request stops short of B and a remainder request is arithmetic, not bad luck. Llama-3-8B at a 40 GB
    # limit packs into 4 x 3.660 GiB of a 3.739 GiB buffer and then needs a 5th request for the last
    # 336 MiB, which cannot start until the consumer frees one of the four.
    #
    # So spend the headroom the limit already granted on slightly larger buffers. On Llama-3-8B that is
    # 108 MiB more (15.06 GiB against a 37.25 GiB limit) to make the intent actually hold.
    #
    # Only when there IS headroom, which is also what keeps this off the path where it would cost most:
    # a 150k tensor model reaches here only if the limit exceeds its entire size. When the limit binds
    # (every distributed rank, and any model larger than the limit) recycling is the point and there is
    # nothing to spend.
    if memory_mode == MemoryCapMode.limited and total < user_memory_limit:
        spanned = _span_whole_stream(files_chunks, buffer_size, user_memory_limit // target, target)
        if spanned is not None:
            return spanned

    # The depth the budget can actually pay for, which drops below the target whenever the largest range
    # lifted the buffer size above budget // target. There is no separate "no more buffers than there
    # will be requests" term: budget <= total always (it is total, or min(limit, total)), so
    # budget // buffer_size is already <= the request count, and packing waste only pushes the real count
    # higher. The single-request stream falls out of the same fact - total <= B implies budget <= B
    # implies one buffer - which is what the two safetensors metadata reads are on every model load.
    #
    # Note N x B is an ALLOCATION, not a bytes-in-flight figure. On THIS path - a binding limit, so the
    # ring recycles - requests pack to roughly 80% of a buffer because tensors are indivisible, making a
    # 40 GB limit about 32 GB of read-ahead. (The span path above is different: sizing the buffer to fit
    # the stream also happens to pack it well, measured at 97-99% on Llama-3-8B.) That gap is the cost of
    # fixed-size buffers and is not recoverable by changing N: N is already the maximum over every legal
    # buffer size, since min(target, budget // B) is non-increasing in B and B is either the smallest
    # legal size (largest) or large enough that budget // B >= target.
    num_buffers = min(target, budget // buffer_size)

    return buffer_size, num_buffers


def _packing_prefix(files_chunks: List[FileChunks]) -> List[int]:
    """Running byte totals over every range of every file, in the order requests are packed.

    One flat sequence is faithful to FilesRequestsIterator: it takes files off a FIFO queue and carries
    a request across a file boundary, so file boundaries never force a new request."""
    prefix = [0]
    running = 0
    for file_chunks in files_chunks:
        for size in file_chunks.sizes:
            running += size
            prefix.append(running)
    return prefix


def _requests_needed(prefix: List[int], buffer_size: int, cap: int) -> Optional[int]:
    """How many requests greedy packing needs for the whole stream, or None if it needs more than cap.

    Binary searching the prefix sums for each request's extent makes this O(cap x log R) rather than
    O(R): deciding the shape of a 4 buffer ring must not cost a walk over 150k tensors. Bailing out at
    cap is the other half of that - an unpackable buffer size is rejected after cap + 1 probes."""
    index = 0
    requests = 0
    last = len(prefix) - 1
    while index < last:
        # the furthest range whose end still fits in one buffer starting at this range
        nxt = bisect.bisect_right(prefix, prefix[index] + buffer_size) - 1
        if nxt <= index:
            return None    # a single range exceeds the buffer; unreachable while buffer_size >= largest
        index = nxt
        requests += 1
        if requests > cap:
            return None
    return requests


def _span_whole_stream(
    files_chunks: List[FileChunks],
    buffer_size: int,
    max_buffer_size: int,
    target: int,
) -> Optional[Tuple[int, int]]:
    """Smallest buffer in [buffer_size, max_buffer_size] that packs the whole stream into at most
    `target` requests, with the request count it achieves - or None when even the largest cannot.

    The count is returned rather than assuming `target`, so a stream that fits in fewer requests gets
    fewer buffers: a single request stream still gets exactly one buffer, not four empty ones.

    Binary search is valid because request count is non-increasing in buffer size - a bigger buffer
    takes a prefix at least as long at every step - so "fits in target requests" is monotone."""
    if max_buffer_size < buffer_size:
        return None

    prefix = _packing_prefix(files_chunks)
    if _requests_needed(prefix, max_buffer_size, target) is None:
        return None    # the limit does not stretch far enough; recycle as usual

    low, high = buffer_size, max_buffer_size
    while low < high:
        middle = (low + high) // 2
        if _requests_needed(prefix, middle, target) is None:
            low = middle + 1
        else:
            high = middle

    return low, _requests_needed(prefix, low, target)


def _max_pads_per_buffer() -> int:
    """How many pads one ring slot reserves room for.

    A pad is spent each time the write cursor and the file offset fall out of step, because a direct
    read needs them to leave the same remainder when divided by the block. That happens at every file
    boundary in a request, and also at any gap inside a file whose ranges are not laid out back to
    back. Ranges that do follow one another cost nothing: the cursor and the offset advance by the
    same amount and stay in step.

    So the number to beat is the number of offset jumps in one request, which is driven by how many
    files fit in one slot. 1024 pads reserve 4 MB per slot - nothing next to a multi-GB ring.

    A request that needs more pads than this simply packs tightly and reads buffered. That is correct,
    just not direct, so getting this number wrong is slow rather than broken.
    """
    # clamped at 0: no pads means tight packing, which is the pre-direct-io behaviour and always valid
    return max(0, int(os.getenv(RUNAI_STREAMER_MAX_PADS_PER_BUFFER_ENV_VAR_NAME, DEFAULT_MAX_PADS_PER_BUFFER)))


def _ring_buffers_setting() -> Optional[int]:
    """The depth somebody asked for, or None when nothing did.

    Told apart from the default because the two are not the same instruction: the default is a
    starting point a search may move away from, while a number somebody set is the answer."""
    value = os.getenv(RUNAI_STREAMER_RING_BUFFERS_ENV_VAR_NAME)
    if value is None:
        return None
    # clamped at 1 so a hostile 0 cannot produce a ring with no buffers
    return max(1, int(value))


def _ring_buffers() -> int:
    setting = _ring_buffers_setting()
    return setting if setting is not None else DEFAULT_RING_BUFFERS


def _numeric_env(name: str, default, parse):
    """Parse an environment variable, naming it when it does not parse.

    The bare int()/float() error says only what it could not read, not which setting carried it."""
    raw = os.getenv(name, default)
    try:
        return parse(raw)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a number, got {raw!r}") from None


def _device_memory_limit() -> Optional[int]:
    """The hard cap, or None when nobody set one.

    None rather than a default: a number nobody chose cannot be a cap. The ring takes what the data
    needs, and this only ever lowers it."""
    raw = os.getenv(RUNAI_STREAMER_DEVICE_MEMORY_LIMIT_ENV_VAR_NAME)
    if raw is None:
        return None
    value = _numeric_env(RUNAI_STREAMER_DEVICE_MEMORY_LIMIT_ENV_VAR_NAME, None, int)
    if value <= 0:
        raise ValueError(
            f"{RUNAI_STREAMER_DEVICE_MEMORY_LIMIT_ENV_VAR_NAME} must be a positive number of bytes, "
            f"got {value}. The host limit's -1 and 0 modes have no device meaning."
        )
    return value


def _device_ring_min_total() -> int:
    """The least a device ring may hold, in bytes.

    The backstops still apply afterwards: a ring is never larger than the fraction of free memory
    allows, so asking for more than the device can give is shrunk rather than refused."""
    value = _numeric_env(RUNAI_STREAMER_DEVICE_RING_MIN_TOTAL_GIB_ENV_VAR_NAME,
                         DEFAULT_DEVICE_RING_MIN_TOTAL_GIB, int)
    if value <= 0:
        raise ValueError(
            f"{RUNAI_STREAMER_DEVICE_RING_MIN_TOTAL_GIB_ENV_VAR_NAME} must be a positive number of "
            f"gibibytes, got {value}"
        )
    return value * (1 << 30)


def _device_ring_slots() -> int:
    """How many slots a device ring is built from.

    The sizing may still lower it where the allowance cannot pay for that many."""
    value = _numeric_env(RUNAI_STREAMER_DEVICE_RING_SLOTS_ENV_VAR_NAME, DEFAULT_DEVICE_RING_SLOTS, int)
    if value < 1:
        raise ValueError(
            f"{RUNAI_STREAMER_DEVICE_RING_SLOTS_ENV_VAR_NAME} must be at least 1, got {value}"
        )
    if value > MAX_DEVICE_RING_SLOTS:
        logger.warning(
            f"[RunAI Streamer] {RUNAI_STREAMER_DEVICE_RING_SLOTS_ENV_VAR_NAME}={value} is above the "
            f"limit of {MAX_DEVICE_RING_SLOTS} and is capped to it. Each one is a device buffer, "
            f"allocated before the first read"
        )
        return MAX_DEVICE_RING_SLOTS
    return value


def _device_memory_fraction() -> float:
    value = _numeric_env(RUNAI_STREAMER_DEVICE_MEMORY_FRACTION_ENV_VAR_NAME, DEFAULT_DEVICE_MEMORY_FRACTION, float)
    if not 0 < value <= 1:
        raise ValueError(
            f"{RUNAI_STREAMER_DEVICE_MEMORY_FRACTION_ENV_VAR_NAME} must be greater than 0 and at most 1, "
            f"got {value}"
        )
    return value


class SlotBounds(NamedTuple):
    """Every rule that can end a slot early, in one value.

    These were separate parameters once, and the sizing read only the byte budget. It scored a
    packing the caller's range cap forbade and chose a slot the ring could never fill. One value
    passed to the packer and to the sizing cannot be honoured by one and forgotten by the other."""

    # The most ranges one slot may hold, or None for as many as its bytes allow.
    max_ranges: Optional[int] = None

    # What each range's start is rounded up to. 1 packs them one after another.
    range_alignment: int = 1


class Packing(NamedTuple):
    """What a slot size really achieves on a file list."""

    buffer_size: int
    slots: int
    # Bytes the ranges occupy, pads excluded.
    used: int
    # The most ranges that landed in any one slot.
    widest: int

    @property
    def fill(self) -> float:
        if not self.slots:
            return 0.0
        return self.used / (self.slots * self.buffer_size)



def pack(files_chunks: List[FileChunks], buffer_size: int, bounds: SlotBounds) -> Packing:
    """Run THE RING'S OWN PACKER over these files and report what it did.

    Not a model of the packing rule - the rule itself, the same object a ring and a prediction
    build. A hand-written copy here read only the byte budget, so it ignored both the range cap the
    caller was passing and the alignment, and scored slots the ring could not produce.

    A range carries ONE destination address, so it cannot span two slots: a slot takes consecutive
    ranges until the next does not fit, and the rest is read-ahead nobody uses."""
    if buffer_size <= 0:
        return Packing(buffer_size, 0, 0, 0)

    packer = FilesRequestsIterator(buffer_size, files_chunks, bounds.range_alignment,
                                   bounds.max_ranges)
    slots = used = widest = 0
    while True:
        request = packer.next_request()
        if request is None:
            break
        slots += 1
        widest = max(widest, request.num_ranges)
        used += sum(size for file_chunks in request.files for size in file_chunks.sizes)
    return Packing(buffer_size, slots, used, widest)


def rows_ended_a_slot(files_chunks: List[FileChunks], buffer_size: int,
                      bounds: SlotBounds) -> bool:
    """Whether the range cap, rather than the bytes, is what ends a slot at this size.

    Packed twice and compared, because holding exactly max_ranges proves nothing on its own - the
    bytes may have run out at the same range. A cap that bites always splits a slot, so it always
    costs a slot. Run once, for the size already chosen."""
    if bounds.max_ranges is None:
        return False
    return (pack(files_chunks, buffer_size, bounds).slots
            > pack(files_chunks, buffer_size, bounds._replace(max_ranges=None)).slots)


def device_ring_sizing(free_bytes: Optional[int],
                       files_chunks: List[FileChunks],
                       bounds: SlotBounds = SlotBounds(),
                       extra_slots: int = 0,
                       readers: int = 1) -> Optional[Tuple[int, int]]:
    """(buffer_size, num_buffers) for a ring in DEVICE memory, or None to use the host ring instead.

    readers defaults to one, which is one reader's worth of ring. The distributed path leaves it
    there on purpose: a shape agreed between peers is not ours to grow.

    THE DATA DECIDES THE SIZE AND THE MEMORY FOLLOWS. device_slot_size answers from the ranges, the
    depth is the two slots that let reading and sending overlap, and the two together are what the
    ring asks for. The fraction of free memory and the limit only ever LOWER that. It used to run
    the other way - a configured 8 GiB became a budget, and the slot size was budget // depth - so
    a number nobody chose for this model decided the layout.

    NO CALLER-NAMED DEPTH. The host ring takes one, because a caller there may know something the
    setting cannot - the header sweeps ask for 1, since each is one small range per file. A DEVICE
    ring has no such case: its depth is the two slots that overlap, and a depth from outside could
    only ask for memory the data does not need. Asking for 100 once claimed 50 GiB.

    extra_slots is what the CALLER will allocate beside the ring, in buffers of the same size: the
    distributed path receives its peers' slots into one or two of them. Counted here rather than
    reserved afterwards, because a reservation that shrinks a shape this function already chose is
    a second solver, and the two disagree - asking for B x 2 plus 2 would land on 1.33B x 2 plus 1.

    None rather than an exception: a device with no room is not an error, it is the host path. The
    least that can work is one slot holding the largest range, since a range carries one destination
    address and cannot span two slots.

    bounds are the rules the RING will be built with. The size no longer comes from a packing
    search, so a cap can no longer silently steer it; what a cap still does is end a slot before its
    bytes run out, which is reported rather than solved around.

    free_bytes is a parameter rather than a query, so the arithmetic is testable without a device.
    None is what device_free_memory() reports for a device torch cannot measure, and answers the
    same way as too little room: no device ring."""
    if free_bytes is None:
        return None

    slots = _device_ring_slots()
    size = device_slot_size(files_chunks, readers, slots)
    if size <= 0:
        # Nothing to read. One empty buffer, as the host ring answers for the same case.
        return 0, 1

    largest = _largest_range(files_chunks)
    allowance = device_ring_budget(free_bytes, files_chunks)

    # KEPT FROM THE OLD RULE. Below two of the largest range nothing can overlap, and the host path
    # - which copies every range - is the better answer. The gate is on what is ALLOWED, so a
    # device that is simply too full falls back rather than building a ring that cannot work.
    if allowance < device_ring_floor(files_chunks):
        return None

    # THE SLOT GIVES WAY BEFORE THE DEPTH DOES, down to the largest range. Dropping to one slot
    # loses the overlap entirely, which is the one cliff both models measure; a slot somewhat
    # smaller than the data asked for is flat over a wide range.
    if (slots + extra_slots) * size > allowance:
        size = max(largest, allowance // (slots + extra_slots))

    # Still short at the floor, so the depth has to give after all.
    while (slots + extra_slots) * size > allowance and slots > 1:
        slots -= 1
        size = max(largest, min(size, allowance // (slots + extra_slots)))

    if (slots + extra_slots) * size > allowance:
        return None

    # NEVER MORE SLOTS THAN THE STREAM FILLS. A slot the data cannot reach is device memory taken
    # and never written, and the pool allocates every slot up front. The largest range outranks the
    # share a slot is sized from, so a slot can be larger than the stream divided by the depth, and
    # then the last slots have nothing to hold.
    #
    # The PACKER answers it, not the byte count: a range carries one destination and cannot span two
    # slots, so uneven ranges fill more slots than their bytes alone would need.
    #
    # It walks every range, where the sum only adds them. The byte test in front of it is what keeps
    # that affordable: a ring smaller than its stream can always fill every slot, so a model large
    # enough for the walk to matter never reaches it. What does reach it is a stream dominated by one
    # range, where the slot is the largest range rather than the share and the last slots have
    # nothing to hold.
    #
    # AFTER THE SHRINK, NEVER BEFORE IT. Asking first uses a size the allowance may not pay for.
    streamed = sum(size_ for file_chunks in files_chunks for size_ in file_chunks.sizes)
    if slots > 1 and slots * size > streamed:
        slots = max(1, min(slots, pack(files_chunks, size, bounds).slots))

    if bounds.max_ranges is not None and rows_ended_a_slot(files_chunks, size, bounds):
        # NOT corrected here: the cap is the caller's. Said out loud because this is the pairing
        # that once disagreed in silence, with the sizing optimising for a packing the cap forbade.
        logger.debug(
            f"[RunAI Streamer] ring slots end on their range cap of {bounds.max_ranges} rather "
            f"than on their {humanize.naturalsize(size, binary=True)} of room"
        )
    return size, slots


def host_ring_sizing(files_chunks: List[FileChunks],
                     memory_limit: int,
                     ring_buffers: Optional[int] = None) -> Tuple[int, int]:
    """(buffer_size, num_buffers) the HOST ring would choose for this list, WITHOUT building it.

    The host-shaped sibling of device_ring_sizing. Peers that must agree a ring shape have to know
    it before any of them allocates, which means asking the question without the answer being a
    ring.

    DELEGATES to _ring_sizing rather than repeating its arithmetic. with_memory_mode() reaches the
    same numbers on its way to building an iterator; this is that arithmetic alone. Reimplementing
    it would let the agreed shape and the built ring drift apart, which is the one thing a caller
    using this cannot survive.

    memory_limit is REQUIRED, and deliberately not defaulted to the environment. The variable is a
    NODE total; a caller agreeing a shape across ranks has to divide it by the ranks sharing the
    host first. Reading it here would hand every rank the whole node's limit, and the group would
    agree a shape it discovers it cannot afford only at allocation time.

    The extent a slot ends up holding also depends on the probed direct_block, which this does not
    answer and which no environment can make equal - see slot_memory_of."""
    return _ring_sizing(_get_memory_mode(memory_limit), files_chunks, memory_limit, ring_buffers)


def device_ring_budget(free_bytes: int, files_chunks: List[FileChunks]) -> int:
    """The MOST a device ring may take. Not what it will take - that comes from the data.

    A fraction of what the device has free, lowered further by the limit where one is set. Both are
    backstops: the fraction keeps the ring out of memory the caller needs for the model it is
    loading, and the limit is there for an operator who wants a ceiling of their own.

    files_chunks is unused and kept so the two backstops have one public entry point; the figure no
    longer depends on the data, which is the whole point of the change.

    Public so a caller that falls back can report the number that bound it. Free memory alone does
    not: printing it against what was needed reads as nonsense, gigabytes being 'not enough' for
    kilobytes."""
    allowance = int(free_bytes * _device_memory_fraction())
    limit = _device_memory_limit()
    return allowance if limit is None else min(allowance, limit)


def device_ring_target(readers: int = 1) -> int:
    """The bytes a device ring wants to hold, before the data or the device have a say.

    readers is what THIS PROCESS gives one mount, which the library reports: the setting is node
    wide and divided, so it cannot be read from the environment without repeating that rule."""
    return max(_device_ring_min_total(), max(1, readers) * DEVICE_RING_PER_READER)


def device_slot_size(files_chunks: List[FileChunks], readers: int = 1,
                     slots: Optional[int] = None) -> int:
    """How big one slot wants to be, from the DATA and the readers that fill it.

    A range carries one destination address and cannot span two slots, so the largest range is a
    hard floor. The target total, divided by the depth, is the soft one - it is what a model of
    small ranges gets instead of a slot of kilobytes.

    Never more than the stream's SHARE OF THE DEPTH: a ring cannot read ahead past the end, and a
    slot that holds the whole stream collapses the ring to one slot, which overlaps nothing. The
    largest range still outranks that, and a stream with one range in it has nothing to overlap
    anyway.

    0 where there is nothing to read, which is not an error - an empty shard is a real case."""
    largest = _largest_range(files_chunks)
    if largest <= 0:
        return 0
    streamed = sum(size for file_chunks in files_chunks for size in file_chunks.sizes)
    # Taken from the caller where there is one: reading it again would report a capped count twice
    # for one sizing.
    slots = _device_ring_slots() if slots is None else slots
    share = device_ring_target(readers) // slots
    return min(max(largest, share), max(largest, streamed // slots))


def device_ring_floor(files_chunks: List[FileChunks]) -> int:
    """The smallest budget a device ring can work with: two of the largest range.

    Two because that is where overlap becomes possible at all - one buffer is refilled only once it
    has been handed over, so reading and consuming never run together. Not a tuning choice: a deeper
    floor would refuse the device ring for more models, and depth saturates early (see _ring_sizing).

    Public so the caller that falls back can say what was missing, read from here rather than
    restated - a message that drifts from the rule reports a limit nothing enforces."""
    return 2 * _largest_range(files_chunks)


def _get_memory_mode(memory_limit: int) -> MemoryCapMode:
    # An int rather than the raw string, because an explicitly supplied limit never was one - and it
    # makes " -1" or "-01" behave like -1, which the string comparison rejected.
    if memory_limit == -1:
        return MemoryCapMode.unlimited
    elif memory_limit == 0:
        return MemoryCapMode.largest_chunk
    else:
        return MemoryCapMode.limited
