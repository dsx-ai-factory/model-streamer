# SPDX-FileCopyrightText: Copyright (c) 2024-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for [S3-GIANT-SPLIT] dst_overrides: per-range absolute destinations.

A range whose FileChunks carries an integer dst_override lands at that exact
host address instead of a ring slot. Four places must agree that such a range
is not the ring's problem:

  1. FileChunks.ring_binary_size()        - it costs no ring budget.
  2. FileChunksIterator.next_chunks()     - it costs no packing budget.
  3. FilesRequestsIteratorWithBuffer._place()        - it consumes no slot space.
  4. _largest_range()                     - it cannot raise the ring's floor.

and the served view must come from the override address itself.
"""

import unittest

import numpy as np

from runai_model_streamer.file_streamer.requests_iterator import (
    FileChunks,
    FileChunksIterator,
    FilesRequestsIterator,
    FilesRequestsIteratorWithBuffer,
    MemoryCapMode,
    _largest_range,
)


class TestRingBinarySize(unittest.TestCase):
    """Exemption 1: overridden ranges cost no ring budget."""

    def test_all_overridden_costs_nothing(self):
        chunks = FileChunks(0, "a.txt", [0, 10], [4, 4], dst_overrides=[0x1000, 0x2000])
        self.assertEqual(chunks.ring_binary_size(), 0)

    def test_mixed_costs_only_unoverridden(self):
        chunks = FileChunks(0, "a.txt", [0, 10, 20], [4, 5, 6], dst_overrides=[None, 0x1000, None])
        self.assertEqual(chunks.ring_binary_size(), 10)

    def test_default_none_is_full_cost(self):
        chunks = FileChunks(0, "a.txt", [0, 10], [4, 5])
        self.assertEqual(chunks.ring_binary_size(), 9)
        self.assertEqual(chunks.dst_overrides, [None, None])

    def test_zero_sized_ranges_are_free(self):
        chunks = FileChunks(0, "a.txt", [0, 0], [0, 0])
        self.assertEqual(chunks.ring_binary_size(), 0)


class TestLargestRangeIgnoresOverrides(unittest.TestCase):
    """Exemption 4: overridden ranges cannot raise the ring's floor."""

    def test_giant_override_does_not_raise_the_floor(self):
        giant = FileChunks(0, "a.txt", [0], [100 << 30], dst_overrides=[0x1000])
        self.assertEqual(_largest_range([giant]), 0)

    def test_floor_comes_from_largest_unoverridden(self):
        mixed = FileChunks(
            0, "a.txt", [0, 100, 200], [4, 100 << 30, 8], dst_overrides=[None, 0x1000, None]
        )
        self.assertEqual(_largest_range([mixed]), 8)

    def test_no_overrides_unchanged(self):
        chunks = FileChunks.contiguous(0, "a.txt", 0, [10, 20, 30])
        self.assertEqual(_largest_range([chunks]), 30)


class TestPackerIgnoresOverrides(unittest.TestCase):
    """Exemption 2: next_chunks hands out overridden ranges without a budget."""

    def test_override_passes_through_any_budget(self):
        chunks = FileChunks(
            0, "a.txt", [0, 10, 20], [4, 1 << 30, 6], dst_overrides=[None, 0x1000, None]
        )
        it = FileChunksIterator(chunks)

        # The 1 GiB overridden range in the middle costs nothing: a 10-byte
        # budget still hands out all three ranges.
        handed = it.next_chunks(size=10)
        self.assertEqual(handed.sizes, [4, 1 << 30, 6])
        self.assertEqual(handed.dst_overrides, [None, 0x1000, None])
        self.assertTrue(it.is_finished())

    def test_override_does_not_consume_the_budget(self):
        chunks = FileChunks(
            0, "a.txt", [0, 10, 20], [4, 1 << 30, 6], dst_overrides=[None, 0x1000, None]
        )
        it = FileChunksIterator(chunks)
        # A 4-byte budget covers the two small ranges (4 + 6) ONLY because the
        # override between them consumed none of it.
        self.assertEqual(it.cursor_after, 0)
        it.next_chunks(size=4)
        self.assertEqual(it.cursor_after, 4)

    def test_overridden_only_file_fits_any_budget(self):
        chunks = FileChunks(0, "a.txt", [0], [1 << 30], dst_overrides=[0x1000])
        it = FileChunksIterator(chunks)
        handed = it.next_chunks(size=1)
        self.assertEqual(handed.sizes, [1 << 30])
        self.assertEqual(handed.dst_overrides, [0x1000])
        self.assertTrue(it.is_finished())


class TestPlacementIgnoresOverrides(unittest.TestCase):
    """Exemption 3: _place() routes overrides to their address, consuming no slot."""

    def _iterator(self, files_chunks, buffer_size):
        return FilesRequestsIteratorWithBuffer.with_memory_cap(
            MemoryCapMode.limited, files_chunks, buffer_size
        )

    def test_override_uses_its_own_address(self):
        giant = FileChunks(0, "a.txt", [0, 100], [16, 1 << 30], dst_overrides=[None, 0x2000])
        iterator = self._iterator([giant, ], 64)

        request = iterator.next_request()
        dsts = iterator._place(request, base=0x10000, aligned=True)
        self.assertEqual(dsts[0], 0x10000)
        self.assertEqual(dsts[1], 0x2000)

    def test_override_does_not_consume_slot_space(self):
        # Two small ranges around a giant override. _place() must lay the
        # small ranges out around the override instead of failing on it.
        giant = FileChunks(
            0, "a.txt", [0, 2, 1000000], [2, 1 << 30, 2], dst_overrides=[None, 0x2000, None]
        )
        iterator = self._iterator([giant], 64)
        # buffer_size = max(2, 64 // 18) = 3: one request holds the first
        # small range plus the free override; the second small range follows.
        request = iterator.next_request()
        self.assertEqual(request.files[0].sizes, [2, 1 << 30])
        dsts = iterator._place(request, base=0x10000, aligned=False)
        self.assertEqual(dsts, [0x10000, 0x2000])

    def test_giant_override_keeps_ring_at_configured_size(self):
        # The ring must stay sized to the small ranges, not the giant one:
        # buffer_size = max(largest_unoverridden, budget // target). Without
        # the override the same setup raises RunaiStreamerMemoryLimitException
        # (budget < largest); with it, the ring sizes normally.
        giant = FileChunks(0, "a.txt", [0, 10], [8, 1 << 30], dst_overrides=[None, 0x2000])
        iterator = self._iterator([giant], 64)
        self.assertEqual(iterator.buffer_size, 8)
        self.assertEqual(iterator.num_buffers, 8)


class TestServingFromOverride(unittest.TestCase):
    """A response for an overridden range is served from the override address."""

    def test_served_view_reads_override_memory(self):
        buffer = np.full(64, 0xAB, dtype=np.uint8)
        address = buffer.ctypes.data

        chunks = FileChunks(0, "a.txt", [0, 64], [64, 64], dst_overrides=[None, address])
        iterator = FilesRequestsIteratorWithBuffer.with_memory_cap(
            MemoryCapMode.limited, [chunks], 128
        )
        request = iterator.next_request()
        file_id, range_index, view = iterator.get_global_file_and_range(request, 0, 1)
        self.assertEqual(file_id, 0)
        self.assertEqual(range_index, 1)
        # The view aliases the override buffer, so its contents are visible.
        self.assertEqual(view.tobytes(), buffer.tobytes())


class TestRequestBudgetIgnoresOverrides(unittest.TestCase):
    """FilesRequestsIterator packs overridden ranges without a budget."""

    def test_all_overridden_packs_into_one_request(self):
        chunks = FileChunks(
            0,
            "a.txt",
            [0, 100, 200],
            [1 << 30, 1 << 30, 1 << 30],
            dst_overrides=[0x1000, 0x2000, 0x3000],
        )
        iterator = FilesRequestsIterator(16, [chunks])
        request = iterator.next_request()
        self.assertEqual(len(request.files[0].sizes), 3)
        # One request served them all: none of them needed the 16-byte budget.
        self.assertIsNone(iterator.next_request())


if __name__ == "__main__":
    unittest.main()
