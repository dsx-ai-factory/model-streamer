# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import gc
import unittest
import weakref
from unittest.mock import patch

import torch

from runai_model_streamer.distributed_streamer.distributed_streamer import _distributedStreamer


class _FakeCudaTensor(torch.Tensor):
    """CPU-backed tensor subclass reporting is_cuda=True so own_all's foreach path can be tested on CPU."""

    @property
    def is_cuda(self) -> bool:
        return True


class TestOwnAll(unittest.TestCase):
    def test_cpu_buffers_use_clone_fallback_and_return_independent_copies(self):
        slab = torch.arange(16, dtype=torch.uint8)
        views = [slab[0:4], slab[4:4], slab[4:10], slab[10:16]]

        with patch.object(torch, "_foreach_copy_", side_effect=AssertionError("must not run on CPU")):
            owned = _distributedStreamer.own_all(views)

        self.assertEqual([t.tolist() for t in owned], [v.tolist() for v in views])
        slab.fill_(255)
        self.assertEqual(owned[0].tolist(), [0, 1, 2, 3])
        self.assertEqual(owned[1].tolist(), [])
        self.assertEqual(owned[2].tolist(), [4, 5, 6, 7, 8, 9])
        self.assertEqual(owned[3].tolist(), [10, 11, 12, 13, 14, 15])

    def test_empty_and_single_buffer_do_not_call_foreach_copy(self):
        with patch.object(torch, "_foreach_copy_", side_effect=AssertionError("must not run")):
            self.assertEqual(_distributedStreamer.own_all([]), [])

            src = torch.tensor([7, 8, 9], dtype=torch.uint8)
            single = _distributedStreamer.own_all([src])
            self.assertEqual(len(single), 1)
            src.fill_(0)
            self.assertEqual(single[0].tolist(), [7, 8, 9])

    def test_missing_foreach_copy_falls_back_to_clone(self):
        slab = torch.tensor([1, 2, 3, 4], dtype=torch.uint8)
        views = [
            slab[0:2].as_subclass(_FakeCudaTensor),
            slab[2:4].as_subclass(_FakeCudaTensor),
        ]

        with patch.object(torch, "_foreach_copy_", None):
            owned = _distributedStreamer.own_all(views)

        slab.fill_(0)
        self.assertEqual([t.tolist() for t in owned], [[1, 2], [3, 4]])

    def test_cuda_buffers_including_zero_byte_tensors_use_batched_foreach_copy(self):
        slab = torch.arange(12, dtype=torch.uint8)
        views = [
            slab[0:0].as_subclass(_FakeCudaTensor),
            slab[0:5].as_subclass(_FakeCudaTensor),
            slab[5:5].as_subclass(_FakeCudaTensor),
            slab[5:12].as_subclass(_FakeCudaTensor),
        ]
        real_foreach = torch._foreach_copy_
        calls = []

        def spy_foreach(dsts, srcs):
            calls.append((len(dsts), len(srcs)))
            real_foreach(dsts, srcs)

        with patch.object(torch, "_foreach_copy_", side_effect=spy_foreach):
            owned = _distributedStreamer.own_all(views)

        self.assertEqual(calls, [(4, 4)])
        self.assertEqual([t.numel() for t in owned], [0, 5, 0, 7])
        slab.fill_(99)
        self.assertEqual(owned[0].tolist(), [])
        self.assertEqual(owned[1].tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(owned[2].tolist(), [])
        self.assertEqual(owned[3].tolist(), [5, 6, 7, 8, 9, 10, 11])
        # Each non-empty output must be its own allocation, not a view into one shared slab.
        self.assertNotEqual(owned[1].untyped_storage().data_ptr(), owned[3].untyped_storage().data_ptr())

    def test_all_zero_byte_cuda_buffers(self):
        empty = torch.empty(0, dtype=torch.uint8)
        views = [
            empty.as_subclass(_FakeCudaTensor),
            empty.as_subclass(_FakeCudaTensor),
        ]

        owned = _distributedStreamer.own_all(views)
        self.assertEqual(len(owned), 2)
        self.assertEqual([t.numel() for t in owned], [0, 0])

    def test_iter_owned_bounds_batch_bytes_and_releases_references_on_yield(self):
        slab = torch.arange(20, dtype=torch.uint8)
        views = [
            slab[0:4].as_subclass(_FakeCudaTensor),
            slab[4:8].as_subclass(_FakeCudaTensor),
            slab[8:12].as_subclass(_FakeCudaTensor),
            slab[12:16].as_subclass(_FakeCudaTensor),
            slab[16:20].as_subclass(_FakeCudaTensor),
        ]
        real_foreach = torch._foreach_copy_
        batch_bytes_seen = []

        def spy_foreach(dsts, srcs):
            batch_bytes_seen.append(sum(s.nbytes for s in srcs))
            real_foreach(dsts, srcs)

        refs = []
        values = []
        with patch.object(torch, "_foreach_copy_", side_effect=spy_foreach):
            gen = _distributedStreamer.iter_owned(views, batch_bytes=8)
            first = next(gen)
            values.append(first.tolist())
            refs.append(weakref.ref(first))
            del first
            gc.collect()
            # First tensor's reference was dropped from the batch list as soon as it was yielded.
            self.assertIsNone(refs[0]())

            for item in gen:
                values.append(item.tolist())
                ref = weakref.ref(item)
                del item
                gc.collect()
                self.assertIsNone(ref())

        # 20 bytes in 4-byte chunks with an 8-byte cap: two 8-byte foreach batches + one 4-byte tail.
        self.assertEqual(batch_bytes_seen, [8, 8])
        self.assertEqual(values, [
            [0, 1, 2, 3],
            [4, 5, 6, 7],
            [8, 9, 10, 11],
            [12, 13, 14, 15],
            [16, 17, 18, 19],
        ])

    def test_iter_owned_pulls_sources_lazily_one_batch_at_a_time(self):
        slab = torch.arange(20, dtype=torch.uint8)
        pulled = []

        def sources():
            for start in range(0, 20, 4):
                pulled.append(start)
                yield slab[start:start + 4].as_subclass(_FakeCudaTensor)

        gen = _distributedStreamer.iter_owned(sources(), batch_bytes=8)
        self.assertEqual(pulled, [])
        self.assertEqual(next(gen).tolist(), [0, 1, 2, 3])
        # The first batch closes when the third source would overflow it; nothing beyond is read.
        self.assertEqual(pulled, [0, 4, 8])
        self.assertEqual(next(gen).tolist(), [4, 5, 6, 7])
        self.assertEqual(pulled, [0, 4, 8])
        self.assertEqual([t.tolist() for t in gen],
                         [[8, 9, 10, 11], [12, 13, 14, 15], [16, 17, 18, 19]])

    def test_iter_owned_flushes_batch_before_host_or_oversized_buffer(self):
        slab = torch.arange(24, dtype=torch.uint8)
        views = [
            slab[0:2].as_subclass(_FakeCudaTensor),
            slab[2:4].as_subclass(_FakeCudaTensor),
            slab[4:6],
            slab[6:8].as_subclass(_FakeCudaTensor),
            slab[8:24].as_subclass(_FakeCudaTensor),
        ]
        owned = [t.tolist() for t in _distributedStreamer.iter_owned(views, batch_bytes=8)]
        self.assertEqual(owned, [v.tolist() for v in views])

    def test_iter_owned_clones_oversized_tensors_lazily_without_foreach(self):
        slab = torch.arange(30, dtype=torch.uint8)
        views = [
            slab[0:10].as_subclass(_FakeCudaTensor),
            slab[10:20].as_subclass(_FakeCudaTensor),
            slab[20:30].as_subclass(_FakeCudaTensor),
        ]

        with patch.object(torch, "_foreach_copy_", side_effect=AssertionError("must not batch oversized tensors")):
            gen = _distributedStreamer.iter_owned(views, batch_bytes=8)
            first = next(gen)
            self.assertEqual(first.tolist(), list(range(10)))
            ref = weakref.ref(first)
            del first
            gc.collect()
            self.assertIsNone(ref())
            rest = [item.tolist() for item in gen]
            self.assertEqual(rest, [list(range(10, 20)), list(range(20, 30))])


if __name__ == "__main__":
    unittest.main()
