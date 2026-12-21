# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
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


if __name__ == "__main__":
    unittest.main()
