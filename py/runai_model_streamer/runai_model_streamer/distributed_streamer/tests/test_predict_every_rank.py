# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import MagicMock, patch

import torch

from runai_model_streamer.distributed_streamer import distributed_streamer as dist_mod
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    _distributedStreamer,
    _distributedStreamerParams,
    partition,
    predicted_slots,
    SENT_RING_BOUNDS,
)
from runai_model_streamer.file_streamer import FileChunks


class TestPredictEveryRank(unittest.TestCase):
    def _make_worker(self, *, sends_directly: bool, group_size: int = 2, rank: int = 0):
        fs = MagicMock()
        worker = _distributedStreamer(fs)
        worker.sends_directly = sends_directly
        worker.group_size = group_size
        worker.rank = rank
        worker.original_group_rank = rank
        worker.local_group_global_ranks = list(range(group_size))
        worker.slot_shape = (1024, 2) if sends_directly else None
        worker.device = torch.device("cpu")
        return worker

    def test_predict_every_rank_matches_partition_and_predicted_slots(self):
        requests = [
            FileChunks.contiguous(0, "a.safetensors", 0, [256, 256, 512]),
            FileChunks.contiguous(1, "b.safetensors", 0, [512, 256]),
        ]
        worker = self._make_worker(sends_directly=True, group_size=2)
        worker.predict_every_rank(requests)

        shares = partition(requests, 2)
        expected = [
            list(predicted_slots(requests, 2, r, 1024, SENT_RING_BOUNDS.max_ranges, shares[r]))
            for r in range(2)
        ]
        self.assertEqual(worker.predicted, expected)

    def test_predict_every_rank_clears_predicted_when_not_sending_directly(self):
        requests = [FileChunks.contiguous(0, "a.safetensors", 0, [256, 256])]
        worker = self._make_worker(sends_directly=False, group_size=2)
        worker.predicted = [[[]]]
        worker.predict_every_rank(requests)
        self.assertIsNone(worker.predicted)

    def test_stream_files_submits_reads_before_predicting_peers(self):
        requests = [
            FileChunks.contiguous(0, "a.safetensors", 0, [256, 256]),
            FileChunks.contiguous(1, "b.safetensors", 0, [256, 256]),
        ]
        events = []

        fs = MagicMock()
        fs.stream_files.side_effect = lambda *args, **kwargs: events.append("submit_reads")
        worker = _distributedStreamer(fs)
        worker.distribution_group = object()

        orig_predict = worker.predict_every_rank

        def record_predict(reqs):
            events.append("predict_every_rank")
            return orig_predict(reqs)

        params = _distributedStreamerParams()
        params.num_processes_on_node = 2
        params.my_global_rank = 0
        params.groups_by_ranks = [[0, 1]]
        params.max_chunk = 256
        params.metadata_rows = 5
        params.min_device_free_memory = 8 << 30

        with patch.object(dist_mod, "resolve_device", return_value=torch.device("cpu")), \
                patch.object(dist_mod, "device_support", return_value=object()), \
                patch.object(dist_mod, "agreed_slot_shape", return_value=dist_mod.AgreedRing(1024, 2, 2)), \
                patch.object(worker, "create_group", return_value=worker.distribution_group), \
                patch.object(worker, "set_rank", side_effect=lambda: setattr(worker, "rank", 0)), \
                patch.object(worker, "check_the_group_agreed"), \
                patch.object(worker, "predict_every_rank", side_effect=record_predict), \
                patch("torch.distributed.get_world_size", return_value=2):
            worker.stream_files(requests, None, "cpu", params, owned=True)

        self.assertEqual(events, ["submit_reads", "predict_every_rank"])
        self.assertTrue(worker.reading_from_storage)
        self.assertIsNotNone(worker.predicted)
        self.assertEqual(len(worker.predicted), 2)

    def test_failed_prediction_drains_submitted_reads(self):
        requests = [
            FileChunks.contiguous(0, "a.safetensors", 0, [256, 256]),
            FileChunks.contiguous(1, "b.safetensors", 0, [256, 256]),
        ]
        events = []

        fs = MagicMock()
        fs.stream_files.side_effect = lambda *args, **kwargs: events.append("submit_reads")
        fs.drain_live_submissions.side_effect = lambda: events.append("drain")
        worker = _distributedStreamer(fs)
        worker.distribution_group = object()

        params = _distributedStreamerParams()
        params.num_processes_on_node = 2
        params.my_global_rank = 0
        params.groups_by_ranks = [[0, 1]]
        params.max_chunk = 256
        params.metadata_rows = 5
        params.min_device_free_memory = 8 << 30

        with patch.object(dist_mod, "resolve_device", return_value=torch.device("cpu")), \
                patch.object(dist_mod, "device_support", return_value=object()), \
                patch.object(dist_mod, "agreed_slot_shape", return_value=dist_mod.AgreedRing(1024, 2, 2)), \
                patch.object(worker, "create_group", return_value=worker.distribution_group), \
                patch.object(worker, "set_rank", side_effect=lambda: setattr(worker, "rank", 0)), \
                patch.object(worker, "check_the_group_agreed"), \
                patch.object(worker, "predict_every_rank", side_effect=MemoryError("predict")), \
                patch("torch.distributed.get_world_size", return_value=2):
            with self.assertRaises(MemoryError):
                worker.stream_files(requests, None, "cpu", params, owned=True)

        self.assertEqual(events, ["submit_reads", "drain"])

    def test_empty_share_rank_still_predicts_peers(self):
        # Single chunk across 2 ranks: rank 1 has an empty share and must still compute self.predicted.
        requests = [FileChunks.contiguous(0, "a.safetensors", 0, [256])]
        fs = MagicMock()
        worker = _distributedStreamer(fs)
        worker.distribution_group = object()

        params = _distributedStreamerParams()
        params.num_processes_on_node = 2
        params.my_global_rank = 1
        params.groups_by_ranks = [[0, 1]]
        params.max_chunk = 256
        params.metadata_rows = 2
        params.min_device_free_memory = 8 << 30

        def set_rank_1():
            worker.rank = 1
            worker.original_group_rank = 1

        with patch.object(dist_mod, "resolve_device", return_value=torch.device("cpu")), \
                patch.object(dist_mod, "device_support", return_value=object()), \
                patch.object(dist_mod, "agreed_slot_shape", return_value=dist_mod.AgreedRing(1024, 2, 2)), \
                patch.object(worker, "create_group", return_value=worker.distribution_group), \
                patch.object(worker, "set_rank", side_effect=set_rank_1), \
                patch.object(worker, "check_the_group_agreed"), \
                patch("torch.distributed.get_world_size", return_value=2):
            worker.stream_files(requests, None, "cpu", params, owned=True)

        fs.stream_files.assert_not_called()
        self.assertFalse(worker.reading_from_storage)
        self.assertIsNotNone(worker.predicted)
        self.assertEqual(len(worker.predicted), 2)
        self.assertGreater(len(worker.predicted[0]), 0)
        self.assertEqual(worker.predicted[1], [])


if __name__ == "__main__":
    unittest.main()
