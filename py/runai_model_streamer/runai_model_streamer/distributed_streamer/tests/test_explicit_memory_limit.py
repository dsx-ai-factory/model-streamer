# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A memory_limit passed to stream_files is the host ring of THIS process: it overrides
RUNAI_STREAMER_MEMORY_LIMIT, is never divided between the ranks on the node, and is floored at the
largest range in the request."""

import os
import unittest
from unittest.mock import MagicMock, patch

from runai_model_streamer.distributed_streamer import distributed_streamer as module
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DistributedStreamer,
    _distributedStreamer,
    host_memory_limit,
)
from runai_model_streamer.file_streamer.requests_iterator import (
    FileChunks,
    RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME,
)


class HostMemoryLimit(unittest.TestCase):
    def test_floored_at_the_largest_range(self):
        self.assertEqual(host_memory_limit(1000, 2500), 2500)

    def test_a_limit_above_the_largest_range_is_kept(self):
        self.assertEqual(host_memory_limit(3000, 2500), 3000)

    def test_none_and_modes_pass_through(self):
        for limit in (None, -1, 0):
            with self.subTest(limit=limit):
                self.assertEqual(host_memory_limit(limit, 2500), limit)


class RankMemoryLimitWithExplicitLimit(unittest.TestCase):
    def streamer(self, num_processes_on_node: int, max_chunk: int, memory_limit):
        streamer = _distributedStreamer(None)
        streamer.num_processes_on_node = num_processes_on_node
        streamer.max_chunk = max_chunk
        streamer.memory_limit = memory_limit
        return streamer

    @patch.dict(os.environ, {RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME: "8000"})
    def test_overrides_the_variable_and_is_not_divided(self):
        self.assertEqual(self.streamer(8, 0, 3000).rank_memory_limit(), 3000)

    @patch.dict(os.environ, {}, clear=True)
    def test_floored_at_the_largest_range(self):
        self.assertEqual(self.streamer(8, 2500, 1000).rank_memory_limit(), 2500)

    @patch.dict(os.environ, {RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME: "8000"})
    def test_no_explicit_limit_keeps_the_node_total(self):
        self.assertEqual(self.streamer(8, 0, None).rank_memory_limit(), 1000)


class DistributedHostPathWithExplicitLimit(unittest.TestCase):
    """The limit reaches the host ring of a distributed stream."""

    def host_call(self, memory_limit, max_chunk):
        requests = [FileChunks(id=0, path="m.safetensors", offsets=[0], sizes=[8])]

        streamer = _distributedStreamer.__new__(_distributedStreamer)
        streamer.file_streamer = MagicMock()
        streamer.distribution_group = None
        streamer.rank = 0
        streamer.original_group_rank = 0

        params = MagicMock()
        params.min_device_free_memory = None
        params.num_processes_on_node = 8
        params.max_chunk = max_chunk
        params.metadata_rows = None

        span = MagicMock()
        span.partition = [(requests[0], {})]
        span.total_chunks = 1
        span.sizes_by_rank = [8]

        fake_dist = MagicMock()
        fake_dist.get_world_size.return_value = 1
        fake_dist.get_rank.return_value = 0

        with patch.object(module, "dist", fake_dist), \
             patch.object(module, "partition_for_rank", return_value=span), \
             patch.object(module, "agreed_slot_shape", return_value=None), \
             patch.object(module, "device_support", return_value=None), \
             patch.object(module, "log_partition_info", MagicMock()), \
             patch.object(module, "log_rank_span_info", MagicMock()), \
             patch.object(_distributedStreamer, "create_group", lambda self, p: None), \
             patch.object(_distributedStreamer, "set_rank", lambda self: None), \
             patch.object(_distributedStreamer, "check_the_group_agreed", lambda self: None), \
             patch.dict(os.environ, {RUNAI_STREAMER_MEMORY_LIMIT_ENV_VAR_NAME: "8000"}):
            streamer.stream_files(requests, None, "cpu", params, False, memory_limit=memory_limit)

        streamer.file_streamer.stream_files.assert_called_once()
        return streamer.file_streamer.stream_files.call_args.kwargs

    def test_the_explicit_limit_arrives_undivided(self):
        self.assertEqual(self.host_call(3000, 8).get("memory_limit"), 3000)

    def test_the_explicit_limit_is_floored(self):
        self.assertEqual(self.host_call(1000, 2500).get("memory_limit"), 2500)

    def test_without_one_the_node_total_is_divided(self):
        self.assertEqual(self.host_call(None, 8).get("memory_limit"), 1000)


class NonDistributedPathWithExplicitLimit(unittest.TestCase):
    """The limit reaches the FileStreamer when the stream is not distributed."""

    def plain_call(self, memory_limit):
        requests = [FileChunks(id=0, path="m.safetensors", offsets=[0, 2500], sizes=[2500, 8])]
        streamer = DistributedStreamer.__new__(DistributedStreamer)
        streamer.file_streamer = MagicMock()
        streamer.file_streamer.requests_iterator = None
        streamer.params = MagicMock()
        streamer.params.max_chunk = 2500
        streamer.is_distributed = False
        with patch.object(DistributedStreamer, "set_is_distributed", lambda self, d, dev: None):
            streamer.stream_files(requests, None, "cpu", is_distributed=False,
                                  discover_ranks=False, memory_limit=memory_limit)
        streamer.file_streamer.stream_files.assert_called_once()
        return streamer.file_streamer.stream_files.call_args.kwargs

    def test_the_explicit_limit_arrives(self):
        self.assertEqual(self.plain_call(3000).get("memory_limit"), 3000)

    def test_the_explicit_limit_is_floored(self):
        self.assertEqual(self.plain_call(1000).get("memory_limit"), 2500)

    def test_no_limit_stays_no_limit(self):
        """None must travel as None, so FileStreamer still reads the variable or the default."""
        self.assertIsNone(self.plain_call(None).get("memory_limit"))


if __name__ == "__main__":
    unittest.main()
