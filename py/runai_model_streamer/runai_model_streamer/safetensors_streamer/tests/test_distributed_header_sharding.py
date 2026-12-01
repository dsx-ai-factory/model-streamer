# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os
import unittest
from unittest.mock import patch

import torch


class TestDistributedHeaderSharding(unittest.TestCase):
    def test_distributed_header_sharding_and_gather_failure_fallback(self):
        import json
        import struct
        from types import SimpleNamespace
        from unittest.mock import MagicMock
        from runai_model_streamer.safetensors_streamer import safetensors_pytorch as sp
        from runai_model_streamer.distributed_streamer import distributed_streamer as dist_mod

        headers_by_path = {}
        for i in range(4):
            blob = {f"w{i}": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}
            headers_by_path[f"s3://unit-bucket/shard-{i}.safetensors"] = json.dumps(blob).encode()
        paths = list(headers_by_path)

        class FakeFS:
            def __init__(self):
                self.stream_calls = []
                self._pending = []
                self.params = SimpleNamespace(
                    discover_local_ranks=lambda: None,
                    get_broadcast_timeout=lambda: 600,
                    broadcast_timeout=None,
                )

            def stream_files(self, reqs, *_args, **_kwargs):
                self.stream_calls.append([r.path for r in reqs])
                self._pending = []
                for r in reqs:
                    raw = headers_by_path[r.path]
                    data = struct.pack("<Q", len(raw)) if r.offsets[0] == 0 else raw
                    self._pending.append((r.id, 0, torch.frombuffer(bytearray(data), dtype=torch.uint8)))

            def get_chunks(self):
                yield from self._pending

        # The peer (rank 1) contributes the odd files.
        peer = FakeFS()
        peer_raw = sp.SafetensorsMetadata._read_raw_headers(peer, [paths[1], paths[3]], None, False)
        peer_payload = {1: peer_raw[0], 3: peer_raw[1]}

        def fake_all_gather(gathered, obj, group=None):
            gathered[0] = obj
            gathered[1] = peer_payload

        def distributed(gather):
            return (
                patch.object(sp.dist, "is_initialized", return_value=True),
                patch.object(sp.dist, "get_world_size", return_value=2),
                patch.object(sp.dist, "get_rank", return_value=0),
                patch.object(sp.dist, "all_gather_object", side_effect=gather),
                patch.object(dist_mod, "_group_cache", {("discovery",): object()}),
                patch.object(dist_mod, "_distribution_is_lost", return_value=False),
            )

        # Rank 0 reads only its own half, yet ends with every header, in order.
        fs = FakeFS()
        p = distributed(fake_all_gather)
        with p[0], p[1], p[2], p[3], p[4], p[5]:
            metas = sp.SafetensorsMetadata.from_files(fs, paths, None, discover_ranks=True)
        self.assertEqual(fs.stream_calls, [[paths[0], paths[2]], [paths[0], paths[2]]])
        self.assertEqual([m.tensors_metadata[0].name for m in metas], ["w0", "w1", "w2", "w3"])

        # A non-distributed read never shards.
        fs_plain = FakeFS()
        sp.SafetensorsMetadata.from_files(fs_plain, paths, None, discover_ranks=False)
        self.assertEqual(fs_plain.stream_calls[0], paths)

        # Invalid RUNAI_STREAMER_DIST never initiates header-sharding collectives.
        fs_invalid_env = FakeFS()
        p = distributed(fake_all_gather)
        with p[0], p[1], p[2], p[3], p[4], p[5], patch.dict(
            os.environ, {"RUNAI_STREAMER_DIST": "2"}
        ):
            metas = sp.SafetensorsMetadata.from_files(fs_invalid_env, paths, None, discover_ranks=True)
        self.assertEqual(fs_invalid_env.stream_calls[0], paths)
        self.assertEqual([m.tensors_metadata[0].name for m in metas], ["w0", "w1", "w2", "w3"])

        # A failed gather loses distribution for the job and this rank reads everything.
        def failing_gather(gathered, obj, group=None):
            raise RuntimeError("gloo timed out")

        fs_fallback = FakeFS()
        lose = MagicMock()
        p = distributed(failing_gather)
        with p[0], p[1], p[2], p[3], p[4], p[5], patch.object(dist_mod, "_lose_distribution", lose):
            metas = sp.SafetensorsMetadata.from_files(fs_fallback, paths, None, discover_ranks=True)
        lose.assert_called_once()
        self.assertEqual(fs_fallback.stream_calls[-1], paths)
        self.assertEqual([m.tensors_metadata[0].name for m in metas], ["w0", "w1", "w2", "w3"])



if __name__ == "__main__":
    unittest.main()
