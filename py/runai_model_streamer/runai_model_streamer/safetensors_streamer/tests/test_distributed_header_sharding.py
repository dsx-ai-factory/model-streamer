# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Muqi Li
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack, contextmanager
from datetime import timedelta
import json
import multiprocessing
import os
import shutil
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
from safetensors.torch import save_file

from runai_model_streamer.distributed_streamer import distributed_streamer as dist_mod
from runai_model_streamer.safetensors_streamer import safetensors_pytorch as sp
from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer


def _make_fake_headers(num_files: int = 4):
    headers_by_path = {}
    for i in range(num_files):
        blob = {f"w{i}": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}
        headers_by_path[f"s3://unit-bucket/shard-{i}.safetensors"] = json.dumps(blob).encode()
    return headers_by_path


class _FakeHeaderFS:
    def __init__(self, headers_by_path, params=None, fail_paths=()):
        self._headers_by_path = headers_by_path
        self._fail_paths = set(fail_paths)
        self.stream_calls = []
        self.memory_limits = []
        self._pending = []
        self.params = (
            params
            if params is not None
            else SimpleNamespace(
                discover_local_ranks=lambda: None,
                get_broadcast_timeout=lambda: 600,
                broadcast_timeout=None,
            )
        )

    def stream_files(self, reqs, *_args, memory_limit=None, **_kwargs):
        self.stream_calls.append([r.path for r in reqs])
        self.memory_limits.append(memory_limit)
        self._pending = []
        for r in reqs:
            if r.path in self._fail_paths:
                raise RuntimeError(f"simulated S3 header read error for {r.path}")
            raw = self._headers_by_path[r.path]
            data = struct.pack("<Q", len(raw)) if r.offsets[0] == 0 else raw
            self._pending.append((r.id, 0, torch.frombuffer(bytearray(data), dtype=torch.uint8)))

    def get_chunks(self):
        yield from self._pending


def _worker(rank, world_size, store_path, scenario, args, out_q):
    os.environ["RUNAI_STREAMER_DIST"] = "1"
    os.environ["RUNAI_STREAMER_DIST_TIMEOUT"] = "3"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=10),
    )
    try:
        out_q.put((rank, scenario(rank, *args)))
        # Keep the peer alive until the discovery subgroup times out on its own.
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _read_error(rank):
    headers_by_path = _make_fake_headers()
    paths = list(headers_by_path)
    fail_paths = {paths[1]} if rank == 1 else set()
    fs = _FakeHeaderFS(headers_by_path, params=dist_mod._distributedStreamerParams(), fail_paths=fail_paths)
    try:
        sp.SafetensorsMetadata.from_files(fs, paths, None, discover_ranks=True)
    except Exception as exc:
        return type(exc).__name__, str(exc)
    return None, None


def _asymmetric_gather_failure(rank, paths):
    gather = dist.all_gather_object

    def gather_then_fail(output, payload, group=None):
        gather(output, payload, group=group)
        # Both contributions must reach Gloo before rank 1 fails. Discovery gathers hostnames.
        if rank == 1 and isinstance(payload, dict):
            raise RuntimeError("simulated failure receiving headers")

    loads = []
    with patch.object(sp, "_is_object_storage_path", return_value=True), \
            patch.object(dist, "all_gather_object", gather_then_fail), \
            patch.object(dist, "all_reduce", wraps=dist.all_reduce) as votes, \
            SafetensorsStreamer() as streamer:
        for _ in range(2):
            streamer.stream_files(paths, None, "cpu", is_distributed=True, memory_limit=1024)
            tensors = {name: tensor.item() for name, tensor in streamer.get_tensors()}
            loads.append((
                tensors, streamer.file_streamer.is_distributed, dist_mod._distribution_is_lost(), votes.call_count,
            ))
    return loads


class TestDistributedHeaderSharding(unittest.TestCase):
    def test_distributed_header_sharding_and_gather_failure_fallback(self):
        headers_by_path = _make_fake_headers(4)
        paths = list(headers_by_path)

        # The peer (rank 1) contributes the odd files.
        peer = _FakeHeaderFS(headers_by_path)
        peer_raw = sp.SafetensorsMetadata._read_raw_headers(peer, [paths[1], paths[3]], None, False)
        peer_payload = {1: peer_raw[0], 3: peer_raw[1]}

        def fake_all_gather(gathered, obj, group=None):
            gathered[0] = obj
            gathered[1] = peer_payload

        @contextmanager
        def distributed(gather):
            with ExitStack() as stack:
                stack.enter_context(patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "auto"}))
                stack.enter_context(patch.object(sp.dist, "is_initialized", return_value=True))
                stack.enter_context(patch.object(sp.dist, "get_world_size", return_value=2))
                stack.enter_context(patch.object(sp.dist, "get_rank", return_value=0))
                stack.enter_context(patch.object(sp.dist, "all_gather_object", side_effect=gather))
                stack.enter_context(patch.object(dist_mod, "_group_cache", {("discovery",): object()}))
                stack.enter_context(patch.object(dist_mod, "_distribution_is_lost", return_value=False))
                yield

        # Rank 0 reads only its own half, yet ends with every header, in order.
        fs = _FakeHeaderFS(headers_by_path)
        with distributed(fake_all_gather):
            metas = sp.SafetensorsMetadata.from_files(fs, paths, None, discover_ranks=True, memory_limit=1024)
        self.assertEqual(fs.stream_calls, [[paths[0], paths[2]], [paths[0], paths[2]]])
        self.assertEqual(fs.memory_limits, [1024, 1024])
        self.assertEqual([m.tensors_metadata[0].name for m in metas], ["w0", "w1", "w2", "w3"])

        # A non-distributed read never shards.
        fs_plain = _FakeHeaderFS(headers_by_path)
        sp.SafetensorsMetadata.from_files(fs_plain, paths, None, discover_ranks=False)
        self.assertEqual(fs_plain.stream_calls[0], paths)

        # Disabled or invalid RUNAI_STREAMER_DIST never initiates header-sharding collectives.
        for mode in ("0", "2"):
            fs_mode = _FakeHeaderFS(headers_by_path)
            with distributed(fake_all_gather), patch.dict(
                os.environ, {"RUNAI_STREAMER_DIST": mode}
            ):
                metas = sp.SafetensorsMetadata.from_files(fs_mode, paths, None, discover_ranks=True)
            self.assertEqual(fs_mode.stream_calls[0], paths)
            self.assertEqual([m.tensors_metadata[0].name for m in metas], ["w0", "w1", "w2", "w3"])

        # A failed gather loses distribution for the job and this rank reads everything.
        def failing_gather(gathered, obj, group=None):
            raise RuntimeError("gloo timed out")

        fs_fallback = _FakeHeaderFS(headers_by_path)
        lose = MagicMock()
        with distributed(failing_gather), patch.object(dist_mod, "_lose_distribution", lose):
            metas = sp.SafetensorsMetadata.from_files(fs_fallback, paths, None, discover_ranks=True, memory_limit=0)
        lose.assert_called_once()
        self.assertEqual(fs_fallback.stream_calls[-1], paths)
        self.assertEqual(fs_fallback.memory_limits, [0] * 4)
        self.assertEqual([m.tensors_metadata[0].name for m in metas], ["w0", "w1", "w2", "w3"])

    def _run_two_ranks(self, scenario, *args):
        world_size = 2
        tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmpdir, ignore_errors=True)
        store_path = os.path.join(tmpdir, "gloo_store")

        ctx = multiprocessing.get_context("spawn")
        out_q = ctx.Queue()
        procs = [
            ctx.Process(
                target=_worker,
                args=(rank, world_size, store_path, scenario, args, out_q),
            )
            for rank in range(world_size)
        ]
        for proc in procs:
            proc.start()

        try:
            for proc in procs:
                proc.join(timeout=30)
            hung = [p.pid for p in procs if p.is_alive()]
            self.assertEqual(hung, [], f"Rank(s) hung waiting in sharded header gather: {hung}")
        finally:
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5)

        for rank, proc in enumerate(procs):
            self.assertEqual(proc.exitcode, 0, f"Rank {rank} crashed with exitcode={proc.exitcode}")

        results = dict(out_q.get(timeout=5) for _ in range(world_size))
        self.assertEqual(set(results.keys()), {0, 1})
        return results

    def test_sharded_header_read_error_propagates_to_all_ranks_without_hang(self):
        for rank, (exc_name, exc_msg) in self._run_two_ranks(_read_error).items():
            self.assertEqual(exc_name, "ValueError", f"Rank {rank} got {exc_name}: {exc_msg}")
            self.assertIn("simulated S3 header read error", exc_msg)

    def test_one_rank_gather_failure_falls_back_on_both_ranks(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [os.path.join(directory, f"shard-{i}.safetensors") for i in range(2)]
            for i, path in enumerate(paths):
                save_file({f"w{i}": torch.tensor([i + 1])}, path)
            results = self._run_two_ranks(_asymmetric_gather_failure, paths)

        for rank, loads in results.items():
            with self.subTest(rank=rank):
                self.assertEqual(len(loads), 2)
                for tensors, distributed, lost, votes in loads:
                    self.assertEqual(tensors, {"w0": 1, "w1": 2})
                    self.assertFalse(distributed)
                    self.assertTrue(lost)
                    # Only rank 0 reaches the first cache vote. Neither rank retries on reuse.
                    self.assertEqual(votes, 1 if rank == 0 else 0)


if __name__ == "__main__":
    unittest.main()
