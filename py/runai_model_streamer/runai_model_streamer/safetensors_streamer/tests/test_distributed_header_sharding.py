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
        self.distributed_streamer = SimpleNamespace(distribution_group=None)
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

    def stream_files(self, file_stream_requests, *_args, memory_limit=None, **_kwargs):
        if _kwargs.get("is_distributed"):
            return
        self.stream_calls.append([r.path for r in file_stream_requests])
        self.memory_limits.append(memory_limit)
        self._pending = []
        for r in file_stream_requests:
            if r.path in self._fail_paths:
                raise RuntimeError(f"simulated S3 header read error for {r.path}")
            raw = self._headers_by_path[r.path]
            data = struct.pack("<Q", len(raw)) if r.offsets[0] == 0 else raw
            self._pending.append((r.id, 0, torch.frombuffer(bytearray(data), dtype=torch.uint8)))

    def get_chunks(self):
        yield from self._pending

    def ring_info(self):
        return None


@contextmanager
def _distributed(gather, mode="1", config="cpu:gloo", *, world_size=2, rank=0):
    discovery = object()
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, {"RUNAI_STREAMER_DIST": mode}))
        stack.enter_context(patch.object(dist, "is_initialized", return_value=True))
        stack.enter_context(patch.object(dist, "get_world_size", return_value=world_size))
        stack.enter_context(patch.object(dist, "get_rank", return_value=rank))
        stack.enter_context(patch.object(dist, "get_backend_config", return_value=config))
        exchange = stack.enter_context(patch.object(dist, "all_gather_object", side_effect=gather))
        barrier = stack.enter_context(patch.object(dist, "barrier"))
        stack.enter_context(patch.object(dist_mod, "_group_cache", {("discovery",): discovery}))
        stack.enter_context(patch.object(dist_mod, "_distribution_is_lost", return_value=False))
        yield exchange, barrier, discovery


def _worker(rank, world_size, store_path, scenario, args, out_q):
    os.environ["RUNAI_STREAMER_DIST"] = "1"
    os.environ["RUNAI_STREAMER_DIST_TIMEOUT"] = "3"
    os.environ["RUNAI_STREAMER_DIST_BUFFER_MIN_BYTESIZE"] = "0"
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


def _auto_gloo(rank, paths):
    with patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "auto"}), \
            patch.object(sp, "_is_object_storage_path", return_value=True), \
            patch.object(dist, "all_gather_object", wraps=dist.all_gather_object) as gather, \
            SafetensorsStreamer() as streamer:
        loads = []
        for _ in range(2):
            streamer.stream_files(paths, device="cpu", is_distributed=True)
            loads.append({name: tensor.item() for name, tensor in streamer.get_tensors()})
        return loads, gather.call_count, dist_mod._distribution_is_lost()


def _asymmetric_gather_failure(rank, paths, warm=False):
    gather = dist.all_gather_object
    if rank == 1:
        paths = paths[::-1]

    def gather_then_fail(output, payload, group=None):
        gather(output, payload, group=group)
        # Both contributions must reach Gloo before rank 1 fails. Discovery gathers hostnames.
        if rank == 1 and isinstance(payload, dict):
            raise RuntimeError("simulated failure receiving headers")

    def load():
        streamer.stream_files(paths, None, "cpu", is_distributed=True, memory_limit=1024)
        tensors = {name: tensor.item() for name, tensor in streamer.get_tensors()}
        fs = streamer.file_streamer
        held = fs.distributed_streamer.distribution_group is not None
        return tensors, fs.is_distributed, dist_mod._distribution_is_lost(), held

    with patch.object(sp, "_is_object_storage_path", return_value=True), SafetensorsStreamer() as streamer:
        healthy = [load(), load()] if warm else []
        with patch.object(dist, "all_gather_object", gather_then_fail), \
                patch.object(dist, "all_reduce", wraps=dist.all_reduce) as votes:
            fallback = [load(), load()]
    return healthy, fallback, votes.call_count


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

        # Rank 0 reads only its own half, yet ends with every header, in order.
        fs = _FakeHeaderFS(headers_by_path)
        with _distributed(fake_all_gather):
            metas = sp.SafetensorsMetadata.from_files(fs, paths, None, discover_ranks=True, memory_limit=1024)
        self.assertEqual(fs.stream_calls, [[paths[0], paths[2]], [paths[0], paths[2]]])
        self.assertEqual(fs.memory_limits, [1024, 1024])
        self.assertEqual([m.tensors_metadata[0].name for m in metas], ["w0", "w1", "w2", "w3"])

        # A non-distributed read never shards.
        fs_plain = _FakeHeaderFS(headers_by_path)
        sp.SafetensorsMetadata.from_files(fs_plain, paths, None, discover_ranks=False)
        self.assertEqual(fs_plain.stream_calls[0], paths)

        # A failed gather loses distribution for the job and this rank reads everything.
        def failing_gather(gathered, obj, group=None):
            raise RuntimeError("gloo timed out")

        fs_fallback = _FakeHeaderFS(headers_by_path)
        lose = MagicMock()
        with _distributed(failing_gather), patch.object(dist_mod, "_lose_distribution", lose):
            metas = sp.SafetensorsMetadata.from_files(fs_fallback, paths, None, discover_ranks=True, memory_limit=0)
        lose.assert_called_once()
        self.assertEqual(fs_fallback.stream_calls[-1], paths)
        self.assertEqual(fs_fallback.memory_limits, [0] * 4)
        self.assertEqual([m.tensors_metadata[0].name for m in metas], ["w0", "w1", "w2", "w3"])

    def test_only_a_gloo_build_is_waited_for_before_the_exchange(self):
        """A gloo build votes on the discovery group the headers are gathered on; a device build does not."""
        headers = _make_fake_headers(2)
        paths = list(headers)

        for backend, expected in (("gloo", ["wait", "gather"]), ("nccl", ["gather"])):
            with self.subTest(backend=backend):
                events = []

                def gather(output, payload, group=None):
                    events.append("gather")
                    raw = headers[paths[1]]
                    output[:] = [payload, {1: (len(raw), raw)}]

                fs = _FakeHeaderFS(headers)
                fs.distributed_streamer.builder = SimpleNamespace(
                    backend=backend, wait=lambda: events.append("wait"))
                with _distributed(gather):
                    sp.SafetensorsMetadata.from_files(fs, paths, None)
                self.assertEqual(events, expected)

    def test_fewer_files_than_ranks_skips_header_exchange(self):
        headers = _make_fake_headers(2)
        paths = list(headers)
        headers[paths[0]] += b" " * 4096

        for rank in (0, 63):
            with self.subTest(rank=rank):
                fs = _FakeHeaderFS(headers)
                with _distributed(None, world_size=64, rank=rank) as (exchange, barrier, _):
                    metas = sp.SafetensorsMetadata.from_files(fs, paths, None, memory_limit=8192)
                exchange.assert_not_called()
                barrier.assert_not_called()
                self.assertEqual(fs.stream_calls, [paths, paths])
                self.assertEqual(fs.memory_limits, [8192, 8192])
                self.assertEqual([m.tensors_metadata[0].name for m in metas], ["w0", "w1"])

    def test_header_sharding_uses_the_tensor_destination(self):
        headers = _make_fake_headers(2)
        paths = list(headers)

        def gather(output, payload, group=None):
            raw = headers[paths[1]]
            output[:] = [payload, {1: (len(raw), raw)}]

        for mode, config, device, shard in [
            ("auto", "cpu:gloo,cuda:nccl", "cuda:1", True),
            ("auto", "cpu:gloo,cuda:nccl", "cpu", False),
            ("auto", "xpu:xccl", "xpu:0", True),
            ("1", "cpu:gloo", torch.device("cpu"), True),
            ("1", "cpu:nccl,cuda:nccl", None, False),
            ("1", "cpu:gloo,cuda:gloo", "cuda", False),
            ("1", "cuda:nccl", "cpu", False),
            ("0", "cuda:nccl", "cuda", False),
            ("2", "cuda:nccl", "cuda", False),
        ]:
            with self.subTest(mode=mode, config=config, device=device):
                fs = _FakeHeaderFS(headers)
                streamer = SafetensorsStreamer()
                streamer.file_streamer = fs
                with _distributed(gather, mode, config) as (exchange, barrier, discovery):
                    streamer.stream_files(paths[::-1], device=device, is_distributed=True)
                self.assertEqual(exchange.call_count, 1 if shard else 0)
                if shard:
                    barrier.assert_called_once_with(group=discovery)
                else:
                    barrier.assert_not_called()
                self.assertEqual(fs.stream_calls, [paths[:1] if shard else paths] * 2)
                self.assertEqual([t[0].name for t in streamer.files_to_tensors_metadata.values()], ["w0", "w1"])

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
            expected = "RuntimeError" if rank == 1 else "ValueError"
            self.assertEqual(exc_name, expected, f"Rank {rank} got {exc_name}: {exc_msg}")
            self.assertIn("simulated S3 header read error", exc_msg)
            if rank != 1:
                self.assertIn("rank 1", exc_msg)

    def _load_two_shards(self, scenario, *args):
        with tempfile.TemporaryDirectory() as directory:
            paths = [os.path.join(directory, f"shard-{i}.safetensors") for i in range(2)]
            for i, path in enumerate(paths):
                save_file({f"w{i}": torch.tensor([i + 1])}, path)
            return self._run_two_ranks(scenario, paths, *args)

    def test_auto_gloo_only_gathers_once_for_discovery(self):
        for rank, (loads, gathers, lost) in self._load_two_shards(_auto_gloo).items():
            with self.subTest(rank=rank):
                self.assertEqual(loads, [{"w0": 1, "w1": 2}] * 2)
                self.assertEqual(gathers, 1)
                self.assertFalse(lost)

    def test_one_rank_gather_failure_falls_back_on_both_ranks(self):
        for warm in (False, True):
            results = self._load_two_shards(_asymmetric_gather_failure, warm)
            for rank, (healthy, fallback, votes) in results.items():
                with self.subTest(rank=rank, warm=warm):
                    self.assertEqual(len(healthy), 2 if warm else 0)
                    for tensors, distributed, lost, held in healthy:
                        self.assertEqual(tensors, {"w0": 1, "w1": 2})
                        self.assertTrue(distributed)
                        self.assertFalse(lost)
                        self.assertTrue(held)
                    self.assertEqual(votes, 0)
                    for tensors, distributed, lost, held in fallback:
                        self.assertEqual(tensors, {"w0": 1, "w1": 2})
                        self.assertFalse(distributed)
                        self.assertTrue(lost)
                        self.assertFalse(held)


if __name__ == "__main__":
    unittest.main()
