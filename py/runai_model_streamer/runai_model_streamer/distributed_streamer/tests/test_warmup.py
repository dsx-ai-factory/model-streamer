# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from contextlib import ExitStack, contextmanager
from datetime import timedelta
import os
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist

from runai_model_streamer.distributed_streamer import distributed_streamer as dist_mod
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DistributedStreamer,
    _distributedStreamer,
)
from runai_model_streamer.file_streamer import FileChunks
from runai_model_streamer.safetensors_streamer.safetensors_streamer import SafetensorsStreamer


def _make_streamer():
    streamer = DistributedStreamer()
    streamer.params.my_global_rank = 1
    streamer.params.groups_by_ranks = [[0, 1]]
    streamer.params.broadcast_timeout = timedelta(seconds=30)
    return streamer


@contextmanager
def _device_dist_env(backend_config="cuda:nccl", *, device_type="cuda", current_ordinal=2,
                     mode="auto", can_measure=True, lost=False):
    fake_mod = MagicMock()
    fake_mod.is_available.return_value = can_measure
    fake_mod.current_device.return_value = current_ordinal

    def fake_resolve(device):
        parsed = torch.device(device)
        if parsed.type == device_type and parsed.index is None:
            return torch.device(device_type, fake_mod.current_device())
        return parsed

    with ExitStack() as stack:
        stack.enter_context(patch.object(dist_mod, "resolve_device", side_effect=fake_resolve))
        stack.enter_context(patch.dict(os.environ, {"RUNAI_STREAMER_DIST": mode}))
        stack.enter_context(patch.object(dist, "is_initialized", return_value=True))
        stack.enter_context(patch.object(dist, "get_world_size", return_value=2))
        stack.enter_context(patch.object(dist, "get_backend_config", return_value=backend_config))
        stack.enter_context(patch.object(dist_mod, "_distribution_is_lost", return_value=lost))
        stack.enter_context(patch.object(dist_mod, "can_measure_device_memory", return_value=can_measure))
        stack.enter_context(patch.object(dist_mod.torch, device_type, fake_mod, create=True))
        yield fake_mod


class TestWarmupLifecycle(unittest.TestCase):
    def test_warmup_result_is_consumed_by_set_is_distributed(self):
        streamer = _make_streamer()
        fake_group = object()
        calls = []

        def fake_reduce(device, group_params=None):
            calls.append((device, group_params))
            streamer.distributed_streamer.distribution_group = fake_group
            streamer.distributed_streamer.group_is_cached = False
            return 8 << 30

        with _device_dist_env("cuda:nccl", device_type="cuda", current_ordinal=3), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce):
            streamer.begin_warmup(True, "cuda:0")
            # Non-distributed header reads must not wait for or consume the warmup.
            streamer.set_is_distributed(False, "cpu")
            self.assertIsNotNone(streamer._warmup)

            streamer.set_is_distributed(True, "cuda:0")

        self.assertTrue(streamer.is_distributed)
        self.assertEqual(streamer.params.min_device_free_memory, 8 << 30)
        self.assertIsNone(streamer._warmup)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], "cuda:0")
        self.assertEqual(calls[0][1].distribution_backend, "nccl")

    def test_warmup_snapshots_group_params_against_concurrent_mutations(self):
        streamer = _make_streamer()
        started = threading.Event()
        proceed = threading.Event()
        seen_params = []

        def fake_create_group(params):
            started.set()
            proceed.wait(timeout=5)
            seen_params.append((
                params.my_global_rank,
                [list(r) for r in params.groups_by_ranks],
                params.broadcast_timeout,
                params.distribution_backend,
            ))
            grp = object()
            streamer.distributed_streamer.distribution_group = grp
            streamer.distributed_streamer.group_is_cached = False
            return grp

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                patch.object(streamer.distributed_streamer, "create_group", side_effect=fake_create_group), \
                patch.object(streamer, "get_device_free_memory", return_value=4 << 30), \
                patch.object(dist_mod.torch, "tensor", return_value=torch.tensor([4 << 30], dtype=torch.int64)), \
                patch.object(dist, "all_reduce"):
            streamer.begin_warmup(True, "cuda:0")
            self.assertTrue(started.wait(timeout=5))

            # Mutate every field on self.params while the warmup thread is running.
            streamer.params.my_global_rank = 99
            streamer.params.groups_by_ranks[0].append(99)
            streamer.params.groups_by_ranks = [[99]]
            streamer.params.broadcast_timeout = timedelta(seconds=999)
            streamer.params.distribution_backend = "gloo"

            proceed.set()
            streamer.set_is_distributed(True, "cuda:0")

        self.assertEqual(seen_params, [(1, [[0, 1]], timedelta(seconds=30), "nccl")])

    def test_bare_cuda_and_xpu_capture_calling_thread_current_device(self):
        for device_type, backend_cfg, ordinal in [
            ("cuda", "cuda:nccl", 3),
            ("xpu", "xpu:xccl", 2),
        ]:
            with self.subTest(device_type=device_type):
                streamer = _make_streamer()
                with _device_dist_env(backend_cfg, device_type=device_type, current_ordinal=ordinal) as fake_mod, \
                        patch.object(streamer, "get_min_device_free_memory", return_value=8 << 30):
                    streamer.begin_warmup(True, device_type)
                    streamer.set_is_distributed(True, device_type)

                fake_mod.current_device.assert_called()
                fake_mod.set_device.assert_called_once_with(torch.device(device_type, ordinal))

    def test_explicit_cuda_and_xpu_ordinals_set_exact_device(self):
        for device_type, device_str, backend_cfg, ordinal in [
            ("cuda", "cuda:2", "cuda:nccl", 2),
            ("xpu", "xpu:1", "xpu:xccl", 1),
        ]:
            with self.subTest(device=device_str):
                streamer = _make_streamer()
                with _device_dist_env(backend_cfg, device_type=device_type, current_ordinal=0) as fake_mod, \
                        patch.object(streamer, "get_min_device_free_memory", return_value=8 << 30):
                    streamer.begin_warmup(True, device_str)
                    streamer.set_is_distributed(True, device_str)

                fake_mod.current_device.assert_not_called()
                fake_mod.set_device.assert_called_once_with(torch.device(device_type, ordinal))

    def test_device_mismatch_destroys_warmup_group_and_recomputes(self):
        streamer = _make_streamer()
        groups = [object(), object()]
        calls = []

        def fake_reduce(device, group_params=None):
            grp = groups[len(calls)]
            calls.append(device)
            streamer.distributed_streamer.distribution_group = grp
            streamer.distributed_streamer.group_is_cached = False
            return (len(calls) + 7) << 30

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce), \
                patch.object(dist, "destroy_process_group") as destroy:
            streamer.begin_warmup(True, "cuda:0")
            streamer.set_is_distributed(True, "cuda:1")

        destroy.assert_called_once_with(group=groups[0])
        self.assertEqual(calls, ["cuda:0", "cuda:1"])
        self.assertIs(streamer.distributed_streamer.distribution_group, groups[1])
        self.assertEqual(streamer.params.min_device_free_memory, 9 << 30)

    def test_bare_device_whose_current_ordinal_changed_discards_warmup(self):
        streamer = _make_streamer()
        groups = [object(), object()]
        calls = []

        def fake_reduce(device, group_params=None):
            grp = groups[len(calls)]
            calls.append(device)
            streamer.distributed_streamer.distribution_group = grp
            streamer.distributed_streamer.group_is_cached = False
            return (len(calls) + 7) << 30

        with _device_dist_env("cuda:nccl", device_type="cuda", current_ordinal=2) as fake_mod, \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce), \
                patch.object(dist, "destroy_process_group") as destroy:
            streamer.begin_warmup(True, "cuda")
            fake_mod.current_device.return_value = 3
            streamer.set_is_distributed(True, "cuda")

        destroy.assert_called_once_with(group=groups[0])
        self.assertEqual(len(calls), 2)
        self.assertIs(streamer.distributed_streamer.distribution_group, groups[1])
        self.assertEqual(streamer.params.min_device_free_memory, 9 << 30)

    @contextmanager
    def _discovery_vote(self, peer_vote=1, fail=False):
        discovery = object()
        sent = []

        def fake_all_reduce(tensor, op=None, group=None):
            sent.append((int(tensor.item()), op, group))
            if fail:
                raise RuntimeError("vote failed")
            tensor.fill_(min(int(tensor.item()), peer_vote))

        with patch.dict(dist_mod._group_cache, {("discovery",): discovery}), \
                patch.object(dist_mod, "_caches_for_this_job"), \
                patch.object(dist, "all_reduce", side_effect=fake_all_reduce):
            yield discovery, sent

    def test_a_peer_whose_device_changed_makes_every_rank_rebuild(self):
        streamer = _make_streamer()
        groups = [object(), object()]
        calls = []

        def fake_reduce(device, group_params=None):
            grp = groups[len(calls)]
            calls.append(device)
            streamer.distributed_streamer.distribution_group = grp
            streamer.distributed_streamer.group_is_cached = False
            return (len(calls) + 7) << 30

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                self._discovery_vote(peer_vote=0) as (discovery, sent), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce), \
                patch.object(dist, "destroy_process_group") as destroy:
            streamer.begin_warmup(True, "cuda:0")
            streamer.set_is_distributed(True, "cuda:0")

        self.assertEqual(sent, [(1, dist.ReduceOp.MIN, discovery)])
        destroy.assert_called_once_with(group=groups[0])
        self.assertEqual(calls, ["cuda:0", "cuda:0"])
        self.assertIs(streamer.distributed_streamer.distribution_group, groups[1])
        self.assertEqual(streamer.params.min_device_free_memory, 9 << 30)

    def test_a_rank_whose_device_changed_votes_to_rebuild(self):
        streamer = _make_streamer()

        def fake_reduce(device, group_params=None):
            streamer.distributed_streamer.distribution_group = object()
            streamer.distributed_streamer.group_is_cached = False
            return 8 << 30

        with _device_dist_env("cuda:nccl", device_type="cuda", current_ordinal=2) as fake_mod, \
                self._discovery_vote() as (discovery, sent), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce), \
                patch.object(dist, "destroy_process_group"):
            streamer.begin_warmup(True, "cuda")
            fake_mod.current_device.return_value = 3
            streamer.set_is_distributed(True, "cuda")

        self.assertEqual(sent, [(0, dist.ReduceOp.MIN, discovery)])

    def test_every_rank_keeping_its_device_reuses_warmup_after_the_vote(self):
        streamer = _make_streamer()

        def fake_reduce(device, group_params=None):
            streamer.distributed_streamer.distribution_group = object()
            streamer.distributed_streamer.group_is_cached = False
            return 8 << 30

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                self._discovery_vote() as (discovery, sent), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce) as reduce, \
                patch.object(dist, "destroy_process_group") as destroy:
            streamer.begin_warmup(True, "cuda:0")
            streamer.set_is_distributed(True, "cuda:0")

        self.assertEqual(sent, [(1, dist.ReduceOp.MIN, discovery)])
        destroy.assert_not_called()
        self.assertEqual(reduce.call_count, 1)
        self.assertEqual(streamer.params.min_device_free_memory, 8 << 30)

    def test_a_failed_device_vote_falls_back_without_creating_a_group(self):
        streamer = _make_streamer()
        grp = object()
        lost = [False]

        def fake_reduce(device, group_params=None):
            streamer.distributed_streamer.distribution_group = grp
            streamer.distributed_streamer.group_is_cached = False
            return 8 << 30

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                self._discovery_vote(fail=True), \
                patch.object(dist_mod, "_distribution_is_lost", side_effect=lambda: lost[0]), \
                patch.object(dist_mod, "_lose_distribution", side_effect=lambda: lost.__setitem__(0, True)), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce) as reduce, \
                patch.object(dist, "destroy_process_group") as destroy:
            streamer.begin_warmup(True, "cuda:0")
            streamer.set_is_distributed(True, "cuda:0")

        self.assertTrue(lost[0])
        self.assertFalse(streamer.is_distributed)
        self.assertEqual(reduce.call_count, 1)
        destroy.assert_called_once_with(group=grp)

    def test_bare_and_explicit_spellings_of_one_device_reuse_warmup(self):
        for started, decided in [("cuda", "cuda:2"), ("cuda:2", "cuda")]:
            with self.subTest(started=started, decided=decided):
                streamer = _make_streamer()
                calls = []

                def fake_reduce(device, group_params=None):
                    calls.append(device)
                    streamer.distributed_streamer.distribution_group = object()
                    streamer.distributed_streamer.group_is_cached = False
                    return 8 << 30

                with _device_dist_env("cuda:nccl", device_type="cuda", current_ordinal=2), \
                        patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce), \
                        patch.object(dist, "destroy_process_group") as destroy:
                    streamer.begin_warmup(True, started)
                    streamer.set_is_distributed(True, decided)

                destroy.assert_not_called()
                self.assertEqual(calls, [started])
                self.assertEqual(streamer.params.min_device_free_memory, 8 << 30)

    def test_backend_mismatch_destroys_warmup_group_and_recomputes(self):
        streamer = _make_streamer()
        groups = [object(), object()]
        calls = []

        def fake_reduce(device, group_params=None):
            grp = groups[len(calls)]
            calls.append(device)
            streamer.distributed_streamer.distribution_group = grp
            streamer.distributed_streamer.group_is_cached = False
            return 8 << 30

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce), \
                patch.object(dist, "destroy_process_group") as destroy:
            streamer.begin_warmup(True, "cuda:0")
            # Wait for warmup to finish, then simulate a backend change before set_is_distributed.
            streamer._warmup.thread.join()
            streamer._warmup.backend = "xccl"
            streamer.set_is_distributed(True, "cuda:0")

        destroy.assert_called_once_with(group=groups[0])
        self.assertEqual(calls, ["cuda:0", "cuda:0"])
        self.assertIs(streamer.distributed_streamer.distribution_group, groups[1])

    def test_disabling_distribution_after_warmup_destroys_warmup_group(self):
        streamer = _make_streamer()
        grp = object()

        def fake_reduce(device, group_params=None):
            streamer.distributed_streamer.distribution_group = grp
            streamer.distributed_streamer.group_is_cached = False
            return 8 << 30

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce), \
                patch.object(dist, "destroy_process_group") as destroy:
            streamer.begin_warmup(True, "cuda:0")
            with patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "0"}):
                streamer.set_is_distributed(True, "cuda:0")

        self.assertFalse(streamer.is_distributed)
        self.assertIsNone(streamer.distributed_streamer.distribution_group)
        destroy.assert_called_once_with(group=grp)

    def test_warmup_error_with_lost_distribution_falls_back(self):
        streamer = _make_streamer()
        grp = object()
        lost = [False]

        def failing_reduce(device, group_params=None):
            streamer.distributed_streamer.distribution_group = grp
            streamer.distributed_streamer.group_is_cached = False
            lost[0] = True
            raise RuntimeError("nccl init failed")

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                patch.object(dist_mod, "_distribution_is_lost", side_effect=lambda: lost[0]), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=failing_reduce), \
                patch.object(dist, "destroy_process_group") as destroy:
            streamer.begin_warmup(True, "cuda:0")
            streamer.set_is_distributed(True, "cuda:0")

        self.assertFalse(streamer.is_distributed)
        self.assertIsNone(streamer.distributed_streamer.distribution_group)
        destroy.assert_called_once_with(group=grp)

    def test_warmup_error_without_lost_distribution_reraises(self):
        streamer = _make_streamer()

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=RuntimeError("bad memory")):
            streamer.begin_warmup(True, "cuda:0")
            with self.assertRaisesRegex(RuntimeError, "bad memory"):
                streamer.set_is_distributed(True, "cuda:0")

    def test_exit_joins_and_destroys_unconsumed_warmup_group(self):
        streamer = _make_streamer()
        grp = object()

        def fake_reduce(device, group_params=None):
            streamer.distributed_streamer.distribution_group = grp
            streamer.distributed_streamer.group_is_cached = False
            return 8 << 30

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce), \
                patch.object(dist, "destroy_process_group") as destroy, \
                patch.object(streamer.file_streamer, "__exit__"):
            streamer.begin_warmup(True, "cuda:0")
            streamer.__exit__(None, None, None)

        self.assertIsNone(streamer._warmup)
        self.assertIsNone(streamer.distributed_streamer.distribution_group)
        destroy.assert_called_once_with(group=grp)

    def test_exit_tears_down_streamers_when_releasing_warmup_group_fails(self):
        streamer = _make_streamer()

        def fake_reduce(device, group_params=None):
            streamer.distributed_streamer.distribution_group = object()
            streamer.distributed_streamer.group_is_cached = False
            return 8 << 30

        with _device_dist_env("cuda:nccl", device_type="cuda"), \
                patch.object(streamer, "get_min_device_free_memory", side_effect=fake_reduce), \
                patch.object(dist, "destroy_process_group", side_effect=RuntimeError("destroy failed")), \
                patch.object(streamer.distributed_streamer, "__exit__") as dist_exit, \
                patch.object(streamer.file_streamer, "__exit__") as file_exit:
            streamer.begin_warmup(True, "cuda:0")
            with self.assertRaisesRegex(RuntimeError, "destroy failed"):
                streamer.__exit__(None, None, None)

        self.assertIsNone(streamer._warmup)
        dist_exit.assert_called_once_with(None, None, None)
        file_exit.assert_called_once_with(None, None, None)

    def test_request_warmup_skipped_for_undiscovered_plain_stream(self):
        """A sharded header read calls stream_files(is_distributed=False, discover_ranks=False) so
        warmup must not start before the discovery-group header exchange and barrier complete."""
        streamer = _make_streamer()
        streamer.file_streamer = MagicMock()
        streamer.file_streamer.requests_iterator = None
        requests = [FileChunks.contiguous(0, "a.safetensors", 0, [8])]

        with patch.object(streamer, "begin_warmup") as begin:
            streamer.request_warmup(True, "cuda:0")
            streamer.stream_files(requests, None, "cpu", is_distributed=False, discover_ranks=False)

        begin.assert_not_called()
        self.assertIsNone(streamer._warmup_request)

    def test_request_warmup_starts_after_discovery_stream(self):
        streamer = _make_streamer()
        streamer.file_streamer = MagicMock()
        streamer.file_streamer.requests_iterator = None
        requests = [FileChunks.contiguous(0, "a.safetensors", 0, [8])]

        with patch.object(streamer.params, "set_params"), \
                patch.object(streamer, "begin_warmup") as begin:
            streamer.request_warmup(True, "cuda:0")
            streamer.stream_files(requests, None, "cpu", is_distributed=False, discover_ranks=True)

        begin.assert_called_once_with(True, "cuda:0")
        self.assertIsNone(streamer._warmup_request)

    def test_safetensors_streamer_tolerates_mock_file_streamer_without_request_warmup(self):
        streamer = SafetensorsStreamer()
        stub_fs = SimpleNamespace(
            stream_files=MagicMock(),
            ring_info=lambda: None,
        )
        streamer.file_streamer = stub_fs
        fake_meta = SimpleNamespace(
            name="w",
            offsets=SimpleNamespace(start=0, end=16),
            get_bytesize=lambda: 16,
        )

        with patch(
            "runai_model_streamer.safetensors_streamer.safetensors_pytorch.prepare_request",
            return_value=[(16, [fake_meta], [16])],
        ):
            streamer.stream_files(["a.safetensors"], device="cpu", is_distributed=True)

        stub_fs.stream_files.assert_called_once()


if __name__ == "__main__":
    unittest.main()
