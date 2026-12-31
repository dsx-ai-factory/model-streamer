# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for background distribution-group build overlapping reads."""

import contextlib
import os
import threading
import unittest
from unittest.mock import MagicMock, call, patch

import torch

from runai_model_streamer.distributed_streamer import distributed_streamer as module
from runai_model_streamer.distributed_streamer.distribution_source import Filled, SlotRange
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DistributedStreamer,
    GroupLost,
    _GroupBuilder,
    _distributedStreamer,
    _distributedStreamerParams,
    dist_device_bytes_required,
)
from runai_model_streamer.file_streamer.requests_iterator import FileChunks

MIN_BYTESIZE_ENV = "RUNAI_STREAMER_DIST_BUFFER_MIN_BYTESIZE"
# set_is_distributed runs here without a request, which leaves the metadata height at one row.
EMPTY_REQUEST_ROWS = 1


class TestDistributionMembers(unittest.TestCase):
    """The members the group will have, known before it exists."""

    @staticmethod
    def params(my_rank, groups):
        params = _distributedStreamerParams()
        params.my_global_rank = my_rank
        params.groups_by_ranks = groups
        return params

    @patch.dict(os.environ, {}, clear=True)
    def test_per_node_they_are_this_nodes_ranks_ascending(self):
        self.assertEqual(self.params(5, [[0, 1, 2], [7, 5, 6]]).distribution_members(), [5, 6, 7])

    @patch.dict(os.environ, {"RUNAI_STREAMER_DIST_GLOBAL": "1"}, clear=True)
    def test_global_distribution_takes_every_rank(self):
        with patch("torch.distributed.get_world_size", return_value=4):
            self.assertEqual(self.params(2, [[0, 1], [2, 3]]).distribution_members(), [0, 1, 2, 3])

    @patch.dict(os.environ, {}, clear=True)
    def test_a_rank_in_no_discovered_group_raises(self):
        with self.assertRaises(RuntimeError):
            self.params(9, [[0, 1]]).distribution_members()


class Job:
    """A fake job seen from my_rank, whose readings arrive through the discovery group."""

    def __init__(self, free_by_rank, my_rank, groups_by_ranks):
        self.free_by_rank = list(free_by_rank)
        self.my_rank = my_rank
        self.groups_by_ranks = groups_by_ranks
        self.discovery = MagicMock(name="discovery_group")
        self.events = MagicMock()

    def streamer(self, max_chunk=4096):
        streamer = DistributedStreamer()
        streamer.params.max_chunk = max_chunk
        streamer.params.my_global_rank = self.my_rank
        streamer.params.groups_by_ranks = self.groups_by_ranks
        streamer.distributed_streamer.create_group = self.events.create_group
        streamer.distributed_streamer.release_group = self.events.release_group
        streamer.distributed_streamer.abandon_builder = self.events.abandon_builder
        return streamer

    @contextlib.contextmanager
    def patched(self, own_reading=None):
        def all_gather(readings, mine, group=None):
            self.events.all_gather(group, mine.device.type)
            for rank, reading in enumerate(readings):
                reading.fill_(int(mine.item()) if rank == self.my_rank else self.free_by_rank[rank])

        if own_reading is None:
            own = patch.object(DistributedStreamer, "get_device_free_memory",
                               return_value=self.free_by_rank[self.my_rank])
        else:
            own = patch.object(DistributedStreamer, "get_device_free_memory", side_effect=own_reading)
        with patch.dict(os.environ, {"RUNAI_STREAMER_DIST_GLOBAL": "0"}), \
                patch.object(module, "can_measure_device_memory", return_value=True), \
                patch.object(module, "_group_cache", {("discovery",): self.discovery}), \
                patch.object(module, "_caches_for_this_job", return_value=None), \
                patch.object(module, "_distribution_is_lost", return_value=False), \
                patch("torch.distributed.is_initialized", return_value=True), \
                patch("torch.distributed.get_world_size", return_value=len(self.free_by_rank)), \
                patch("torch.distributed.get_backend_config", return_value="cuda:nccl"), \
                patch("torch.distributed.all_gather", side_effect=all_gather), \
                patch("torch.distributed.all_reduce",
                      side_effect=AssertionError("a collective on the distribution group")), \
                own:
            yield


class TestFreeMemoryBeforeTheGroup(unittest.TestCase):
    def test_it_is_the_smallest_reading_in_this_ranks_group(self):
        job = Job([50, 40, 90, 70], my_rank=2, groups_by_ranks=[[0, 1], [2, 3]])
        with job.patched():
            self.assertEqual(job.streamer().agree_free_memory_before_the_group("cuda:2"), 70)

    def test_a_failed_gather_loses_distribution(self):
        job = Job([50, 40], my_rank=0, groups_by_ranks=[[0, 1]])
        with job.patched(), \
                patch("torch.distributed.all_gather", side_effect=RuntimeError("peer gone")), \
                patch.object(module, "_lose_distribution") as lose:
            with self.assertRaises(RuntimeError):
                job.streamer().agree_free_memory_before_the_group("cuda:0")
        lose.assert_called_once_with()


class TestTheDecisionLeavesTheGroupToTheBuilder(unittest.TestCase):
    """Every rank's builder creates every node's group, so the decision creates none."""

    def setUp(self):
        patcher = patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "1", MIN_BYTESIZE_ENV: "0"})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.required = dist_device_bytes_required(4096, EMPTY_REQUEST_ROWS)

    def decide(self, free_by_rank, my_rank=0, groups_by_ranks=None):
        job = Job(free_by_rank, my_rank, groups_by_ranks or [list(range(len(free_by_rank)))])
        streamer = job.streamer()
        streamer.distributed_streamer.builder = MagicMock()
        with job.patched():
            streamer.set_is_distributed(True, "cuda:1")
        return streamer, job

    def test_enough_memory_distributes_and_creates_no_group(self):
        streamer, job = self.decide([self.required + 5, self.required])
        self.assertTrue(streamer.is_distributed)
        self.assertEqual(streamer.params.min_device_free_memory, self.required)
        self.assertEqual(streamer.params.distribution_backend, "nccl")
        job.events.create_group.assert_not_called()

    def test_a_lost_vote_falls_back_and_gives_up_the_build(self):
        job = Job([50, 40], my_rank=0, groups_by_ranks=[[0, 1]])
        streamer = job.streamer()
        streamer.distributed_streamer.builder = MagicMock()
        lost = []
        with job.patched(), \
                patch("torch.distributed.all_gather", side_effect=RuntimeError("peer gone")), \
                patch.object(module, "_lose_distribution", side_effect=lambda: lost.append(True)), \
                patch.object(module, "_distribution_is_lost", side_effect=lambda: bool(lost)):
            streamer.set_is_distributed(True, "cuda:1")
        self.assertFalse(streamer.is_distributed)
        job.events.create_group.assert_not_called()
        job.events.abandon_builder.assert_called_once_with()

    def test_second_load_after_low_memory_fallback_uses_same_memory_check_path_on_every_node(self):
        """After one node falls back for low memory and keeps its builder while another adopts its
        group, a second load in the same context must still run the discovery gather on both."""
        nodes = [[0, 1], [2, 3]]
        first_free = [self.required + 10, self.required + 10, self.required + 10, self.required - 1]
        second_free = [self.required + 10] * 4

        job0 = Job(first_free, my_rank=0, groups_by_ranks=nodes)
        job1 = Job(first_free, my_rank=2, groups_by_ranks=nodes)
        node0 = job0.streamer()
        node1 = job1.streamer()
        node0.distributed_streamer.builder = MagicMock(name="builder0")
        node1.distributed_streamer.builder = MagicMock(name="builder1")

        # Load 1: node 0 distributes and adopts its group; node 1 falls back and keeps its builder.
        with job0.patched():
            node0.set_is_distributed(True, "cuda:0")
        with job1.patched():
            node1.set_is_distributed(True, "cuda:0")
        self.assertTrue(node0.is_distributed)
        self.assertFalse(node1.is_distributed)

        node0.distributed_streamer.builder = None
        node0.distributed_streamer.distribution_group = MagicMock(name="held_group")
        node0.distributed_streamer.group_job = None

        # Load 2 in the same context: Job.patched() asserts all_reduce is never called.
        job0.free_by_rank = list(second_free)
        job1.free_by_rank = list(second_free)
        with job0.patched():
            node0.set_is_distributed(True, "cuda:0")
        with job1.patched():
            node1.set_is_distributed(True, "cuda:0")

        self.assertTrue(node0.is_distributed)
        self.assertTrue(node1.is_distributed)
        self.assertEqual(job0.events.all_gather.call_count, 2)
        self.assertEqual(job1.events.all_gather.call_count, 2)
        job0.events.create_group.assert_not_called()
        job1.events.create_group.assert_not_called()


    def test_a_rank_whose_builder_did_not_start_still_agrees_over_the_discovery_group(self):
        """Its peers did start theirs, so a reduction on the distribution group would strand them all."""
        job = Job([self.required + 5, self.required], my_rank=0, groups_by_ranks=[[0, 1]])
        streamer = job.streamer()
        with job.patched():
            streamer.set_is_distributed(True, "cuda:0")
        self.assertTrue(streamer.is_distributed)
        job.events.all_gather.assert_called_once_with(job.discovery, "cpu")
        job.events.create_group.assert_not_called()

    def test_a_loss_while_deciding_falls_back_without_creating_a_group(self):
        """A build can fail between the check for a loss and the vote, taking the discovery group with it."""
        job = Job([self.required, self.required], my_rank=0, groups_by_ranks=[[0, 1]])
        streamer = job.streamer()
        lost = []

        def fail_now(device):
            lost.append(True)
            module._group_cache.pop(("discovery",))
            return True

        with job.patched(), \
                patch.object(module, "can_measure_device_memory", side_effect=fail_now), \
                patch.object(module, "_distribution_is_lost", side_effect=lambda: bool(lost)):
            streamer.set_is_distributed(True, "cuda:0")
        self.assertFalse(streamer.is_distributed)
        job.events.all_gather.assert_not_called()
        job.events.create_group.assert_not_called()


class TestJoinGroup(unittest.TestCase):
    def streamer(self):
        streamer = _distributedStreamer(MagicMock())
        streamer.group_size, streamer.rank = 2, 1
        streamer.reading_from_storage = True
        self.events = MagicMock()
        return streamer

    @contextlib.contextmanager
    def patched(self, group_rank=1):
        def create_group(streamer, params):
            self.events.create_group()
            streamer.distribution_group = MagicMock(name="created")

        fake_dist = MagicMock()
        fake_dist.get_rank.side_effect = lambda group=None: 1 if group is None else group_rank
        fake_dist.get_world_size.return_value = 2
        with patch.object(module, "dist", fake_dist), \
                patch.object(_distributedStreamer, "create_group", create_group), \
                patch.object(_distributedStreamer, "check_the_group_agreed",
                             lambda streamer: self.events.agree()):
            yield

    def test_a_group_that_places_this_rank_elsewhere_is_refused_after_the_reads_drain(self):
        streamer = self.streamer()
        with self.patched(group_rank=0), self.assertRaises(RuntimeError):
            streamer.join_group(_distributedStreamerParams())
        streamer.file_streamer.drain_live_submissions.assert_called_once_with()
        self.assertEqual([name for name, _, _ in self.events.mock_calls], ["create_group"])

    def test_a_group_that_matches_the_plan_has_its_slot_size_agreed(self):
        streamer = self.streamer()
        with self.patched():
            streamer.join_group(_distributedStreamerParams())
        self.assertEqual([name for name, _, _ in self.events.mock_calls], ["create_group", "agree"])
        streamer.file_streamer.drain_live_submissions.assert_not_called()
        self.assertFalse(streamer.is_error)

    def test_a_failed_join_marks_the_stream_failed(self):
        streamer = self.streamer()
        streamer.builder = MagicMock()
        streamer.builder.adopt.side_effect = RuntimeError("timed out")
        with self.patched(), self.assertRaises(RuntimeError):
            streamer.join_group(_distributedStreamerParams())
        streamer.file_streamer.drain_live_submissions.assert_called_once_with()
        self.assertTrue(streamer.is_error, "the exit must not run a barrier on this group")
        self.assertFalse(streamer.reading_from_storage)

    def test_the_read_is_settled_before_the_drain_and_its_failure_does_not_hide_join_failure(self):
        streamer = _distributedStreamer(MagicMock())
        calls = []
        streamer.file_streamer.drain_live_submissions.side_effect = lambda: calls.append("drain")
        builder = MagicMock()
        builder.adopt.side_effect = RuntimeError("the build failed")
        streamer.builder = builder

        def settle():
            calls.append("settle")
            raise OSError("the read failed")

        with self.assertRaisesRegex(RuntimeError, "build failed"):
            streamer.join_group(_distributedStreamerParams(), settle)
        self.assertEqual(calls, ["settle", "drain"])


def builder_params(backend):
    params = _distributedStreamerParams()
    params.distribution_backend = backend
    return params


class TestTheGroupBuilder(unittest.TestCase):
    def setUp(self):
        self.events = []
        self.threads = []
        self.group = MagicMock(name="distribution_group")
        for name, value in (("_group_cache", {}), ("_abandoned_builds", []),
                            ("_distribution_lost_for_job", object()),
                            ("_caches_for_this_job", lambda: "job")):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def create_group(self, hold=None):
        test = self

        def create_group(streamer, params):
            test.threads.append(threading.current_thread())
            if hold is not None:
                hold.wait(10)
            test.events.append("create_group")
            streamer.distribution_group = test.group
            streamer.group_is_cached = params.distribution_backend == "gloo"
            streamer.group_job = "job"
            return test.group
        return create_group

    def all_reduce(self, tensor, group=None):
        self.events.append(("all_reduce", group))

    @contextlib.contextmanager
    def patched(self, hold=None, all_reduce=None):
        with patch.object(_distributedStreamer, "create_group", self.create_group(hold)), \
                patch.object(module.dist, "all_reduce", side_effect=all_reduce or self.all_reduce):
            yield

    def test_it_builds_on_a_thread_of_its_own_then_builds_the_communicator(self):
        target = _distributedStreamer(MagicMock())
        with self.patched():
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            builder.adopt(target)
        self.assertEqual(self.events, ["create_group", ("all_reduce", self.group)])
        self.assertIsNot(self.threads[0], threading.current_thread())
        self.assertIs(target.distribution_group, self.group)
        self.assertEqual(target.group_job, "job")
        self.assertIsNone(builder._streamer.distribution_group, "the group has one holder")

    def test_a_gloo_build_runs_no_warm_up(self):
        target = _distributedStreamer(MagicMock())
        with self.patched():
            builder = _GroupBuilder(builder_params("gloo"), torch.device("cpu"))
            builder.adopt(target)
        self.assertEqual(self.events, ["create_group"])
        self.assertEqual(builder.backend, "gloo")
        self.assertIs(target.distribution_group, self.group)

    def test_adopt_hands_over_the_group_marks_distribution_lost_and_raises_warmup_error(self):
        target = _distributedStreamer(MagicMock())
        with self.patched(all_reduce=RuntimeError("the first collective timed out")), \
                patch.object(module, "_lose_distribution") as lose:
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                builder.adopt(target)
        lose.assert_called_once_with("job")
        self.assertRegex(str(builder.failure()), "timed out")
        self.assertIs(target.distribution_group, self.group, "the exit poisons and releases it")

    def test_abandoning_an_uncached_device_build_destroys_it_on_the_caller_thread(self):
        hold = threading.Event()
        with self.patched(hold=hold), \
                patch("torch.distributed.destroy_process_group") as destroy:
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            builder.abandon()
            self.assertFalse(builder.done())
            self.assertEqual(module._abandoned_builds, [builder], "the next load waits for it")
            hold.set()
            builder.wait()
            destroy.assert_not_called()
            self.assertNotIn(("retired",), module._group_cache)
            self.assertIs(builder._streamer.distribution_group, self.group)

            module._wait_for_abandoned_builds()
            destroy.assert_called_once_with(group=self.group)
        self.assertEqual(module._abandoned_builds, [])
        self.assertIsNone(builder._streamer.distribution_group)
        self.assertIsNone(builder.failure())

    def test_abandoning_a_cached_gloo_build_retires_without_destroying(self):
        hold = threading.Event()
        module._group_cache[("local",)] = self.group
        with self.patched(hold=hold), \
                patch("torch.distributed.destroy_process_group") as destroy:
            builder = _GroupBuilder(builder_params("gloo"), torch.device("cpu"))
            builder.abandon()
            hold.set()
            builder.wait()
            module._wait_for_abandoned_builds()
        destroy.assert_not_called()
        self.assertNotIn(("local",), module._group_cache)
        self.assertIn(self.group, module._group_cache[("retired",)])
        self.assertIsNone(builder._streamer.distribution_group)

    def test_abandoned_device_group_is_destroyed_even_when_warmup_failed_and_distribution_is_lost(self):
        hold = threading.Event()
        with self.patched(hold=hold, all_reduce=RuntimeError("warmup timed out")), \
                patch("torch.distributed.destroy_process_group") as destroy, \
                patch.object(module, "_distribution_is_lost", return_value=True):
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            builder.abandon()
            hold.set()
            builder.wait()
            destroy.assert_not_called()

            module._wait_for_abandoned_builds()
            destroy.assert_called_once_with(group=self.group)
        self.assertEqual(module._abandoned_builds, [])
        self.assertIsNone(builder._streamer.distribution_group)

    def test_abandoned_device_group_finishing_after_lost_early_return_is_destroyed_later(self):
        hold = threading.Event()
        with self.patched(hold=hold), \
                patch("torch.distributed.destroy_process_group") as destroy, \
                patch.object(module, "_distribution_is_lost", return_value=True):
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            builder.abandon()
            module._wait_for_abandoned_builds()
            self.assertEqual(module._abandoned_builds, [builder])
            destroy.assert_not_called()

            hold.set()
            builder.wait()
            _distributedStreamer(MagicMock()).__exit__(None, None, None)
            destroy.assert_called_once_with(group=self.group)
        self.assertEqual(module._abandoned_builds, [])

    def test_abandoned_device_group_from_dead_job_is_retired_not_destroyed(self):
        hold = threading.Event()
        with self.patched(hold=hold), \
                patch("torch.distributed.destroy_process_group") as destroy:
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            builder.abandon()
            hold.set()
            builder.wait()
            with patch.object(module, "_caches_for_this_job", return_value="next_job"):
                module._wait_for_abandoned_builds()
        destroy.assert_not_called()
        self.assertIn(self.group, module._group_cache[("retired",)])
        self.assertIsNone(builder._streamer.distribution_group)


class TestABuildThatOutlivesItsJob(unittest.TestCase):
    """The default process group is replaced while a build is blocked in a collective of the old one."""

    KEY = ("local", ((0, 1), (2, 3)), module.DEFAULT_BROADCAST_TIMEOUT)

    # One for each place a build can lose distribution from: the collective that fails, by backend.
    FAILURES = (("warm-up", "nccl", "all_reduce"), ("uncached creation", "nccl", "new_group"),
                ("cache vote", "gloo", "all_reduce"), ("cached creation", "gloo", "new_group"))

    def setUp(self):
        self.old_job, self.new_job = object(), object()
        self.old_discovery, self.new_discovery = MagicMock(name="old"), MagicMock(name="new")
        self.blocked, self.resume = threading.Event(), threading.Event()
        self.addCleanup(self.resume.set)

        for patcher in (patch.object(module, "dist"),
                        patch.object(module, "_group_cache", {}),
                        patch.object(module, "_topology_cache", None),
                        patch.object(module, "_cache_job", None),
                        patch.object(module, "_abandoned_builds", []),
                        patch.object(module, "_distribution_lost_for_job", object()),
                        patch.dict(os.environ, {"RUNAI_STREAMER_DIST_GLOBAL": "0"})):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.start_over()

    def start_over(self):
        """The old job, discovered and healthy, with no build running."""
        self.blocked.clear()
        self.resume.clear()
        self.dist = module.dist = MagicMock(name="dist")
        self.dist.is_initialized.return_value = True
        self.dist.get_world_size.return_value = 4
        self.dist.group.WORLD = module._cache_job = self.old_job
        self.dist.new_group.side_effect = lambda **kwargs: MagicMock(name="group")
        module._group_cache.clear()
        module._group_cache[("discovery",)] = self.old_discovery
        module._topology_cache = "old topology"
        module._distribution_lost_for_job = object()

    def block(self, result):
        """A collective that waits for resume, then raises or returns result."""
        def collective(*args, **kwargs):
            self.blocked.set()
            self.resume.wait(10)
            if isinstance(result, Exception):
                raise result
            return result
        return collective

    def build(self, backend, groups_by_ranks=((0, 1), (2, 3))):
        params = builder_params(backend)
        params.groups_by_ranks = [list(ranks) for ranks in groups_by_ranks]
        builder = _GroupBuilder(params, torch.device("cpu"))
        self.addCleanup(builder.wait)
        self.addCleanup(self.resume.set)
        self.assertTrue(self.blocked.wait(10))
        return builder

    def change_job(self):
        self.dist.group.WORLD = self.new_job
        module._caches_for_this_job()
        module._group_cache[("discovery",)] = self.new_discovery
        module._topology_cache = "new topology"

    def finish(self, builder):
        self.resume.set()
        builder.wait()

    def test_its_failure_leaves_the_new_job_distributing(self):
        for name, backend, collective in self.FAILURES:
            with self.subTest(name):
                self.start_over()
                getattr(self.dist, collective).side_effect = self.block(RuntimeError("timed out"))
                builder = self.build(backend)
                self.change_job()
                self.finish(builder)

                self.assertRegex(str(builder.failure()), "timed out")
                self.assertFalse(module._distribution_is_lost())
                self.assertIs(module._group_cache[("discovery",)], self.new_discovery)
                self.assertEqual(module._topology_cache, "new topology")

    def test_a_failure_within_the_job_loses_its_distribution(self):
        for name, backend, collective in self.FAILURES:
            with self.subTest(name):
                self.start_over()
                getattr(self.dist, collective).side_effect = self.block(RuntimeError("timed out"))
                builder = self.build(backend)
                self.finish(builder)

                self.assertRegex(str(builder.failure()), "timed out")
                self.assertTrue(module._distribution_is_lost())
                self.assertNotIn(("discovery",), module._group_cache)
                self.assertIn(self.old_discovery, module._group_cache[("retired",)])
                self.assertIsNone(module._topology_cache)

    def assert_stopped_and_new_job_untouched(self, builder, retired):
        self.assertIsInstance(builder.failure(), module._JobChanged)
        self.assertIsNone(builder._streamer.distribution_group)
        self.assertIn(retired, module._group_cache[("retired",)])
        self.assertEqual(set(module._group_cache), {("discovery",), ("retired",)})
        self.assertIs(module._group_cache[("discovery",)], self.new_discovery)
        self.assertFalse(module._distribution_is_lost())

    def test_it_creates_no_further_group_and_caches_none(self):
        for backend in ("nccl", "gloo"):
            with self.subTest(backend):
                self.start_over()
                first = MagicMock(name="first_group")
                self.dist.new_group.side_effect = self.block(first)
                builder = self.build(backend)
                self.change_job()
                self.finish(builder)

                self.assertEqual(self.dist.new_group.call_count, 1, "the second node's group")
                self.assert_stopped_and_new_job_untouched(builder, [first])

    def test_the_last_group_is_neither_cached_nor_warmed_up(self):
        for backend in ("nccl", "gloo"):
            with self.subTest(backend):
                self.start_over()
                only = MagicMock(name="only_group")
                self.dist.new_group.side_effect = self.block(only)
                builder = self.build(backend, groups_by_ranks=[(0, 1)])
                votes = self.dist.all_reduce.call_count
                self.change_job()
                self.finish(builder)

                self.assertEqual(self.dist.all_reduce.call_count, votes)
                self.assert_stopped_and_new_job_untouched(builder, [only])

    def test_a_vote_that_ends_in_the_new_job_neither_takes_nor_retires_its_groups(self):
        self.dist.all_reduce.side_effect = self.block(None)
        builder = self.build("gloo")
        self.change_job()
        groups = module._group_cache[self.KEY] = [MagicMock(name="new_job_group")]
        self.finish(builder)

        self.assertIsInstance(builder.failure(), module._JobChanged)
        self.assertIs(module._group_cache[self.KEY], groups)
        self.dist.new_group.assert_not_called()

    def test_it_stops_before_any_load_has_seen_the_new_job_and_leaves_the_caches_to_that_load(self):
        self.dist.new_group.side_effect = self.block(MagicMock(name="first_group"))
        builder = self.build("nccl")
        self.dist.group.WORLD = self.new_job
        self.finish(builder)

        self.assertEqual(self.dist.new_group.call_count, 1)
        self.assertIs(module._cache_job, self.old_job, "only a caller's thread switches the caches")
        self.assertFalse(module._distribution_is_lost())

    def test_a_build_that_starts_after_the_job_changed_does_not_switch_the_caches_either(self):
        for backend in ("nccl", "gloo"):
            with self.subTest(backend):
                self.start_over()
                streamer = _distributedStreamer(None)
                streamer.build_job = self.old_job
                params = builder_params(backend)
                params.groups_by_ranks = [[0, 1]]
                self.dist.group.WORLD = self.new_job
                with self.assertRaises(module._JobChanged):
                    streamer.create_group(params)
                self.dist.new_group.assert_not_called()
                self.assertIs(module._cache_job, self.old_job)


class TestTheExitTakesTheBuild(unittest.TestCase):
    def test_a_clean_exit_takes_the_group_and_meets_the_peers(self):
        streamer = _distributedStreamer(MagicMock())
        builder = streamer.builder = MagicMock()
        builder.adopt.side_effect = lambda target: setattr(target, "distribution_group", "built")
        with patch("torch.distributed.barrier") as barrier, \
                patch.object(_distributedStreamer, "release_group") as release:
            streamer.__exit__(None, None, None)
        builder.adopt.assert_called_once_with(streamer)
        barrier.assert_called_once_with(group="built")
        release.assert_called_once_with(poisoned=False)

    def test_a_failed_build_is_released_without_a_barrier(self):
        streamer = _distributedStreamer(MagicMock())
        builder = streamer.builder = MagicMock()

        def adopt(target):
            target.distribution_group = "built"
            raise RuntimeError("the first collective timed out")

        builder.adopt.side_effect = adopt
        with patch("torch.distributed.barrier") as barrier, \
                patch.object(_distributedStreamer, "release_group") as release:
            streamer.__exit__(None, None, None)
        barrier.assert_not_called()
        release.assert_called_once_with(poisoned=True)

    def test_a_failing_exit_does_not_wait_for_a_build_in_progress(self):
        streamer = _distributedStreamer(MagicMock())
        builder = streamer.builder = MagicMock()
        builder.done.return_value = False
        streamer.__exit__(RuntimeError, RuntimeError("load failed"), None)
        builder.abandon.assert_called_once_with()
        builder.adopt.assert_not_called()


class TestTheNextLoadWaitsForAnAbandonedBuild(unittest.TestCase):
    """The next load waits for any abandoned group build before running its first collective."""

    def setUp(self):
        self.events = []
        self.hold = threading.Event()

        def create_group(streamer, params):
            self.hold.wait(10)
            self.events.append("the abandoned build created its group")
            streamer.distribution_group = MagicMock(name="abandoned_group")
            return streamer.distribution_group

        for target, name, value in ((module, "_group_cache", {}), (module, "_abandoned_builds", []),
                                    (_distributedStreamer, "create_group", create_group),
                                    (_distributedStreamerParams, "discover_local_ranks",
                                     lambda params: self.events.append("the next load discovered its ranks"))):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def abandoned_build(self):
        build = _GroupBuilder(builder_params("gloo"), torch.device("cpu"))
        build.abandon()
        # Cleanups run last first: the hold is let go before the build is waited for.
        self.addCleanup(build.wait)
        self.addCleanup(self.hold.set)
        return build

    def assert_waits_for_the_build(self, load):
        build = self.abandoned_build()
        loading = threading.Thread(target=load)
        loading.start()
        loading.join(0.2)
        self.assertTrue(loading.is_alive(), "the next load waits for the build")
        self.hold.set()
        loading.join(10)
        self.assertFalse(loading.is_alive())
        self.assertTrue(build.done())
        self.assertEqual(module._abandoned_builds, [])

    def test_the_next_load_discovers_its_ranks_once_the_build_has_ended(self):
        self.assert_waits_for_the_build(lambda: _distributedStreamerParams().set_layout(True))
        self.assertEqual(self.events, ["the abandoned build created its group",
                                       "the next load discovered its ranks"])

    def test_once_distribution_is_lost_nothing_waits(self):
        build = self.abandoned_build()
        with patch.object(module, "_distribution_is_lost", return_value=True):
            _distributedStreamerParams().set_layout(True)
        self.assertFalse(build.done())
        self.assertEqual(module._abandoned_builds, [build], "a new job still waits for it")
        self.assertEqual(self.events, ["the next load discovered its ranks"])

    def test_a_build_of_an_earlier_job_is_not_waited_for_but_reaped_once_it_ends(self):
        build = self.abandoned_build()
        with patch.object(module, "_caches_for_this_job", return_value=object()):
            _distributedStreamerParams().set_layout(True)
            self.assertFalse(build.done())
            self.assertEqual(module._abandoned_builds, [build])
            self.assertEqual(self.events, ["the next load discovered its ranks"])
            self.hold.set()
            build.wait()
            module._reap_abandoned_builds()
        self.assertEqual(module._abandoned_builds, [])


class TestStartGroup(unittest.TestCase):
    def setUp(self):
        self.streamer = DistributedStreamer()
        self.streamer.params.set_layout = MagicMock()
        self.streamer.params.my_global_rank = 3
        self.streamer.params.groups_by_ranks = [[2, 3]]
        self.streamer._distribution_backend = MagicMock(return_value="nccl")
        self.job = "job-1"

        def build(params, device):
            builder = MagicMock(name="builder")
            builder.job = self.job
            return builder

        for name, value in (("_GroupBuilder", MagicMock(side_effect=build)),
                            ("resolve_device", MagicMock(return_value="cuda:3")),
                            ("_caches_for_this_job", lambda: self.job)):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_it_starts_once_with_a_copy_of_the_params_that_names_the_backend(self):
        self.streamer.start_group("cuda")
        self.streamer.start_group("cuda")

        module._GroupBuilder.assert_called_once()
        params, device = module._GroupBuilder.call_args.args
        self.assertIsNot(params, self.streamer.params)
        self.assertEqual((params.distribution_backend, params.my_global_rank, params.groups_by_ranks),
                         ("nccl", 3, [[2, 3]]))
        self.assertEqual(device, "cuda:3")
        self.streamer.params.set_layout.assert_called_once_with(True)
        self.streamer.distributed_streamer.builder.abandon.assert_not_called()

        self.streamer.distributed_streamer.builder = None
        with patch.object(_distributedStreamer, "holds_group", return_value=True):
            self.streamer.start_group("cuda")
        module._GroupBuilder.assert_called_once()

    def test_it_does_not_repeat_a_discovery_the_caller_has_just_run(self):
        self.streamer.start_group("cuda", layout_is_set=True)
        self.streamer.params.set_layout.assert_not_called()
        module._GroupBuilder.assert_called_once()

    def test_a_pending_builder_from_an_earlier_job_is_abandoned_and_rebuilt_for_this_job(self):
        self.streamer.start_group("cuda")
        stale = self.streamer.distributed_streamer.builder
        self.job = "job-2"
        self.streamer.start_group("cuda")

        stale.abandon.assert_called_once_with()
        stale.wait.assert_not_called()
        stale.adopt.assert_not_called()
        self.assertEqual(module._GroupBuilder.call_count, 2)
        fresh = self.streamer.distributed_streamer.builder
        self.assertIsNot(fresh, stale)
        self.assertEqual(fresh.job, "job-2")

    def test_a_failed_discovery_builds_nothing_and_raises_nothing(self):
        self.streamer.params.set_layout.side_effect = RuntimeError("no gloo")
        self.streamer.start_group("cuda")
        module._GroupBuilder.assert_not_called()


class TestTheOuterStream(unittest.TestCase):
    def streamer(self, distributes=True):
        streamer = DistributedStreamer()
        events = MagicMock()
        file_streamer = MagicMock()
        file_streamer.stream_files = events.plain_read
        file_streamer.requests_iterator = None
        streamer.file_streamer = file_streamer
        streamer.distributed_streamer.file_streamer = file_streamer
        streamer.distributed_streamer.stream_files = events.distributed_read
        streamer.distributed_streamer.create_group = events.create_group
        streamer.distributed_streamer.release_group = events.release_group
        streamer.distributed_streamer.abandon_builder = events.abandon_builder
        streamer.params.set_params = MagicMock()
        streamer.start_group = events.start_group

        def decide(is_distributed, device):
            events.decide()
            streamer.is_distributed = distributes

        streamer.set_is_distributed = decide
        return streamer, events

    @staticmethod
    def names(events):
        return [name for name, _, _ in events.mock_calls]

    def test_overlap_starts_the_build_and_leaves_the_group_to_it(self):
        streamer, events = self.streamer()
        streamer.stream_files([], None, "cpu", True)
        self.assertEqual(self.names(events), ["start_group", "decide", "distributed_read"])
        events.start_group.assert_called_once_with("cpu", layout_is_set=True)
        events.decide.assert_called_once_with()
        self.assertTrue(events.distributed_read.call_args.kwargs["overlap"])
        self.assertEqual(streamer._plain_request, ([], None, "cpu", True, None, None))

    def test_a_node_that_fell_back_reads_plainly_and_creates_no_group(self):
        streamer, events = self.streamer(distributes=False)
        streamer.stream_files([], None, "cpu", True)
        self.assertEqual(self.names(events), ["start_group", "decide", "plain_read"])

    def test_dist_0_takes_the_non_distributed_path_with_no_group_builder(self):
        streamer = DistributedStreamer()
        streamer.params.set_params = MagicMock()
        streamer.params.set_layout = MagicMock()
        streamer.params.max_chunk = 0
        streamer.file_streamer = MagicMock()
        streamer.file_streamer.requests_iterator = None
        streamer.distributed_streamer.stream_files = MagicMock()
        with patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "0"}), \
                patch.object(module, "_GroupBuilder") as builder:
            streamer.stream_files([], None, "cpu", True)
        self.assertFalse(streamer.is_distributed)
        builder.assert_not_called()
        self.assertIsNone(streamer.distributed_streamer.builder)
        streamer.file_streamer.stream_files.assert_called_once()
        streamer.distributed_streamer.stream_files.assert_not_called()

    @staticmethod
    def building(streamer, failure=None):
        streamer.distributed_streamer.builder = MagicMock(name="builder")
        streamer.distributed_streamer.builder.failure.return_value = failure

    def test_a_build_that_failed_as_well_is_chained_to_the_failure_of_the_reads(self):
        streamer, events = self.streamer()
        build_failure = RuntimeError("the group could not be created")
        self.building(streamer, build_failure)
        events.distributed_read.side_effect = RuntimeError("the ring could not be built")
        with patch.object(module, "_distribution_is_lost", return_value=True):
            with self.assertRaisesRegex(RuntimeError, "the ring could not be built") as raised:
                streamer.stream_files([], None, "cpu", True)
        self.assertIs(raised.exception.__cause__, build_failure)
        events.plain_read.assert_not_called()


class FakeSource:
    def __init__(self, fills, reads=None):
        self.fills = list(fills)
        self.closed = False
        self.released = []
        self.ahead = []
        self.settled = 0
        self.reads = reads

    def next_slot(self):
        return self.fills.pop(0) if self.fills else None

    def release(self, filled, done=None):
        self.released.append(filled)

    def release_ahead(self, filled, done=None):
        self.ahead.append(filled)
        self.polls_left = 0 if self.reads is None else self.reads

    def wait_ahead(self, timeout=None):
        self.polls_left -= 1
        return self.polls_left < 0

    def settle(self):
        self.settled += 1

    def close(self):
        self.closed = True


class FakeBuilder:
    """A group build that finishes once it has been asked `polls_left` times."""

    def __init__(self, polls_left):
        self.polls_left = polls_left

    def done(self):
        self.polls_left -= 1
        return self.polls_left < 0

    def adopt(self, streamer):
        pass


ROWS = [SlotRange(4, 0, 0, 3), SlotRange(4, 1, 3, 2)]


def early_fill(first=0):
    rows = [SlotRange(4, first, 0, 3), SlotRange(4, first + 1, 3, 2)]
    return Filled(memory=torch.arange(5, dtype=torch.uint8), ranges=rows)


class TestTheFirstSlotIsHandedOverBeforeTheGroup(unittest.TestCase):
    """Own first slot is handed over before joining the group, then broadcast without re-yielding."""

    def streamer(self, sends_directly, reading=True):
        streamer = _distributedStreamer(MagicMock())
        streamer.device = torch.device("cpu")
        streamer.max_chunk = 8
        streamer.metadata_rows = 4
        streamer.slot_shape = (8, 2)
        streamer.sends_directly = sends_directly
        streamer.predicted = [[ROWS]] if sends_directly else None
        streamer.reading_from_storage = reading
        streamer.total_chunks_to_read = 2
        streamer.owned = True
        streamer.builder = FakeBuilder(polls_left=10)
        streamer._join_params = _distributedStreamerParams()
        self.events = []
        self.source = FakeSource([early_fill()] if reading else [])
        return streamer

    @contextlib.contextmanager
    def patched(self, join=None, predicted_raises=None):
        staging = (torch.zeros(16, dtype=torch.uint8), torch.zeros(16, dtype=torch.uint8),
                   torch.zeros(4, 4, dtype=torch.int64), torch.zeros(4, 4, dtype=torch.int64))

        def joined(streamer, params, settle=None):
            self.events.append("join")
            self.settle_at_join = settle
            if join is not None:
                raise join

        def predicted(streamer, source, received, send_stream, outstanding, early):
            self.events.append(("predicted", tuple(early), () if outstanding[0] is None else (outstanding[0],)))
            if predicted_raises is not None:
                raise predicted_raises
            return iter(())

        def broadcast(streamer, chunks_to_read, *args, yield_own=True):
            self.events.append(("broadcast", yield_own))
            chunks_to_read[0] = 0
            return iter(())

        with patch.object(module, "allocate_dist_staging", return_value=staging), \
                patch.object(module, "DirectDistributionSource", return_value=self.source), \
                patch.object(module, "StagedDistributionSource", return_value=self.source), \
                patch.object(module, "device_support", return_value=None), \
                patch.object(_distributedStreamer, "join_group", joined), \
                patch.object(_distributedStreamer, "stream_predicted", predicted), \
                patch.object(_distributedStreamer, "broadcast", broadcast):
            yield

    def consume(self, streamer):
        for file_id, index, tensor in streamer.get_chunks():
            self.events.append(("tensor", file_id, index, bytes(tensor.tolist())))

    def test_direct_the_slot_reaches_the_caller_before_the_group_and_the_send_after(self):
        streamer = self.streamer(sends_directly=True)
        early = self.source.fills[0]
        with self.patched():
            self.consume(streamer)
        self.assertEqual(self.events, [("tensor", 4, 0, bytes([0, 1, 2])), ("tensor", 4, 1, bytes([3, 4])),
                                       "join", ("predicted", (early,), (early,))])
        self.assertIsNone(streamer._join_params)

    def test_staged_the_first_round_sends_the_slot_without_handing_it_over_again(self):
        streamer = self.streamer(sends_directly=False)
        with self.patched():
            self.consume(streamer)
        self.assertEqual(self.events, [("tensor", 4, 0, bytes([0, 1, 2])), ("tensor", 4, 1, bytes([3, 4])),
                                       "join", ("broadcast", False)])

    def test_in_place_caller_mutation_with_owned_false_preserves_early_send_buffer(self):
        for sends_directly in (True, False):
            with self.subTest(sends_directly=sends_directly):
                streamer = self.streamer(sends_directly=sends_directly)
                streamer.owned = False
                early = self.source.fills[0]
                with self.patched():
                    for file_id, index, tensor in streamer.get_chunks():
                        self.events.append(("tensor", file_id, index, bytes(tensor.tolist())))
                        tensor.fill_(0xFF)
                self.assertEqual(early.memory.tolist(), [0, 1, 2, 3, 4])
                self.assertEqual(self.events[:2], [("tensor", 4, 0, bytes([0, 1, 2])),
                                                   ("tensor", 4, 1, bytes([3, 4]))])

    def test_with_no_build_pending_it_joins_directly_without_taking_a_slot(self):
        for builder in (None, FakeBuilder(polls_left=0)):
            for sends_directly in (True, False):
                with self.subTest(builder=builder, sends_directly=sends_directly):
                    streamer = self.streamer(sends_directly=sends_directly)
                    streamer.builder = builder
                    streamer.owned = False
                    slot = self.source.fills[0]
                    with self.patched():
                        self.consume(streamer)
                    expected = ("predicted", (), ()) if sends_directly else ("broadcast", True)
                    self.assertEqual(self.events, ["join", expected])
                    self.assertEqual(self.source.fills, [slot] if sends_directly else [],
                                     "the slot is read by the exchange after the join")
                    self.assertIsNone(streamer._join_params)


class TestOwnSlotsKeepComingWhileTheGroupIsBuilt(unittest.TestCase):
    """Own slots are copied out while the group builds so ring slots refill; the last stays in the ring."""

    tensors = TestTheFirstSlotIsHandedOverBeforeTheGroup.consume
    patched = TestTheFirstSlotIsHandedOverBeforeTheGroup.patched

    def streamer(self, fills, copies, builder, reads=None):
        streamer = TestTheFirstSlotIsHandedOverBeforeTheGroup.streamer(self, sends_directly=True)
        streamer.predicted = [[fill.ranges for fill in fills]]
        streamer.builder = builder
        streamer.overlap_copies = copies
        self.source = FakeSource(fills, reads=reads)
        return streamer

    def handed_over(self):
        return [event[2] for event in self.events if event[0] == "tensor"]

    def sent(self):
        """What the predicted loop was given: its early slots, then what was outstanding."""
        (predicted,) = [event for event in self.events if event[0] == "predicted"]
        return predicted[1], predicted[2]

    def assertCopyOf(self, copied, filled):
        self.assertIsNot(copied, filled)
        self.assertIsNot(copied.memory, filled.memory)
        self.assertEqual(copied.ranges, filled.ranges)
        self.assertEqual(copied.memory.tolist(), filled.memory.tolist())

    def test_each_slot_but_the_last_is_copied_and_its_ring_slot_read_into_again(self):
        fills = [early_fill(2 * i) for i in range(5)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=10))
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), list(range(8)), "four slots of two tensors each")
        self.assertEqual(self.events[8], "join")
        early, outstanding = self.sent()
        for copied, filled in zip(early[:3], fills[:3]):
            self.assertCopyOf(copied, filled)
        self.assertIs(early[3], fills[3])
        self.assertEqual(outstanding, (fills[3],), "only the last is still a ring slot")
        self.assertEqual(self.source.ahead, fills[:3])
        self.assertEqual(self.source.fills, [fills[4]], "the fifth waits for the exchange")

    def test_it_stops_once_the_group_is_built(self):
        fills = [early_fill(2 * i) for i in range(4)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=3))
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), list(range(4)))
        early, outstanding = self.sent()
        self.assertCopyOf(early[0], fills[0])
        self.assertEqual(early[1:], (fills[1],))
        self.assertEqual(outstanding, (fills[1],))

    def test_a_group_built_while_the_next_slot_is_read_is_taken_without_waiting_for_it(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=4), reads=10)
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), [0, 1])
        early, outstanding = self.sent()
        self.assertEqual(len(early), 1)
        self.assertCopyOf(early[0], fills[0])
        self.assertEqual(outstanding, (), "the slot being read goes to the exchange")
        self.assertEqual(self.source.fills, fills[1:])

    def test_it_stops_where_the_stream_ends(self):
        fills = [early_fill(0), early_fill(2)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=10))
        with self.patched():
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), list(range(4)))
        early, outstanding = self.sent()
        self.assertEqual(len(early), 2)
        for copied, filled in zip(early, fills):
            self.assertCopyOf(copied, filled)
        self.assertEqual(outstanding, ())

    def test_no_room_for_a_copy_keeps_the_slot_in_the_ring(self):
        fills = [early_fill(0), early_fill(2)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=10))
        with self.patched(), \
                patch.object(module, "aligned_device_buffer",
                             side_effect=torch.cuda.OutOfMemoryError("no room")):
            self.tensors(streamer)

        self.assertEqual(self.handed_over(), [0, 1])
        self.assertEqual(self.events[2:], ["join", ("predicted", (fills[0],), (fills[0],))])
        self.assertEqual(self.source.ahead, [])

    def test_the_copy_is_marked_on_the_send_stream_and_finished_before_the_ring_refills(self):
        order = []

        class Event:
            def record(self, stream=None):
                order.append(("record", stream))

            def synchronize(self):
                order.append("synchronize")

        support = MagicMock()
        support.new_event = Event
        support.current_stream.return_value = "send stream"
        fills = [early_fill(0), early_fill(2)]
        streamer = self.streamer(fills, copies=1, builder=FakeBuilder(polls_left=10))
        release_ahead = self.source.release_ahead

        def released(filled, done=None):
            order.append("release_ahead")
            release_ahead(filled, done)

        self.source.release_ahead = released
        with self.patched(), patch.object(module, "device_support", return_value=support):
            self.tensors(streamer)
        self.assertEqual(order[:3], [("record", "send stream"), "synchronize", "release_ahead"])

    def test_a_copy_on_another_stream_than_the_send_is_refused(self):
        support = MagicMock()
        support.current_stream.return_value = "another stream"
        streamer = self.streamer([], copies=1, builder=None)
        with patch.object(module, "device_support", return_value=support), \
                self.assertRaisesRegex(ValueError, "moved to another stream"):
            streamer.copy_out(early_fill(), "send stream")

    def test_in_place_caller_mutation_with_owned_false_preserves_copied_and_held_slots(self):
        fills = [early_fill(0), early_fill(2)]
        streamer = self.streamer(fills, copies=1, builder=FakeBuilder(polls_left=10))
        streamer.owned = False
        with self.patched():
            for file_id, index, tensor in streamer.get_chunks():
                self.events.append(("tensor", file_id, index, bytes(tensor.tolist())))
                tensor.fill_(0xFF)

        self.assertEqual(self.handed_over(), [0, 1, 2, 3])
        early, outstanding = self.sent()
        self.assertEqual(len(early), 2)
        self.assertEqual(early[0].memory.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(early[1].memory.tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(outstanding, (fills[1],))

    def test_a_lost_group_says_every_tensor_that_was_handed_over(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=2, builder=FakeBuilder(polls_left=10))
        with self.patched(join=RuntimeError("group creation timed out")), \
                patch.object(module, "_distribution_is_lost", return_value=True):
            with self.assertRaises(GroupLost) as caught:
                self.tensors(streamer)

        self.assertEqual(caught.exception.delivered, {(4, i) for i in range(6)})
        self.assertTrue(self.source.closed)
        self.assertEqual(self.source.released, [], "a release would have the ring read another slot")
        self.assertTrue(streamer.is_error)

    def test_a_build_that_already_failed_hands_nothing_over_so_the_fallback_reads_everything(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=2, builder=FakeBuilder(polls_left=0))
        with self.patched(join=RuntimeError("group creation timed out")), \
                patch.object(module, "_distribution_is_lost", return_value=True):
            with self.assertRaises(GroupLost) as caught:
                self.tensors(streamer)

        self.assertEqual(caught.exception.delivered, set())
        self.assertEqual(self.events, ["join"])
        self.assertEqual(self.source.fills, fills)
        self.assertTrue(self.source.closed)
        self.assertTrue(streamer.is_error)

    def held_until_joined(self):
        """A create_group patch that blocks the real builder until the stream joins, so the handoff runs while it is pending."""
        joined = threading.Event()
        self.addCleanup(joined.set)
        join_group = _distributedStreamer.join_group

        def joining(streamer, params, settle=None):
            joined.set()
            return join_group(streamer, params, settle)

        return joined, patch.object(_distributedStreamer, "join_group", joining)

    def test_warmup_failure_after_early_handoff_raises_group_lost(self):
        fills = [early_fill(2 * i) for i in range(3)]
        world = object()
        group = MagicMock(name="nccl_group")
        joined, joining = self.held_until_joined()

        def create_group(s, params):
            joined.wait(10)
            s.distribution_group = group
            s.group_is_cached = False
            s.group_job = world
            return group

        fake_dist = MagicMock()
        fake_dist.is_initialized.return_value = True
        fake_dist.group.WORLD = world
        fake_dist.all_reduce.side_effect = RuntimeError("nccl warmup timed out")

        with patch.object(module, "dist", fake_dist), \
                patch.object(module, "_cache_job", world), \
                patch.object(module, "_distribution_lost_for_job", object()), \
                patch.object(module, "_group_cache", {}), \
                patch.object(_distributedStreamer, "create_group", create_group), joining:
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            streamer = self.streamer(fills, copies=2, builder=builder)
            staging = (torch.zeros(16, dtype=torch.uint8), torch.zeros(16, dtype=torch.uint8),
                       torch.zeros(4, 4, dtype=torch.int64), torch.zeros(4, 4, dtype=torch.int64))
            with patch.object(module, "allocate_dist_staging", return_value=staging), \
                    patch.object(module, "DirectDistributionSource", return_value=self.source), \
                    patch.object(module, "device_support", return_value=None):
                with self.assertRaises(GroupLost) as caught:
                    self.tensors(streamer)

            self.assertTrue(module._distribution_is_lost())
            self.assertEqual(caught.exception.delivered, {(4, i) for i in range(6)})
            self.assertIs(streamer.distribution_group, group)
            self.assertTrue(self.source.closed)
            self.assertTrue(streamer.is_error)

    def test_rank_placement_mismatch_after_early_handoff_still_raises_runtime_error(self):
        fills = [early_fill(0)]
        world = object()
        group = MagicMock(name="nccl_group")
        joined, joining = self.held_until_joined()

        def create_group(s, params):
            joined.wait(10)
            s.distribution_group = group
            s.group_is_cached = False
            s.group_job = world
            return group

        fake_dist = MagicMock()
        fake_dist.is_initialized.return_value = True
        fake_dist.group.WORLD = world
        fake_dist.get_world_size.return_value = 2
        fake_dist.get_rank.side_effect = lambda group=None: 1 if group is None else 0

        with patch.object(module, "dist", fake_dist), \
                patch.object(module, "_cache_job", world), \
                patch.object(module, "_distribution_lost_for_job", object()), \
                patch.object(module, "_group_cache", {}), \
                patch.object(_distributedStreamer, "create_group", create_group), joining:
            builder = _GroupBuilder(builder_params("nccl"), torch.device("cpu"))
            streamer = self.streamer(fills, copies=0, builder=builder)
            streamer.group_size, streamer.rank = 2, 1
            staging = (torch.zeros(16, dtype=torch.uint8), torch.zeros(16, dtype=torch.uint8),
                       torch.zeros(4, 4, dtype=torch.int64), torch.zeros(4, 4, dtype=torch.int64))
            with patch.object(module, "allocate_dist_staging", return_value=staging), \
                    patch.object(module, "DirectDistributionSource", return_value=self.source), \
                    patch.object(module, "device_support", return_value=None):
                with self.assertRaisesRegex(RuntimeError, "placed this rank at 0 of 2"):
                    self.tensors(streamer)

            self.assertFalse(module._distribution_is_lost())
            self.assertTrue(self.source.closed)

    def test_the_stream_joins_a_read_still_running_on_the_way_out(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=4), reads=10)
        with self.patched(predicted_raises=RuntimeError("the first broadcast failed")):
            with self.assertRaisesRegex(RuntimeError, "first broadcast failed"):
                self.tensors(streamer)

        self.assertEqual(self.source.settled, 1)
        self.assertEqual(self.source.released, [])
        self.assertIsNone(streamer.reading_ahead)

    def test_leaving_with_the_stream_suspended_settles_its_read_before_the_teardown(self):
        fills = [early_fill(2 * i) for i in range(3)]
        streamer = self.streamer(fills, copies=3, builder=FakeBuilder(polls_left=10))
        with self.patched(), contextlib.closing(streamer.get_chunks()) as chunks:
            next(chunks)
            self.assertIs(streamer.reading_ahead, self.source)
            streamer.__exit__(None, None, None)
            self.assertEqual(self.source.settled, 1)
            self.assertIsNone(streamer.reading_ahead)
            self.assertFalse(streamer.is_error)


class TestACaughtReadFailureLeavesTheBuildBehind(unittest.TestCase):
    """The caller catches the error inside the with block, so the exit sees no exception."""

    patched = TestTheFirstSlotIsHandedOverBeforeTheGroup.patched

    def setUp(self):
        self.hold = threading.Event()

        def create_group(streamer, params):
            self.hold.wait(10)
            streamer.distribution_group = "built"
            return streamer.distribution_group

        for target, name, value in ((module, "_group_cache", {}), (module, "_abandoned_builds", []),
                                    (_distributedStreamer, "create_group", create_group),
                                    (_distributedStreamer, "release_group", MagicMock())):
            patcher = patch.object(target, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

        self.streamer = TestTheFirstSlotIsHandedOverBeforeTheGroup.streamer(self, sends_directly=True)
        self.source.next_slot = MagicMock(side_effect=ValueError("the read failed"))
        self.build = self.streamer.builder = _GroupBuilder(builder_params("gloo"), torch.device("cpu"))
        # Cleanups run last first: the hold is let go before the build is waited for.
        self.addCleanup(self.build.wait)
        self.addCleanup(self.hold.set)

    def fail_the_read(self):
        with self.patched(), self.assertRaisesRegex(ValueError, "the read failed"):
            list(self.streamer.get_chunks())
        self.assertIs(self.streamer.builder, self.build)

    def test_the_exit_abandons_an_unfinished_build_without_waiting(self):
        with self.streamer:
            self.fail_the_read()
        self.assertFalse(self.build.done(), "the exit waited for the build")
        self.assertEqual(module._abandoned_builds, [self.build])
        self.assertIsNone(self.streamer.distribution_group)

    def test_the_exit_still_takes_a_finished_build(self):
        with patch("torch.distributed.barrier") as barrier:
            with self.streamer:
                self.fail_the_read()
                self.hold.set()
                self.build.wait()
        self.assertEqual(self.streamer.distribution_group, "built")
        self.assertEqual(module._abandoned_builds, [])
        barrier.assert_not_called()
        self.streamer.release_group.assert_called_once_with(poisoned=True)

    def outer_streamer(self):
        """The whole streamer around the pending build, with storage that refuses the read."""
        outer = DistributedStreamer()
        outer.distributed_streamer = self.streamer
        outer.file_streamer = self.streamer.file_streamer
        outer.file_streamer.stream_files.side_effect = ValueError("the read was refused")
        outer.params = builder_params("gloo")
        outer.params.my_global_rank = 0
        outer.params.groups_by_ranks = [[0, 1]]
        outer.params.num_processes_on_node = 2
        outer.params.set_params = MagicMock()
        outer.start_group = MagicMock()
        outer.set_is_distributed = lambda is_distributed, device: setattr(outer, "is_distributed", True)
        return outer

    def fail_to_start(self, outer):
        requests = [FileChunks.contiguous(0, "model", 0, [8, 8])]
        with patch("torch.distributed.get_rank", return_value=0), \
                self.assertRaisesRegex(ValueError, "the read was refused"):
            outer.stream_files(requests, None, "cpu", True)
        self.assertIs(self.streamer.builder, self.build)

    def test_the_exit_abandons_an_unfinished_build_when_the_stream_never_started(self):
        with patch("torch.distributed.barrier"), self.outer_streamer() as outer:
            self.fail_to_start(outer)
        self.assertFalse(self.build.done(), "the exit waited for the build")
        self.assertEqual(module._abandoned_builds, [self.build])
        self.assertIsNone(self.streamer.distribution_group)

    def test_the_exit_still_takes_a_finished_build_when_the_stream_never_started(self):
        with patch("torch.distributed.barrier") as barrier:
            with self.outer_streamer() as outer:
                self.fail_to_start(outer)
                self.hold.set()
                self.build.wait()
        self.assertEqual(self.streamer.distribution_group, "built")
        self.assertEqual(module._abandoned_builds, [])
        barrier.assert_not_called()
        self.streamer.release_group.assert_called_once_with(poisoned=True)


class TestHowManySlotsAreCopied(unittest.TestCase):
    """DEFAULT_OVERLAP_HOLD minus the ring slot, capped by device_ring_budget."""

    GIB = 1024 ** 3
    RING = module.AgreedRing(buffer_size=2 * GIB, num_buffers=4, receive_buffers=2)

    def copies(self, free, ring=RING):
        with patch.object(module, "device_ring_budget", side_effect=lambda free, files: free):
            return module.overlap_copies(free, [], ring)

    def test_the_default_hold_of_4_copies_3_where_there_is_room(self):
        self.assertEqual(self.copies(100 * self.GIB), 3)

    def test_the_budget_lowers_it(self):
        self.assertEqual(self.copies(14 * self.GIB), 1)
        self.assertEqual(self.copies(12 * self.GIB), 0)

    def test_nothing_without_a_figure_or_a_ring(self):
        self.assertEqual(self.copies(None), 0)
        self.assertEqual(self.copies(100 * self.GIB, ring=None), 0)


class TestALostGroupFallsBackWithoutHandingOverTwice(unittest.TestCase):
    def streamer(self):
        streamer = DistributedStreamer()
        streamer.is_distributed = True
        self.events = MagicMock()
        streamer.file_streamer = MagicMock()
        streamer.file_streamer.stream_files = self.events.plain_read
        streamer.file_streamer.get_chunks.return_value = iter(
            [(0, 0, "a"), (0, 1, "b"), (1, 0, "c")])
        streamer.distributed_streamer.release_group = self.events.release_group
        streamer._plain_request = (["requests"], "credentials", "cuda:0", False, 3, 1024)
        return streamer

    def test_the_rest_is_streamed_plainly(self):
        streamer = self.streamer()

        def lost_after_one():
            yield 0, 1, "early"
            raise GroupLost({(0, 1)})

        streamer.distributed_streamer.get_chunks = lost_after_one
        out = list(streamer.get_chunks())

        self.assertEqual(out, [(0, 1, "early"), (0, 0, "a"), (1, 0, "c")])
        self.events.plain_read.assert_called_once_with(["requests"], "credentials", "cuda:0",
                                                       owned=False, ring_buffers=3, memory_limit=1024)
        self.events.release_group.assert_called_once_with(poisoned=True)
        self.assertFalse(streamer.is_distributed)
        self.assertIsNone(streamer._plain_request)


class TestHeaderShardingAndGroupBuildOrdering(unittest.TestCase):
    """Sharded header exchange finishes on the discovery group before background group creation starts."""

    def test_sharded_headers_finish_discovery_exchange_before_starting_group_build(self):
        from runai_model_streamer.safetensors_streamer import safetensors_pytorch as sp

        events = []
        raw = b'{"w0": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}'
        paths = ["s3://bucket/shard-0.safetensors", "s3://bucket/shard-1.safetensors"]
        discovery = object()

        fs = MagicMock()
        fs.params.discover_local_ranks = lambda: events.append("discover")
        fs.params.get_broadcast_timeout.return_value = 600
        fs.distributed_streamer.builder = None
        fs.distributed_streamer.distribution_group = None
        fs.start_group.side_effect = lambda device: events.append(("start_group", device))

        def read_raw(fs, filenames, s3_credentials, discover_ranks=True, memory_limit=None):
            events.append(("read_headers", list(filenames), discover_ranks))
            return {0: (len(raw), raw)}

        def gather(output, payload, group=None):
            events.append(("gather", group))
            output[:] = [payload, {1: (len(raw), raw)}]

        def barrier(group=None):
            events.append(("barrier", group))

        real_build = sp.SafetensorsMetadata._build_metadata_from_raw

        def build(path, header_size, raw_json):
            events.append(("build", path))
            return real_build(path, header_size, raw_json)

        with patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "1"}), \
                patch("torch.distributed.is_initialized", return_value=True), \
                patch("torch.distributed.get_world_size", return_value=2), \
                patch("torch.distributed.get_rank", return_value=0), \
                patch("torch.distributed.get_backend_config", return_value="cpu:gloo"), \
                patch("torch.distributed.all_gather_object", side_effect=gather), \
                patch("torch.distributed.barrier", side_effect=barrier), \
                patch.object(module, "_group_cache", {("discovery",): discovery}), \
                patch.object(module, "_distribution_is_lost", return_value=False), \
                patch.object(sp.SafetensorsMetadata, "_read_raw_headers", side_effect=read_raw), \
                patch.object(sp.SafetensorsMetadata, "_build_metadata_from_raw", side_effect=build):
            sp.SafetensorsMetadata.from_files(fs, paths, None, discover_ranks=True, device="cpu")

        self.assertEqual(events, [
            "discover",
            ("read_headers", [paths[0]], False),
            ("gather", discovery),
            ("barrier", discovery),
            ("start_group", "cpu"),
            ("build", paths[0]),
            ("build", paths[1]),
        ])

    def test_local_headers_start_group_build_before_reading_headers(self):
        from runai_model_streamer.safetensors_streamer import safetensors_pytorch as sp

        events = []
        raw = b'{"w0": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}'
        paths = ["/tmp/shard-0.safetensors", "/tmp/shard-1.safetensors"]

        fs = MagicMock()
        fs.start_group.side_effect = lambda device: events.append(("start_group", device))

        def read_raw(fs, filenames, s3_credentials, discover_ranks=True, memory_limit=None):
            events.append(("read_headers", list(filenames), discover_ranks))
            return {i: (len(raw), raw) for i in range(len(filenames))}

        with patch.object(sp.SafetensorsMetadata, "_read_raw_headers", side_effect=read_raw), \
                patch.object(sp, "_get_actual_file_size", return_value=None):
            sp.SafetensorsMetadata.from_files(fs, paths, None, discover_ranks=True, device="cuda:0")

        self.assertEqual(events, [
            ("start_group", "cuda:0"),
            ("read_headers", paths, True),
        ])

    def test_lost_distribution_in_set_is_distributed_cleans_up_builder_and_group(self):
        streamer = DistributedStreamer()
        streamer.distributed_streamer.abandon_builder = MagicMock()
        streamer.distributed_streamer.release_group = MagicMock()
        with patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "1"}), \
                patch("torch.distributed.is_initialized", return_value=True), \
                patch("torch.distributed.get_world_size", return_value=2), \
                patch.object(module, "_distribution_is_lost", return_value=True):
            streamer.set_is_distributed(True, "cuda:0")
        self.assertFalse(streamer.is_distributed)
        streamer.distributed_streamer.abandon_builder.assert_called_once_with()
        streamer.distributed_streamer.release_group.assert_called_once_with(poisoned=True)


if __name__ == "__main__":
    unittest.main()
