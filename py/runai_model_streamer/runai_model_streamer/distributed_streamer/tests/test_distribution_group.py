# SPDX-FileCopyrightText: Copyright (c) 2026 G-Research
# SPDX-License-Identifier: Apache-2.0

"""A group the caller lends: what it is taken to be, how the decision to distribute is made on it,
and that the streamer never treats it as one of its own.

The collectives here are fakes. dist_test_distribution_group runs the same paths over real gloo
groups."""

import contextlib
import os
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist

from runai_model_streamer.distributed_streamer import distributed_streamer as module
from runai_model_streamer.distributed_streamer.collectives import (
    ProcessGroupCollectives,
    lent_collectives,
)
from runai_model_streamer.distributed_streamer.distribution_source import Filled, SlotRange
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DistributedStreamer,
    _distributedStreamer,
    _distributedStreamerParams,
    dist_device_bytes_required,
)

MAX_CHUNK = 1000
REQUIRED = dist_device_bytes_required(MAX_CHUNK, 1)


class LentGroup:
    """A caller's group that is not a torch ProcessGroup. Its MIN and MAX reduce to `reduced`."""

    def __init__(self, ranks=(0, 1), index=0, reduced=None):
        self._ranks = list(ranks)
        self._index = index
        self.reduced = reduced
        self.calls = []

    def ranks(self):
        return list(self._ranks)

    def rank(self):
        return self._index

    def broadcast(self, tensor, src):
        self.calls.append(("broadcast", tensor, src))
        return MagicMock(name="posted")

    def all_reduce(self, tensor, op):
        self.calls.append(("all_reduce", op))
        if self.reduced is not None:
            tensor.fill_(self.reduced)

    def barrier(self):
        self.calls.append(("barrier",))

    def names(self):
        return [call[0] for call in self.calls]


@contextlib.contextmanager
def a_job(rank=0):
    with patch.object(dist, "is_initialized", return_value=True), \
            patch.object(dist, "get_rank", return_value=rank):
        yield


class TheGroupAsGiven(unittest.TestCase):
    """lent_collectives, where the caller's object becomes the group the streamer runs on."""

    def test_a_process_group_is_wrapped_with_its_members_in_group_order(self):
        group = MagicMock(spec=dist.ProcessGroup)
        with patch.object(dist, "is_initialized", return_value=True), \
                patch.object(dist, "get_rank", lambda group=None: 5 if group is None else 1), \
                patch.object(dist, "get_process_group_ranks", return_value=[3, 5]) as ranks:
            lent = lent_collectives(group)
        ranks.assert_called_once_with(group)
        self.assertIsInstance(lent, ProcessGroupCollectives)
        self.assertIs(lent.process_group, group)
        self.assertEqual(lent.ranks(), [3, 5])

    def test_an_object_that_has_the_collectives_is_used_as_it_is(self):
        group = LentGroup(ranks=[4, 2], index=1)
        with a_job(rank=2):
            self.assertIs(lent_collectives(group), group)

    def test_an_object_without_them_is_refused_by_name(self):
        with a_job(), self.assertRaises(TypeError) as caught:
            lent_collectives(object())
        self.assertIn("ranks, rank, broadcast, all_reduce and barrier", str(caught.exception))

    def test_a_rank_that_new_group_left_out_is_told_so(self):
        with a_job(rank=1), self.assertRaisesRegex(ValueError, "rank 1 is not a member"):
            lent_collectives(dist.GroupMember.NON_GROUP_MEMBER)

    def test_a_group_that_places_this_process_at_another_rank_is_refused(self):
        with a_job(rank=1), self.assertRaisesRegex(ValueError, r"rank 1 is not a member.*\[0, 1\]"):
            lent_collectives(LentGroup(ranks=[0, 1], index=0))

    def test_an_index_outside_the_group_is_refused(self):
        # -1 is what torch answers for a group the process is not in, and it is a valid list index.
        for index in (-1, 2):
            with self.subTest(index=index), a_job(rank=1), self.assertRaises(ValueError):
                lent_collectives(LentGroup(ranks=[0, 1], index=index))

    def test_without_a_default_group_the_index_alone_is_checked(self):
        with patch.object(dist, "is_initialized", return_value=False):
            group = LentGroup(ranks=[0, 1], index=1)
            self.assertIs(lent_collectives(group), group)


class TheProcessGroupAdapter(unittest.TestCase):
    """Indices in, global ranks out: torch names a broadcast's source by its global rank."""

    def setUp(self):
        self.group = MagicMock(name="process_group")
        self.collectives = ProcessGroupCollectives(self.group, [3, 5])

    def test_a_broadcast_names_its_source_by_global_rank_and_is_posted(self):
        tensor = torch.zeros(4)
        with patch.object(dist, "broadcast") as broadcast:
            pending = self.collectives.broadcast(tensor, 1)
        broadcast.assert_called_once_with(tensor, 5, group=self.group, async_op=True)
        self.assertIs(pending, broadcast.return_value)

    def test_the_rest_go_to_the_same_group(self):
        tensor = torch.zeros(2, dtype=torch.int64)
        with patch.object(dist, "all_reduce") as all_reduce, \
                patch.object(dist, "barrier") as barrier, \
                patch.object(dist, "get_rank", return_value=1) as get_rank:
            self.collectives.all_reduce(tensor, dist.ReduceOp.MIN)
            self.collectives.barrier()
            self.assertEqual(self.collectives.rank(), 1)
        all_reduce.assert_called_once_with(tensor, op=dist.ReduceOp.MIN, group=self.group)
        barrier.assert_called_once_with(group=self.group)
        get_rank.assert_called_once_with(group=self.group)


class TheDecisionOnALentGroup(unittest.TestCase):
    """set_is_distributed takes nothing from the default group or from this rank's own history."""

    def decide(self, lent, device="cuda:0", enable_dist="auto", measurable=True):
        streamer = DistributedStreamer()
        streamer.params.max_chunk = MAX_CHUNK
        streamer.params.lent_group = lent
        real_tensor = torch.tensor
        with patch.dict(os.environ, {"RUNAI_STREAMER_DIST": enable_dist}), \
                patch.object(module, "get_backend_for_device",
                             side_effect=AssertionError("the default group's backend was read")), \
                patch.object(dist, "is_initialized", return_value=False), \
                patch.object(module, "_distribution_is_lost", return_value=True), \
                patch.object(module, "can_measure_device_memory", return_value=measurable), \
                patch.object(DistributedStreamer, "get_device_free_memory", return_value=1 << 40), \
                patch("torch.tensor",
                      lambda data, dtype=None, device=None: real_tensor(data, dtype=dtype)):
            streamer.set_is_distributed(True, device)
        return streamer

    def test_a_device_distributes_on_the_minimum_the_lent_group_agreed(self):
        lent = LentGroup(reduced=REQUIRED)
        streamer = self.decide(lent)
        self.assertTrue(streamer.is_distributed)
        self.assertEqual(lent.calls, [("all_reduce", dist.ReduceOp.MIN)])
        self.assertEqual(streamer.params.min_device_free_memory, REQUIRED)
        self.assertIs(streamer.distributed_streamer.distribution_group, lent)

    def test_too_little_room_anywhere_in_the_group_falls_back(self):
        streamer = self.decide(LentGroup(reduced=REQUIRED - 1))
        self.assertFalse(streamer.is_distributed)

    def test_a_device_torch_cannot_measure_distributes_without_a_reduction(self):
        lent = LentGroup()
        self.assertTrue(self.decide(lent, device="xpu:0", measurable=False).is_distributed)
        self.assertEqual(lent.calls, [])

    def test_a_cpu_device_distributes_only_when_asked(self):
        for enable_dist, expected in (("auto", False), ("1", True)):
            with self.subTest(enable_dist=enable_dist):
                lent = LentGroup()
                streamer = self.decide(lent, device="cpu", enable_dist=enable_dist)
                self.assertEqual(streamer.is_distributed, expected)
                self.assertEqual(lent.calls, [])

    def test_a_group_of_one_streams_plainly(self):
        lent = LentGroup(ranks=[0], index=0)
        self.assertFalse(self.decide(lent).is_distributed)
        self.assertEqual(lent.calls, [])

    def test_turned_off_stays_off(self):
        lent = LentGroup(reduced=REQUIRED)
        self.assertFalse(self.decide(lent, enable_dist="0").is_distributed)
        self.assertEqual(lent.calls, [])

    def test_a_failed_reduction_reaches_the_caller_even_once_distribution_is_lost(self):
        lent = LentGroup()
        lent.all_reduce = MagicMock(side_effect=RuntimeError("the lent communicator failed"))
        with self.assertRaisesRegex(RuntimeError, "the lent communicator failed"):
            self.decide(lent)


class TheStreamDoesNotFallBackOnALentGroup(unittest.TestCase):
    """A rank that streamed plainly while the other members distribute would leave them waiting
    in the caller's group, so the fallbacks for a lost distribution do not apply."""

    def test_a_discovery_failure_raises(self):
        streamer = DistributedStreamer()
        with a_job(), \
                patch.object(module, "_distribution_is_lost", return_value=True), \
                patch.object(_distributedStreamerParams, "set_params",
                             side_effect=RuntimeError("discovery failed")):
            with self.assertRaisesRegex(RuntimeError, "discovery failed"):
                streamer.stream_files([], None, "cuda:0", True, distribution_group=LentGroup())

    def test_a_group_that_is_not_one_is_refused_before_anything_runs(self):
        streamer = DistributedStreamer()
        with patch.object(_distributedStreamerParams, "set_params",
                          side_effect=AssertionError("the stream started")):
            with self.assertRaises(TypeError):
                streamer.stream_files([], None, "cuda:0", True, distribution_group=object())


def worker(held=None, cached=True, lent=False):
    """An inner streamer holding `held`: one of its own groups, or a lent one."""
    streamer = _distributedStreamer(None)
    streamer.distribution_group = held
    streamer.group_is_cached = cached
    streamer.group_is_lent = lent
    return streamer


def params_for(lent):
    params = _distributedStreamerParams()
    params.lent_group = lent
    params.groups_by_ranks = [[0, 1]]
    return params


@contextlib.contextmanager
def no_group_of_its_own(cache):
    """Any attempt to create, destroy or cache a group of the streamer's own fails the test."""
    with patch.object(module, "_group_cache", cache), \
            patch.object(dist, "new_group", side_effect=AssertionError("a group was created")), \
            patch.object(dist, "destroy_process_group") as destroy, \
            patch.object(dist, "barrier") as barrier:
        yield destroy, barrier


class TheLentGroupIsNeverTheStreamersOwn(unittest.TestCase):
    """Never created, cached, evicted, retired or destroyed - on the healthy path or a failed one."""

    def setUp(self):
        self.lent = LentGroup()
        self.other = MagicMock(name="cached_group")
        self.cache = {("global", 2, "test"): self.other}

    def assert_untouched(self, destroy):
        destroy.assert_not_called()
        self.assertEqual(self.cache, {("global", 2, "test"): self.other})

    def test_it_is_used_as_the_distribution_group(self):
        streamer = worker()
        with no_group_of_its_own(self.cache) as (destroy, _):
            self.assertIs(streamer.create_group(params_for(self.lent)), self.lent)
        self.assertTrue(streamer.group_is_lent)
        self.assert_untouched(destroy)

    def test_a_release_only_lets_go_of_it(self):
        for poisoned in (False, True):
            with self.subTest(poisoned=poisoned):
                streamer = worker(self.lent, lent=True)
                with no_group_of_its_own(self.cache) as (destroy, _):
                    streamer.release_group(poisoned=poisoned)
                self.assertIsNone(streamer.distribution_group)
                self.assertFalse(streamer.group_is_lent)
                self.assert_untouched(destroy)

    def test_the_stream_ends_with_a_barrier_on_it(self):
        streamer = worker(self.lent, lent=True)
        with no_group_of_its_own(self.cache) as (destroy, barrier):
            streamer.__exit__(None, None, None)
        self.assertEqual(self.lent.names(), ["barrier"])
        barrier.assert_not_called()
        self.assert_untouched(destroy)

    def test_a_failed_stream_skips_the_barrier_and_keeps_it(self):
        for raised, caught in ((True, False), (False, True)):
            with self.subTest(raised=raised, caught=caught):
                lent = LentGroup()
                streamer = worker(lent, lent=True)
                streamer.is_error = caught
                exc = RuntimeError("stream failed") if raised else None
                with no_group_of_its_own(self.cache) as (destroy, _):
                    streamer.__exit__(type(exc) if exc else None, exc, None)
                self.assertEqual(lent.calls, [])
                self.assertIsNone(streamer.distribution_group)
                self.assert_untouched(destroy)
                self.assertNotIn(("retired",), self.cache)

    def test_the_same_group_lent_again_is_kept(self):
        streamer = worker(self.lent, lent=True)
        with no_group_of_its_own(self.cache):
            streamer.create_group(params_for(self.lent))
        self.assertIs(streamer.distribution_group, self.lent)
        self.assertEqual(self.lent.calls, [])

    def test_a_group_lent_before_is_let_go_of_without_a_barrier(self):
        earlier = LentGroup()
        streamer = worker(earlier, lent=True)
        with no_group_of_its_own(self.cache):
            streamer.create_group(params_for(self.lent))
        self.assertIs(streamer.distribution_group, self.lent)
        self.assertEqual(earlier.calls, [])

    def test_a_group_of_the_streamers_own_is_closed_before_one_is_lent(self):
        """As __exit__ would close it: a barrier, then the release its backend calls for."""
        own = MagicMock(name="own_device_group")
        streamer = worker(ProcessGroupCollectives(own, [0, 1]), cached=False)
        with no_group_of_its_own(self.cache) as (destroy, barrier):
            streamer.create_group(params_for(self.lent))
        barrier.assert_called_once_with(group=own)
        destroy.assert_called_once_with(group=own)
        self.assertIs(streamer.distribution_group, self.lent)
        self.assertTrue(streamer.group_is_lent)

    def test_the_streamer_creates_its_own_once_nothing_is_lent(self):
        streamer = worker(self.lent, lent=True)
        created = MagicMock(name="created_group")
        with patch.object(module, "_group_cache", {}), \
                patch.dict(os.environ, {"RUNAI_STREAMER_DIST_GLOBAL": "1"}), \
                patch.object(dist, "is_initialized", return_value=True), \
                patch.object(dist, "get_world_size", return_value=2), \
                patch.object(dist, "new_group", return_value=created):
            group = streamer.create_group(params_for(None))
        self.assertIs(group.process_group, created)
        self.assertFalse(streamer.group_is_lent)
        self.assertEqual(self.lent.calls, [], "a lent group is let go of without a collective")


class TheRankComesFromTheLentGroup(unittest.TestCase):
    """Membership, order and this rank's index are the lent group's, not the per-host layout and not
    RUNAI_STREAMER_DIST_GLOBAL."""

    def test_rank_size_and_global_ranks(self):
        lent = LentGroup(ranks=[2, 0, 3], index=0)
        streamer = worker()
        params = params_for(lent)
        params.groups_by_ranks = [[0, 1], [2, 3]]
        params.my_global_rank = 2
        for global_mode in ("0", "1"):
            with self.subTest(global_mode=global_mode), \
                    patch.dict(os.environ, {"RUNAI_STREAMER_DIST_GLOBAL": global_mode}), \
                    no_group_of_its_own({}):
                streamer.create_group(params)
                streamer.set_rank()
            self.assertEqual(streamer.group_size, 3)
            self.assertEqual(streamer.rank, 0)
            self.assertEqual(streamer.local_group_global_ranks, [2, 0, 3])
            self.assertEqual(streamer.original_group_rank, 2)

    def test_a_broadcast_names_its_source_by_index(self):
        """Global ranks 5 and 7, so an index and a global rank cannot be mistaken for each other."""
        lent = LentGroup(ranks=[5, 7], index=1)
        streamer = worker(lent, lent=True)
        streamer.set_rank()
        sent = torch.arange(1, 9, dtype=torch.uint8)
        metadata = torch.zeros(4, 4, dtype=torch.int64)
        metadata[0, 0] = 1
        metadata[1] = torch.tensor([0, 0, len(sent), 0])
        chunks_to_read = [1]
        received = list(streamer.broadcast(chunks_to_read, metadata,
                                           torch.zeros(4, 4, dtype=torch.int64), sent,
                                           torch.zeros(16, dtype=torch.uint8), 1))
        self.assertEqual([src for _, _, src in lent.calls], [0, 1, 1],
                         "member 0's metadata, then this rank's metadata and data")
        self.assertEqual(len(received), 1)

    def test_a_posted_broadcast_names_its_source_by_index(self):
        lent = LentGroup(ranks=[5, 7], index=1)
        streamer = worker(lent, lent=True)
        streamer.set_rank()
        streamer.device = "cpu"
        streamer.receive_buffers = 1
        rows = [SlotRange(0, 0, 0, 8)]
        streamer.predicted = [[rows], [rows]]
        source = MagicMock()
        source.next_slot.side_effect = [Filled(torch.arange(8, dtype=torch.uint8), rows), None]
        with patch.object(module, "device_support", return_value=MagicMock()), \
                patch.object(_distributedStreamer, "slot_is_free", lambda self, stream=None: None):
            received = list(streamer.stream_predicted(source, torch.zeros(16, dtype=torch.uint8),
                                                      None, [None]))
        self.assertEqual([src for _, _, src in lent.calls], [0, 1])
        self.assertEqual(len(received), 2)


if __name__ == "__main__":
    unittest.main()
