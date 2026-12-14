# SPDX-FileCopyrightText: Copyright (c) 2026 G-Research
# SPDX-License-Identifier: Apache-2.0

"""A group the caller lends, streamed through for real.

The streamer's own group over the same ranks is the reference: a lent group delivers the same
ranges, in the same order, with the same bytes - and is still the caller's afterwards, untouched,
whether the stream succeeded or failed."""

import contextlib
import inspect
import os
import random
import shutil
import tempfile
import time
import unittest
from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist

from runai_model_streamer.distributed_streamer import distributed_streamer as module
from runai_model_streamer.distributed_streamer.distributed_streamer import (
    DistributedStreamer,
    _distributedStreamerParams,
)
from runai_model_streamer.distributed_streamer.partition import partition_for_rank
from runai_model_streamer.file_streamer import FileChunks
from runai_model_streamer.file_streamer.device_support import device_support

ENV = {"RUNAI_STREAMER_DIST": "1", "RUNAI_STREAMER_DIST_BUFFER_MIN_BYTESIZE": "0"}
LENT_TIMEOUT = timedelta(seconds=60)
FAILURE_TIMEOUT = timedelta(seconds=5)
COLLECTIVES = ("broadcast", "all_reduce", "barrier", "all_gather", "all_gather_object",
               "new_group", "destroy_process_group")

# Every group a test lends, held for the life of the process. Dropping a gloo group's last reference
# runs a destructor that can block on its peers (see _group_cache in distributed_streamer), and a
# caller that owns its group is free to keep it.
_LENT = []


def lent_group(backend="gloo", timeout=LENT_TIMEOUT):
    """A group over every rank of the job. Every rank must call this, in the same order."""
    group = dist.new_group(ranks=list(range(dist.get_world_size())), backend=backend,
                           timeout=timeout)
    _LENT.append(group)
    return group


class RecordingCollectives:
    """A lent group that is not a torch ProcessGroup, with its members in the order it is given,
    carrying its collectives on a torch group and recording each one."""

    def __init__(self, group, ranks):
        self.group = group
        self._ranks = list(ranks)
        self.calls = []

    def ranks(self):
        return list(self._ranks)

    def rank(self):
        return self._ranks.index(dist.get_rank())

    def broadcast(self, tensor, src):
        self.calls.append(("broadcast", src))
        return dist.broadcast(tensor, self._ranks[src], group=self.group, async_op=True)

    def all_reduce(self, tensor, op):
        self.calls.append(("all_reduce", op))
        dist.all_reduce(tensor, op=op, group=self.group)

    def barrier(self):
        self.calls.append(("barrier",))
        dist.barrier(group=self.group)


class Misplaced(RecordingCollectives):
    """Says this process is the member after the one it is."""

    def rank(self):
        return (super().rank() + 1) % len(self._ranks)


class Completion:
    """A side stream's progress, as an event: what a caller running its own communicator returns."""

    def __init__(self, stream):
        self.event = torch.cuda.Event()
        self.event.record(stream)

    def wait(self):
        torch.cuda.current_stream().wait_event(self.event)

    def is_completed(self):
        return self.event.query()


class SideStreamCollectives:
    """Collectives run the way a caller with a communicator of its own runs them: on one stream of
    its own, after the work already on the current one."""

    def __init__(self, group):
        self.group = group
        self._ranks = dist.get_process_group_ranks(group)
        self.stream = torch.cuda.Stream()

    def ranks(self):
        return list(self._ranks)

    def rank(self):
        return dist.get_rank(group=self.group)

    def broadcast(self, tensor, src):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            dist.broadcast(tensor, self._ranks[src], group=self.group)
        tensor.record_stream(self.stream)
        return Completion(self.stream)

    def all_reduce(self, tensor, op):
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            dist.all_reduce(tensor, op=op, group=self.group)
        Completion(self.stream).wait()

    def barrier(self):
        dist.barrier(group=self.group)


@contextlib.contextmanager
def torch_collectives():
    """Every torch.distributed collective, group creation and destruction made inside, as
    (name, group)."""
    seen = []

    def spy(name, real):
        def call(*args, **kwargs):
            seen.append((name, kwargs.get("group")))
            return real(*args, **kwargs)
        return call

    with contextlib.ExitStack() as stack:
        for name in COLLECTIVES:
            stack.enter_context(patch.object(dist, name, spy(name, getattr(dist, name))))
        yield seen


def held_by_the_module():
    """Every group the streamer keeps for itself, retired ones included."""
    def groups(entry):
        return [group for part in entry for group in groups(part)] if isinstance(entry, list) else [entry]
    return groups(list(module._group_cache.values()))


class TestALentGroup(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rank = dist.get_rank()
        cls.world_size = dist.get_world_size()

    def setUp(self):
        if self.world_size < 2:
            self.skipTest("a lent group needs at least two ranks to distribute over")
        holder = [tempfile.mkdtemp() if self.rank == 0 else None]
        dist.broadcast_object_list(holder, src=0)
        self.temp_dir = holder[0]
        # The per-host layout is discovered over the default group once per job. Done here, so that
        # what a test watches during a stream is the stream's own collectives.
        _distributedStreamerParams().discover_local_ranks()

    def tearDown(self):
        dist.barrier()
        if self.rank == 0:
            shutil.rmtree(self.temp_dir, ignore_errors=True)

    def files(self, chunks_per_file):
        """One file per list of chunk sizes, written by rank 0 and named the same on every rank."""
        holder = [None]
        if self.rank == 0:
            requests = []
            for index, chunks in enumerate(chunks_per_file):
                path = os.path.join(self.temp_dir, f"file_{index}.bin")
                with open(path, "wb") as handle:
                    handle.write(random.randbytes(sum(chunks)))
                requests.append(FileChunks.contiguous(id=index, path=path, sizes=chunks, offset=0))
            holder = [requests]
        dist.broadcast_object_list(holder, src=0)
        return holder[0]

    @staticmethod
    def expected(requests):
        expected = {}
        for request in requests:
            with open(request.path, "rb") as handle:
                data = handle.read()
            start = 0
            for index, size in enumerate(request.sizes):
                expected[(request.id, index)] = data[start:start + size]
                start += size
        return expected

    @staticmethod
    def stream(requests, device="cpu", distribution_group=None, own_communicator=None):
        """Every range in the order it arrived, as (file, index, bytes), and what the inner streamer
        made of the group while it streamed."""
        with DistributedStreamer(distribution_group=distribution_group,
                                 own_communicator=own_communicator) as streamer:
            streamer.stream_files(requests, None, device, True)
            inner = streamer.distributed_streamer
            seen = {
                "is_distributed": streamer.is_distributed,
                "sends_directly": inner.sends_directly,
                "ranks": list(inner.local_group_global_ranks),
                "rank": inner.rank,
                "global_rank": inner.original_group_rank,
                "share": dict(inner.rank_dicts_map),
            }
            got = [(file_id, index, tensor.cpu().numpy().tobytes())
                   for file_id, index, tensor in streamer.get_chunks()]
        seen["held_after_exit"] = inner.distribution_group
        return got, seen

    def assert_still_the_callers(self, group):
        """Not kept, cached or retired by the streamer, and still able to run a collective."""
        self.assertFalse(any(held is group for held in held_by_the_module()))
        total = torch.tensor([self.rank + 1], dtype=torch.int64)
        dist.all_reduce(total, group=group)
        self.assertEqual(total.item(), self.world_size * (self.world_size + 1) // 2)

    def test_1_a_lent_process_group_streams_what_the_streamers_own_group_streams(self):
        requests = self.files([[500] * 10, [1000, 2000, 1], [7] * 30])
        group = lent_group()
        with patch.dict(os.environ, ENV):
            own, _ = self.stream(requests)
            with torch_collectives() as seen:
                lent, state = self.stream(requests, distribution_group=group)

        self.assertTrue(state["is_distributed"])
        self.assertEqual(lent, own, "the same ranges, in the same order, with the same bytes")
        self.assertEqual({(f, i): data for f, i, data in lent}, self.expected(requests))
        self.assertEqual({name for name, _ in seen}, {"broadcast", "all_reduce", "barrier"},
                         "no group was created or destroyed")
        self.assertTrue(all(used is group for _, used in seen), "every collective ran on it")
        self.assertIsNone(state["held_after_exit"])
        self.assert_still_the_callers(group)

    def test_1_membership_and_order_come_from_the_lent_object(self):
        """The members in reverse, under RUNAI_STREAMER_DIST_GLOBAL=1 as well: the share each rank
        reads follows its index in the lent group, not its global rank."""
        requests = self.files([[300] * 8, [128] * 5])
        group = lent_group()
        members = list(reversed(range(self.world_size)))
        lent = RecordingCollectives(group, members)
        with patch.dict(os.environ, {**ENV, "RUNAI_STREAMER_DIST_GLOBAL": "1"}):
            with torch_collectives() as seen:
                got, state = self.stream(requests, distribution_group=lent)

        index = members.index(self.rank)
        self.assertEqual(state["ranks"], members)
        self.assertEqual(state["rank"], index)
        self.assertEqual(state["global_rank"], self.rank)
        span = partition_for_rank(requests, self.world_size, index)
        self.assertEqual(state["share"], {fc.id: d for fc, d in span.partition})
        self.assertEqual({(f, i): data for f, i, data in got}, self.expected(requests))

        names = [call[0] for call in lent.calls]
        self.assertIn("broadcast", names)
        self.assertIn(("all_reduce", dist.ReduceOp.MAX), lent.calls)
        self.assertEqual(lent.calls[-1], ("barrier",), "the stream ends with a barrier on it")
        self.assertTrue(all(used is group for _, used in seen),
                        "nothing ran a collective but the lent object")
        self.assert_still_the_callers(group)

    def test_1_one_lent_group_serves_one_stream_after_another(self):
        """A target model and then its draft, and a streamer reused within one context."""
        first = self.files([[256] * 6])
        group = lent_group()
        with patch.dict(os.environ, ENV), torch_collectives() as seen:
            with DistributedStreamer(distribution_group=group) as streamer:
                for _ in range(2):
                    streamer.stream_files(first, None, "cpu", True)
                    got = {(f, i): t.numpy().tobytes() for f, i, t in streamer.get_chunks()}
                    self.assertEqual(got, self.expected(first))
            again, _ = self.stream(first, distribution_group=group)

        self.assertEqual({(f, i): data for f, i, data in again}, self.expected(first))
        self.assertFalse({"new_group", "destroy_process_group"} & {name for name, _ in seen})
        self.assertEqual([used for name, used in seen if name == "barrier"], [group, group])
        self.assert_still_the_callers(group)

    def test_2_close_the_full_group_before_opening_a_subgroup(self):
        requests = self.files([[32] * 8])
        full = lent_group()
        members = list(range(self.world_size - 1))
        subgroup = dist.new_group(ranks=members, backend="gloo", timeout=LENT_TIMEOUT)
        _LENT.append(subgroup)
        with patch.dict(os.environ, ENV), torch_collectives() as seen:
            self.stream(requests, distribution_group=full)
            if self.rank in members:
                got, _ = self.stream(requests, distribution_group=subgroup)
                self.assertEqual({(f, i): data for f, i, data in got}, self.expected(requests))
        barriers = [group for name, group in seen if name == "barrier"]
        expected = [full, subgroup] if self.rank in members and len(members) > 1 else [full]
        self.assertEqual(barriers, expected)
        self.assert_still_the_callers(full)

    def test_2_own_communicator_uses_only_the_supplied_membership(self):
        requests = self.files([[32] * 16])
        # Interleave the two groups when enough ranks are available.
        count = 2 if self.world_size >= 4 else 1
        parts = [list(range(start, self.world_size, count)) for start in range(count)]
        options = {}
        if "sort_ranks" in inspect.signature(dist.new_group).parameters:
            options["sort_ranks"] = False
            parts = [list(reversed(members)) for members in parts]
        for members in parts:
            group = dist.new_group(ranks=members, backend="gloo", timeout=LENT_TIMEOUT, **options)
            _LENT.append(group)
            if self.rank in members:
                caller = group

        with patch.dict(os.environ, {**ENV, "RUNAI_STREAMER_DIST_GLOBAL": "1"}), \
                torch_collectives() as seen:
            got, state = self.stream(requests, distribution_group=caller, own_communicator=True)

        self.assertTrue(state["is_distributed"])
        self.assertEqual(state["ranks"], parts[self.rank % count])
        self.assertEqual({(f, i): data for f, i, data in got}, self.expected(requests))
        self.assertTrue(all(used is not caller for _, used in seen))
        self.assertEqual([name for name, _ in seen].count("barrier"), 1)
        self.assertIsNone(state["held_after_exit"])
        dist.barrier(group=caller)

    def test_2_singleton_joins_creation_but_reads_locally(self):
        requests = self.files([[32] * 8])
        for members in ([0], list(range(1, self.world_size))):
            group = dist.new_group(ranks=members, backend="gloo", timeout=LENT_TIMEOUT)
            _LENT.append(group)
            if self.rank in members:
                caller = group
        with patch.dict(os.environ, ENV):
            got, state = self.stream(requests, distribution_group=caller, own_communicator=True)
        self.assertEqual(state["is_distributed"], self.rank != 0 and self.world_size > 2)
        self.assertEqual({(f, i): data for f, i, data in got}, self.expected(requests))
        dist.barrier(group=caller)

    def test_2_inconsistent_membership_is_rejected_before_group_creation(self):
        requests = self.files([[32] * 8])
        full = lent_group()
        subset = dist.new_group(ranks=[0], backend="gloo", timeout=LENT_TIMEOUT)
        _LENT.append(subset)
        group = subset if self.rank == 0 else full
        with patch.dict(os.environ, ENV), torch_collectives() as seen:
            with self.assertRaisesRegex(ValueError, "disjoint groups"):
                self.stream(requests, distribution_group=group, own_communicator=True)
        self.assertNotIn("new_group", [name for name, _ in seen])
        self.assert_still_the_callers(full)

    def test_2_a_process_outside_the_group_is_refused(self):
        requests = self.files([[100, 100]])
        only_rank_0 = dist.new_group(ranks=[0], backend="gloo")
        _LENT.append(only_rank_0)
        misplaced = Misplaced(None, list(range(self.world_size)))

        with patch.dict(os.environ, ENV):
            if self.rank == 0:
                # A group of one has no one to distribute to, so its one member reads plainly.
                got, state = self.stream(requests, distribution_group=only_rank_0)
                self.assertFalse(state["is_distributed"])
                self.assertEqual({(f, i): data for f, i, data in got}, self.expected(requests))
            else:
                for own in (None, False, True):
                    with self.subTest(own_communicator=own), \
                            self.assertRaisesRegex(ValueError, f"rank {self.rank} is not a member"):
                        DistributedStreamer(distribution_group=only_rank_0, own_communicator=own)

            with self.assertRaisesRegex(ValueError, f"rank {self.rank} is not a member"):
                self.stream(requests, distribution_group=misplaced)
        self.assertEqual(misplaced.calls, [])

    def test_3_a_lent_nccl_group_sends_from_the_device_ring(self):
        # A REAL DEVICE: the library writes into the device ring, which a host-only runner cannot.
        if not torch.cuda.is_available() or torch.cuda.device_count() < self.world_size:
            self.skipTest("needs a GPU per rank")
        torch.cuda.set_device(self.rank)
        requests = self.files([[4096] * 12, [1000, 3000, 5]])
        process_group = lent_group(backend="nccl")
        for lent in (process_group, SideStreamCollectives(process_group)):
            with self.subTest(lent=type(lent).__name__):
                with patch.dict(os.environ, {"RUNAI_STREAMER_DIST_BUFFER_MIN_BYTESIZE": "0"}), \
                        torch_collectives() as seen:
                    got, state = self.stream(requests, device=f"cuda:{self.rank}",
                                             distribution_group=lent)
                self.assertTrue(state["is_distributed"], "auto distributes a device on a lent group")
                if device_support(f"cuda:{self.rank}") is not None:
                    self.assertTrue(state["sends_directly"], "the ring's own slots are broadcast")
                self.assertEqual({(f, i): data for f, i, data in got}, self.expected(requests))
                self.assertFalse({"new_group", "destroy_process_group"} & {n for n, _ in seen})
                self.assertTrue(all(used is process_group for _, used in seen))

    def test_3_only_the_streamers_device_group_is_used_and_destroyed(self):
        if not torch.cuda.is_available() or torch.cuda.device_count() < self.world_size:
            self.skipTest("needs a GPU per rank")
        torch.cuda.set_device(self.rank)
        requests = self.files([[4096] * 12])
        caller = lent_group(backend="nccl")
        with patch.dict(os.environ, {"RUNAI_STREAMER_DIST_BUFFER_MIN_BYTESIZE": "0"}), \
                torch_collectives() as seen:
            got, state = self.stream(requests, device=f"cuda:{self.rank}",
                                     distribution_group=caller, own_communicator=True)
        self.assertTrue(state["is_distributed"])
        self.assertEqual({(f, i): data for f, i, data in got}, self.expected(requests))
        [temporary] = [group for name, group in seen if name == "destroy_process_group"]
        self.assertIsNot(temporary, caller)
        self.assertTrue(all(group is not caller for _, group in seen))
        self.assertIn(("broadcast", temporary), seen)
        self.assertIn(("barrier", temporary), seen)
        self.assertEqual(dist.get_process_group_ranks(caller), list(range(self.world_size)))

    def test_9_a_failed_stream_leaves_the_lent_group_alone(self):
        """Never destroyed, cached or retired, and no barrier on it after the failure: a peer may be
        gone, and recovering the group is the caller's. The rank left waiting gives up on the lent
        group's own timeout, not on RUNAI_STREAMER_DIST_TIMEOUT."""
        requests = self.files([[100]] * self.world_size)
        group = lent_group(timeout=FAILURE_TIMEOUT)
        if self.rank == 1:
            os.remove(requests[1].path)
        held_before = list(held_by_the_module())

        started = time.monotonic()
        with patch.dict(os.environ, {"RUNAI_STREAMER_DIST": "1", "RUNAI_STREAMER_DIST_TIMEOUT": "600"}), \
                torch_collectives() as seen:
            with self.assertRaises(Exception):
                with DistributedStreamer(distribution_group=group) as streamer:
                    inner = streamer.distributed_streamer
                    streamer.stream_files(requests, None, "cpu", True)
                    for _ in streamer.get_chunks():
                        pass
        elapsed = time.monotonic() - started

        self.assertLess(elapsed, 120, "the stream waited on RUNAI_STREAMER_DIST_TIMEOUT")
        self.assertIsNone(inner.distribution_group)
        self.assertEqual({name for name, _ in seen} - {"broadcast", "all_reduce"}, set(),
                         "no barrier, and no group created or destroyed")
        self.assertTrue(all(used is group for _, used in seen))
        self.assertFalse(any(held is group for held in held_by_the_module()))
        self.assertEqual(held_by_the_module(), held_before, "the streamer's own groups are untouched")


if __name__ == '__main__':
    unittest.main()
