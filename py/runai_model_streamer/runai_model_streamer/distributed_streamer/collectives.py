# SPDX-FileCopyrightText: Copyright (c) 2026 G-Research
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
from typing import Any, List, Protocol, runtime_checkable

import torch
import torch.distributed as dist


class Pending(Protocol):
    """A broadcast that was posted and may still be running."""

    def wait(self) -> Any:
        """Make the current stream wait for the transfer, as torch's Work.wait() does for NCCL. A
        group with no streams, such as gloo, may block the host instead."""


@runtime_checkable
class Collectives(Protocol):
    """Every collective distributed streaming runs on its distribution group.

    A source rank is an index into ranks(), never a global rank. Every member makes the same calls
    in the same order, from the thread that consumes the stream."""

    def ranks(self) -> List[int]:
        """The global ranks of the members, in group order."""

    def rank(self) -> int:
        """This process's index in ranks()."""

    def broadcast(self, tensor: torch.Tensor, src: int) -> Pending:
        """Send tensor from member src to every other member, ordered after the work already queued
        on the current stream. Its memory stays reserved for the transfer until it ends, as torch's
        NCCL group keeps it by recording the tensor on its own stream: on an error path the streamer
        drops its buffers without waiting."""

    def all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp) -> None:
        """Reduce tensor in place, complete for the current stream on return."""

    def barrier(self) -> None:
        """Return once every member has called it."""


class ProcessGroupCollectives:
    """Collectives over a torch process group, whose members are given by their global ranks."""

    def __init__(self, process_group: dist.ProcessGroup, ranks: List[int]) -> None:
        self.process_group = process_group
        self._ranks = list(ranks)

    def ranks(self) -> List[int]:
        return list(self._ranks)

    def rank(self) -> int:
        return dist.get_rank(group=self.process_group)

    def broadcast(self, tensor: torch.Tensor, src: int) -> Pending:
        return dist.broadcast(tensor, self._ranks[src], group=self.process_group, async_op=True)

    def all_reduce(self, tensor: torch.Tensor, op: dist.ReduceOp) -> None:
        dist.all_reduce(tensor, op=op, group=self.process_group)

    def barrier(self) -> None:
        dist.barrier(group=self.process_group)


def lent_collectives(group: Any) -> Collectives:
    """A caller's distribution_group as Collectives: a torch ProcessGroup, or an object that already
    has them. Raises unless this process is one of its members."""
    if group is dist.GroupMember.NON_GROUP_MEMBER:
        raise ValueError(
            f"rank {dist.get_rank()} is not a member of distribution_group: it is the value "
            f"torch.distributed.new_group returns to the ranks it leaves out"
        )
    if isinstance(group, dist.ProcessGroup):
        collectives = ProcessGroupCollectives(group, dist.get_process_group_ranks(group))
    elif isinstance(group, Collectives):
        collectives = group
    else:
        raise TypeError(
            f"distribution_group must be a torch.distributed.ProcessGroup or have the methods "
            f"ranks, rank, broadcast, all_reduce and barrier, and {type(group).__name__} does not"
        )
    _check_membership(collectives)
    return collectives


def _check_membership(collectives: Collectives) -> None:
    ranks = collectives.ranks()
    index = collectives.rank()
    me = dist.get_rank() if dist.is_initialized() else None
    if not 0 <= index < len(ranks) or (me is not None and ranks[index] != me):
        raise ValueError(
            f"rank {me} is not a member of distribution_group: its members are {ranks}, and it "
            f"places this process at index {index}"
        )
