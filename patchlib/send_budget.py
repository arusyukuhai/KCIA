"""Trainer-wide logical payload reservations for elastic gossip.

One event loop owns the counters. Identical immutable bytes are charged once
across speculative queues and active sends; NEED reads and aggregate scratch
have separate bounded pools so queued fanout cannot starve durable repair.
These are payload budgets, not a process RSS cap (SQLite, allocator, codec
scratch, SCTP, snapshot and model buffers have independent costs).
"""
from __future__ import annotations

import asyncio

MIB = 1024**2


def payload(item):
    data = getattr(item, 'data', item)
    if not isinstance(data, bytes) or not data:
        raise TypeError('send queue requires nonempty immutable bytes')
    return data


class SendBudget:
    def __init__(self, limit: int, *, workspace_limit: int | None = None):
        if type(limit) is not int or limit <= 0:
            raise ValueError('send budget must be positive bytes')
        self.limit = limit
        self.workspace_limit = (min(129*MIB, max(MIB, 2*limit+MIB))
                                if workspace_limit is None else workspace_limit)
        if type(self.workspace_limit) is not int or self.workspace_limit < 0:
            raise ValueError('invalid aggregate workspace limit')
        self.used = self.peak = self.repair = self.repair_peak = 0
        self.workspace = self.workspace_peak = self.rejected = 0
        self._refs = {}  # identity -> [strong bytes reference, owner count]

    def reserve(self, item) -> bool:
        data = payload(item)
        key = id(data)
        ref = self._refs.get(key)
        if ref is not None:
            ref[1] += 1
            return True
        if self.used + len(data) > self.limit:
            self.rejected += 1
            return False
        self._refs[key] = [data, 1]
        self.used += len(data)
        self.peak = max(self.peak, self.used)
        return True

    def release(self, item):
        data = payload(item)
        ref = self._refs[id(data)]
        ref[1] -= 1
        if ref[1] == 0:
            del self._refs[id(data)]
            self.used -= len(data)

    def reserve_repair(self, size):
        if not 0 < size <= self.limit or self.repair + size > self.limit:
            return False
        self.repair += size
        self.repair_peak = max(self.repair_peak, self.repair)
        return True

    def release_repair(self, size):
        if not 0 < size <= self.repair:
            raise RuntimeError('repair budget accounting underflow')
        self.repair -= size

    def reserve_workspace(self, size):
        if not 0 < size <= self.workspace_limit or self.workspace+size > self.workspace_limit:
            return False
        self.workspace += size
        self.workspace_peak = max(self.workspace_peak, self.workspace)
        return True

    def release_workspace(self, size):
        if not 0 < size <= self.workspace:
            raise RuntimeError('workspace accounting underflow')
        self.workspace -= size


class BudgetedSendQueue(asyncio.Queue):
    """A queue reservation transfers to the pump until finish(), not get()."""
    def __init__(self, budget, maxsize=3, *, max_bytes=None):
        super().__init__(maxsize=maxsize)
        self.budget = budget
        self.max_bytes = budget.limit if max_bytes is None else max_bytes
        self.retired = False

    def put_nowait(self, item):
        if self.retired or self.full() or len(payload(item)) > self.max_bytes:
            raise asyncio.QueueFull
        if not self.budget.reserve(item):
            raise asyncio.QueueFull
        try:
            super().put_nowait(item)
        except BaseException:
            self.budget.release(item)
            raise

    def peek(self):
        if self.empty():
            raise asyncio.QueueEmpty
        return self._queue[0]

    def take(self):
        return super().get_nowait()

    def finish(self, item):
        self.budget.release(item)
        self.task_done()

    def get_nowait(self):
        # Preserve the standard Queue API for non-pump callers: ownership of
        # externally retrieved data leaves this queue immediately.
        item = self.take()
        self.budget.release(item)
        return item

    def discard(self, *, retire=False):
        if retire:
            self.retired = True
        while not self.empty():
            self.finish(self.take())
