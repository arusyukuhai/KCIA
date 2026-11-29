"""Shared elastic RTC payload admission (one trainer, one event loop).

Reserve announced *uncompressed* size before assembly. Completed transport
queues use the same budget; the synchronous end->queue handoff has no await.
The independent AsyncInboundPipeline bounds subsequent verification work.
This is not a cap on process RSS or aiortc/Snapshot/carry allocations.
"""
from __future__ import annotations

import asyncio


class ReceiveBudget:
    def __init__(self, limit: int):
        if type(limit) is not int or limit <= 0:
            raise ValueError('receive budget must be positive bytes')
        self.limit = limit
        self.used = 0
        self.peak = 0
        self.rejected = 0
        self.expired = 0

    def reserve(self, size: int) -> bool:
        if size <= 0 or self.used + size > self.limit:
            self.rejected += 1
            return False
        self.used += size
        self.peak = max(self.peak, self.used)
        return True

    def release(self, size: int) -> None:
        if not 0 < size <= self.used:
            raise RuntimeError('receive budget accounting underflow')
        self.used -= size


class BudgetedReceiveQueue(asyncio.Queue):
    """Charge only bytes currently owned by the transport queue."""
    def __init__(self, budget: ReceiveBudget, maxsize: int = 8):
        super().__init__(maxsize=maxsize)
        self.budget = budget

    def put_nowait(self, item):
        if not isinstance(item, bytes):
            raise TypeError('elastic receive queue requires bytes')
        if self.full() or not self.budget.reserve(len(item)):
            raise asyncio.QueueFull
        try:
            super().put_nowait(item)
        except BaseException:
            self.budget.release(len(item))
            raise

    def get_nowait(self):
        item = super().get_nowait()
        self.budget.release(len(item))
        return item

    def discard(self):
        while not self.empty():
            self.get_nowait()
            self.task_done()
