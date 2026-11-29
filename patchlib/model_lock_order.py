"""Async gates for loop-owned auxiliary journals and resident model workers.

Acquire critic before inbound whenever both are required. Actor-only workers
never wait for critic while owning inbound. SQLite writes stay on their owner
thread; only wait for their model-lock boundary asynchronously.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from .mps_runtime_v91 import await_worker_boundary


@asynccontextmanager
async def auxiliary_model_fence(critic_lock, inbound_lock):
    """Prevent loop-side adapter.lock acquisition while actor apply is live."""
    async with critic_lock:
        async with inbound_lock:
            yield


async def await_live_eval_worker(task, cancelled):
    """Signal cooperative cancellation but retain fences until the worker exits."""
    try:
        return await asyncio.shield(task)
    except asyncio.CancelledError:
        cancelled.set()
        try:
            await await_worker_boundary(task)
        except (asyncio.CancelledError, Exception):
            pass  # preserve the original cancellation, not the worker error
        raise
