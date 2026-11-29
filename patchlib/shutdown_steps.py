"""Ordered, best-effort terminal cleanup on the owning event-loop thread."""
from __future__ import annotations

import asyncio
import inspect


class ShutdownSteps:
    def __init__(self, logger):
        self.logger = logger
        self.failures = []

    async def run(self, label, action, *args, optional=False, **kwargs):
        try:
            result = action(*args, **kwargs)
            if inspect.isawaitable(result):
                await result
        except (Exception, asyncio.CancelledError) as exc:
            self.logger.error('shutdown %s failed: %s: %s', label,
                              type(exc).__name__, exc)
            if not optional:
                self.failures.append(label)

    async def join(self, label, tasks, *, cancel=False):
        tasks = tuple(task for task in tasks if task is not None)
        if cancel:
            for task in tasks:
                if not task.done():
                    task.cancel()
        if tasks:
            results = await asyncio.gather(*tasks, return_exceptions=True)
            for result in results:
                if isinstance(result, Exception):
                    self.logger.error('shutdown %s task failed: %s', label, result)
                    self.failures.append(label)

    def finish(self, *, exceptional_exit):
        if self.failures and not exceptional_exit:
            raise RuntimeError('KCIA shutdown failed: ' + ', '.join(self.failures))
