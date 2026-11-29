"""Explicit ownership of resources acquired before the training loop starts."""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from functools import wraps
import logging
import sys

from .mps_runtime_v91 import await_worker_boundary
from .shutdown_steps import ShutdownSteps

log = logging.getLogger(__name__)
_current = ContextVar('kcia_startup_scope')


class StartupScope:
    def __init__(self):
        self.actions = []
        self.always = []

    def defer(self, label, action, *, priority=0, always=False):
        (self.always if always else self.actions).append((priority, label, action))

    def own(self, label, resource, *, priority=0, always=False):
        close = getattr(resource, 'close', None)
        if callable(close):
            self.defer(label, close, priority=priority, always=always)
        return resource

    def handoff(self):
        # The established runtime teardown now owns these resources.
        self.actions.clear()

    async def close(self, *, exceptional_exit):
        steps = ShutdownSteps(log)
        actions = self.actions + self.always
        self.actions = []
        self.always = []
        # Higher priority first; reverse acquisition order within a priority.
        for _, label, action in sorted(reversed(actions), key=lambda x: -x[0]):
            await steps.run(label, action)
        steps.finish(exceptional_exit=exceptional_exit)


def startup_scope():
    return _current.get()


def guard_startup(func):
    @wraps(func)
    async def wrapped(*args, **kwargs):
        scope = StartupScope()
        token = _current.set(scope)
        try:
            return await func(*args, **kwargs)
        finally:
            exceptional = sys.exc_info()[1] is not None
            try:
                await await_worker_boundary(asyncio.create_task(
                    scope.close(exceptional_exit=exceptional), name='kcia-startup-cleanup'))
            except asyncio.CancelledError:
                if not exceptional:
                    raise
            except Exception:
                if not exceptional:
                    raise
                log.exception('startup cleanup failed while handling another error')
            finally:
                _current.reset(token)
    return wrapped
