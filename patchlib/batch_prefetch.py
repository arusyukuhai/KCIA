"""Single batch of CPU/network input prefetch; never concurrently advance an iterator.

The previous iterator's next() finishes before another one begins. This keeps
streaming Parquet generators thread-safe and keeps the memory bound to one
additional batch. No persistent training state is stored here.
"""
from __future__ import annotations
import asyncio
import logging
import threading


class OneAheadBatches:
    def __init__(self, iterator):
        self.iterator = iterator
        self._pending = None
        self._closed = False
        self._consumer = asyncio.Lock()
        self._state = threading.Lock()
        self._reading = False

    @staticmethod
    def _close_iterator(iterator):
        close = getattr(iterator, 'close', None)
        if callable(close):
            try:
                close()
            except Exception:
                logging.getLogger(__name__).warning(
                    'training dataset close failed', exc_info=True)

    def _next(self):
        with self._state:
            if self._closed:
                raise RuntimeError('training batch prefetcher was closed')
            self._reading = True
            iterator = self.iterator
        try:
            try:
                return next(iterator)
            except StopIteration as exc:
                raise RuntimeError('training dataset exhausted; configure repetition or finite rounds') from exc
        finally:
            # A blocking next() cannot be cancelled by asyncio. The owner of
            # that read also closes the generator if shutdown was requested.
            with self._state:
                self._reading = False
                closing = self._closed
                if closing:
                    self.iterator = None
            if closing:
                self._close_iterator(iterator)

    def start(self):
        if self._closed:
            raise RuntimeError('training batch prefetcher was closed')
        if self._pending is None:
            self._pending = asyncio.create_task(asyncio.to_thread(self._next),
                                                 name='kcia-next-batch')

    async def get(self):
        # Multiple consumers must not receive the same prefetched batch.
        async with self._consumer:
            self.start()
            task = self._pending
            try:
                result = await asyncio.shield(task)
                if self._closed:
                    raise RuntimeError('training batch prefetcher was closed')
                if self._pending is task:
                    self._pending = None
                return result
            except asyncio.CancelledError:
                # A cancelled consumer must not lose a successfully fetched row.
                if task.cancelled() and self._pending is task:
                    self._pending = None
                raise
            except BaseException:
                if self._pending is task:
                    self._pending = None
                raise

    async def close(self):
        with self._state:
            if self._closed:
                return
            self._closed = True
            iterator = None
            if not self._reading:
                iterator, self.iterator = self.iterator, None
        task, self._pending = self._pending, None
        if task is not None:
            # Retrieve errors without retaining a completed result in self.
            task.add_done_callback(lambda done: done.exception() if not done.cancelled() else None)
        if iterator is not None:
            # Idle or not-yet-started reads cannot race this close: _next
            # checks _closed under the same state lock before taking ownership.
            await asyncio.to_thread(self._close_iterator, iterator)
