"""Bounded and ordered CPU/network input pipeline for HF PPO/SFT rows.

Prefetches *data only*. Never evaluates or samples the actor outside the adapter
lock: old policy log-probabilities cannot become stale before the step starts.
"""
from __future__ import annotations

import queue
import threading
import time

_EMPTY = object()


class PrefetchedRows:
    """Single daemon producer, max two validated rows, ordered error delivery.

    The Hub iterator is owned exclusively by the producer. A blocked upstream
    network request may survive close until the transport times out; close must
    not block local trainer shutdown or issue an unsafe cross-thread iterator
    mutation. Exceptions propagate on the same next() they would without
    prefetch, preserving fail-closed training behavior.
    """
    def __init__(self, source, *, capacity=2, read_timeout=120.0):
        if type(capacity) is not int or not 1<=capacity<=8:
            raise ValueError('prefetch capacity must be 1..8')
        if not isinstance(read_timeout,(int,float)) or not 0.01<=read_timeout<=3600:
            raise ValueError('prefetch read timeout must be .01..3600 seconds')
        self.read_timeout=float(read_timeout)
        self.source=source
        self.queue=queue.Queue(maxsize=capacity)
        self.stop=threading.Event()
        self.closed=False
        self._peeked=_EMPTY
        self._consumer=threading.RLock()
        self._state=threading.Lock()
        self.worker=threading.Thread(target=self._produce,name='kcia-hub-prefetch',daemon=True)
        self.worker.start()

    def _produce(self):
        try:
            while not self.stop.is_set():
                try:
                    item=(True,self.source.next())
                except Exception as exc:
                    item=(False,exc)
                while not self.stop.is_set():
                    try:
                        self.queue.put(item,timeout=.1)
                        break
                    except queue.Full:
                        pass
                if not item[0]:
                    break
        finally:
            # Keep one owning thread for dataset.close even under failure.
            try:self.source.close()
            except Exception:pass
            # close() may drain just before a blocked queue.put() succeeds.
            # Drain again after the producer can no longer publish a row.
            if self.stop.is_set():
                self._discard_queue()

    def _discard_queue(self):
        while True:
            try:self.queue.get_nowait()
            except queue.Empty:return

    def peek(self):
        """Validate one row early without losing it from the training stream."""
        with self._consumer:
            with self._state:
                if self.closed:
                    raise RuntimeError('Dataset prefetcher was closed')
                if self._peeked is not _EMPTY:
                    return self._peeked
            row=self._next()
            with self._state:
                if self.closed:
                    raise RuntimeError('Dataset prefetcher was closed')
                self._peeked=row
                return row

    def next(self):
        with self._consumer:
            return self._next()

    def _next(self):
        with self._state:
            if self.closed:
                raise RuntimeError('Dataset prefetcher was closed')
            if self._peeked is not _EMPTY:
                result=self._peeked
                self._peeked=_EMPTY
                return result
        deadline=time.monotonic()+self.read_timeout
        while True:
            if self.closed:
                raise RuntimeError('Dataset prefetcher was closed')
            remaining=deadline-time.monotonic()
            if remaining<=0:
                self.close()
                raise TimeoutError('Hub dataset prefetch stalled; check network, resume the trainer from its last durable checkpoint')
            try:
                valid,result=self.queue.get(timeout=min(.05,remaining))
                break
            except queue.Empty:
                continue
        if self.closed:
            raise RuntimeError('Dataset prefetcher was closed')
        if not valid:
            self.close()
            raise result
        return result

    def close(self):
        with self._state:
            self.closed=True
            self._peeked=_EMPTY
            self.stop.set()
        self._discard_queue()
        # Do not block on a hung remote dataset read during shutdown.
        self.worker.join(timeout=.05)
        self._discard_queue()
