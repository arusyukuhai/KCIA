"""Local trainer bulk-egress bandwidth budget; no wire-format or journal changes.

All ElasticNode patch, snapshot and Genesis streams in one trainer share a payload scheduler.  Per-link
AIMD remains responsible for path-local SCTP congestion.  The scheduler is not
an estimator of a TURN server's total capacity or a remote delivery ACK.
"""
from __future__ import annotations

import asyncio
import math
import os

MIB = 1024**2


def _env_float(name, default, minimum, maximum):
    value = float(os.environ.get(name, str(default)))
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise ValueError(f'{name} must be {minimum}..{maximum}')
    return value


class GossipBudget:
    """Aggregate egress pacing, shared only inside one event loop.

    Charge each successfully enqueued payload frame synchronously; wait at
    burst boundaries. This is a sustained payload rate, not an NIC rate.
    Optional aggregate AIMD and background shaping are enabled by auto.
    """
    def __init__(self, mib_per_second=None, *, max_links=8):
        name = ('KCIA_EGRESS_TOTAL_MIB' if 'KCIA_EGRESS_TOTAL_MIB' in os.environ
                else 'KCIA_GOSSIP_TOTAL_MIB')
        raw = os.environ.get(name, '32') if mib_per_second is None else mib_per_second
        self.auto = isinstance(raw, str) and raw.strip().lower() == 'auto'
        rate = (_env_float('KCIA_EGRESS_MAX_MIB', 32, .25, 256) if self.auto
                else float(raw))
        if not math.isfinite(rate) or not .25 <= rate <= 256:
            raise ValueError('gossip total rate must be auto or .25..256 MiB/s')
        self.max_bytes_per_second = rate * MIB
        self.min_bytes_per_second = min(rate, 1) * MIB
        self.bytes_per_second = min(rate, 8) * MIB if self.auto else rate * MIB
        self.background_next_at = 0.0
        self.last_gossip = float('-inf')
        self._sample_start = None
        self._sample_bytes = 0
        self._samples = {}
        self.max_links = max(1, int(max_links))
        self.charged_bytes = 0
        self.traffic_bytes = {k: 0 for k in ('gossip', 'snapshot', 'genesis')}
        self.waiters = 0
        self.next_at = 0.0

    def reserve(self, size, *, traffic='gossip'):
        """Charge already-enqueued payload before any cancellable wait.

        No await between reading/updating next_at: callers share one loop.
        A cancelled sender still consumed bandwidth; its time debt remains.
        """
        if traffic not in self.traffic_bytes:
            raise ValueError('unknown bulk traffic class')
        now = asyncio.get_running_loop().time()
        if size <= 0:
            return now
        self.next_at = max(now, self.next_at) + size / self.bytes_per_second
        self.charged_bytes += size
        self.traffic_bytes[traffic] += size
        if self.auto:
            if traffic == 'gossip':
                self.last_gossip = now
            elif now - self.last_gossip <= 2.0:
                # Snapshot and Genesis share this background ceiling, rather
                # than each taking half. Idle gossip leaves the full budget.
                self.background_next_at = (max(now, self.background_next_at)
                                           + size / (.5 * self.bytes_per_second))
                return max(self.next_at, self.background_next_at)
        return self.next_at

    def feedback(self, peer, *, buffered, waited, window=256*1024):
        if not self.auto or peer is None:
            return
        now = asyncio.get_running_loop().time()
        if self._sample_start is None or now - self._sample_start > 5.0:
            self._sample_start = now
            self._sample_bytes = self.charged_bytes
            self._samples.clear()
        # Only distinct peers count; multiple channels on one peer are not
        # independent evidence. Congestion wins within each observation epoch.
        sample = (1 if waited > .035 or buffered >= 2 * window else
                  -1 if buffered <= window // 4 and waited < .005 else 0)
        if peer in self._samples or len(self._samples) < self.max_links:
            previous = self._samples.get(peer, 0)
            self._samples[peer] = 1 if 1 in (previous, sample) else sample
        elapsed = now - self._sample_start
        if elapsed < 2.0:
            return
        utilization = ((self.charged_bytes - self._sample_bytes) /
                       (elapsed * self.bytes_per_second))
        congested = sum(v == 1 for v in self._samples.values())
        healthy = sum(v == -1 for v in self._samples.values())
        if congested >= 2 and utilization >= .5:
            self.bytes_per_second = max(self.min_bytes_per_second, self.bytes_per_second * .75)
        elif not congested and healthy >= 2 and utilization >= .75:
            self.bytes_per_second = min(self.max_bytes_per_second, self.bytes_per_second * 1.2)
        self._sample_start = now
        self._sample_bytes = self.charged_bytes
        self._samples.clear()

    async def wait_until(self, deadline):
        self.waiters += 1
        try:
            await asyncio.sleep(max(0., deadline - asyncio.get_running_loop().time()))
        finally:
            self.waiters -= 1

    async def pace(self, size, *, traffic='gossip'):
        if size > 0:
            await self.wait_until(self.reserve(size, traffic=traffic))

    def link(self, pacer, *, traffic='gossip', peer=None):
        if traffic not in self.traffic_bytes:
            raise ValueError('unknown bulk traffic class')
        return GossipLinkPacer(self, pacer, traffic=traffic, peer=peer)


class GossipLinkPacer:
    """Apply both the per-path pacer and the trainer-wide budget."""
    def __init__(self, budget, pacer, *, traffic='gossip', peer=None):
        self.budget, self.path = budget, pacer
        self.traffic = traffic
        self.peer = peer
        self.burst_bytes = 256 * 1024

    def __getattr__(self, name):
        return getattr(self.path, name)

    def feedback(self, **sample):
        feedback = getattr(self.path, 'feedback', None)
        if feedback is not None:
            feedback(**sample)
        self.budget.feedback(self.peer, **sample)

    async def pace(self, size):
        # Independent delays run concurrently: take the tighter rate, rather
        # than adding two rate-limiter sleeps to every burst.
        if size <= 0:
            return
        deadline = self.charge(size)
        await self.pace_charged(size, deadline)

    def charge(self, size):
        return self.budget.reserve(size, traffic=self.traffic)

    async def pace_charged(self, size, deadline):
        await asyncio.gather(self.path.pace(size), self.budget.wait_until(deadline))

    @property
    def conservative_rate(self):
        local = min(self.path.bytes_per_second, .25 * MIB) if hasattr(self.path, 'auto') else self.path.bytes_per_second
        aggregate = (self.budget.min_bytes_per_second if self.budget.auto
                     else self.budget.bytes_per_second)
        return min(local, aggregate / self.budget.max_links)


def queued_payload_bytes(queue):
    return sum(len(getattr(item, 'data', item)) for item in queue._queue)


def allow_speculative_push(node, size, *, shortcut=False):
    """Keep the backbone, defer redundant shortcuts under pressure.

    Only use the congestion policy for peers with frontier repair capability.
    Even without it, an ordinary full queue is handled by existing inventory.
    One large wire may enter an empty queue (bounded by existing event limit).
    """
    queued = queued_payload_bytes(node.outgoing)
    if node.outgoing.full() or (queued and queued + size > node.gossip_queue_bytes):
        return False
    if shortcut and node.remote_supports_frontier:
        ch = node._channel
        if (node.requested_events or queued or
                (ch is not None and ch.bufferedAmount >= node.gossip_window // 2)):
            return False
        pacer = getattr(node, 'gossip_pacer', None)
        if pacer is not None and hasattr(pacer, 'auto') and pacer.bytes_per_second < 2 * MIB:
            return False
    return True


def queue_budget():
    return int(_env_float('KCIA_GOSSIP_QUEUE_MIB', 128, 16, 1024) * MIB)
