"""Bounded transport-source quarantine for demonstrably invalid signed updates.

The quota is PER TRANSPORT HOP, not the Ed25519 origin: a peer may relay
another party's signed bytes.  Invalid wires are never ACKed, journaled,
forwarded, or applied. A verified but undesirable gradient is not distinguishable
from a valid one without a deterministic shared validation policy.
"""
from __future__ import annotations

import logging
import math
import time
from collections import OrderedDict

log = logging.getLogger('kcia.inbound_safety')


class InboundQuarantine:
    def __init__(self, *, strikes=3, window_seconds=300., ban_seconds=600.,
                 max_sources=2048, clock=None):
        if (type(strikes) is not int or strikes < 1 or
                type(max_sources) is not int or max_sources < 1 or
                any(isinstance(v, bool) or not isinstance(v, (int, float)) or
                    not math.isfinite(v) or v <= 0
                    for v in (window_seconds, ban_seconds))):
            raise ValueError('invalid quarantine policy')
        self.strikes = strikes
        self.window_seconds = float(window_seconds)
        self.ban_seconds = float(ban_seconds)
        self.max_sources = max_sources
        self.clock = clock if clock is not None else time.monotonic
        self._sources: OrderedDict[str, tuple[int, float, float]] = OrderedDict()
        self.rejected = 0
        self.quarantined = 0
        self.dropped = 0

    def blocked(self, source: str) -> bool:
        now = self.clock()
        item = self._sources.get(source)
        if item is None:
            return False
        count, first, until = item
        if until > now:
            self.dropped += 1
            return True
        if until or now - first > self.window_seconds:
            self._sources.pop(source, None)
        return False

    def reject(self, source: str, reason: Exception | str):
        now = self.clock()
        self.rejected += 1
        previous = self._sources.get(source)
        count, first, until = previous if previous else (0, now, 0.)
        if now - first > self.window_seconds:
            count, first = 0, now
        count += 1
        if count >= self.strikes:
            until = now + self.ban_seconds
            self.quarantined += 1
        self._sources[source] = (count, first, until)
        self._sources.move_to_end(source)
        if len(self._sources) > self.max_sources:
            self._sources.popitem(last=False)
        # Bounded diagnostic text; untrusted payloads must not flood logs.
        # Strip line breaks and terminal controls in untrusted diagnostics;
        # a malicious peer must not forge subsequent server log entries.
        safe_source = ''.join(ch if ch.isprintable() else ' ' for ch in str(source))[:64]
        safe_reason = ''.join(ch if ch.isprintable() else ' ' for ch in str(reason))[:180]
        log.warning('REJECT signed update relay=%s strikes=%d quarantined=%s reason=%s',
                    safe_source, count, until > now, safe_reason)
