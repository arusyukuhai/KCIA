"""Bounded, optional TURN-only probes after repeated short authenticated drops.

RTC consent failure can be caused by a broken direct NAT mapping, *or* local
scheduler starvation. A relay is not always faster or accessible. Never change
paths on one loss, never downgrade authentication, and let direct ICE remain the
default unless KCIA_RTC_RELAY_FALLBACK=1 is explicitly set.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetryPath:
    recent_direct_drops: int = 0
    last_direct_drop: float = 0.0
    relay_cooldown_until: float = 0.0
    prefer_relay: bool = False

    def disconnected(self, *, now: float, authenticated_seconds: float,
                     was_relay: bool) -> None:
        # No authenticated HELLO -> not evidence about direct path health.
        if authenticated_seconds <= 0:
            return
        if was_relay:
            if authenticated_seconds >= 120:
                self.prefer_relay = True
            else:
                # A failed relay is worse than a flaky direct path. Try direct
                # again, and do not loop in relay-only negotiations.
                self.prefer_relay = False
                self.relay_cooldown_until = now + 300.0
            self.recent_direct_drops = 0
            return
        if authenticated_seconds <= 90:
            if now - self.last_direct_drop > 300:
                self.recent_direct_drops = 0
            self.recent_direct_drops = min(6, self.recent_direct_drops + 1)
            self.last_direct_drop = now
        else:
            self.recent_direct_drops = 0

    def next_relay(self, *, now: float, enabled: bool) -> bool:
        if not enabled:
            return False
        if self.prefer_relay:
            return True
        if self.recent_direct_drops < 3 or now < self.relay_cooldown_until:
            return False
        # Exactly one experiment per five minutes unless it demonstrates
        # stable authenticated uptime. Avoid replacing a busy direct link.
        self.recent_direct_drops = 0
        self.relay_cooldown_until = now + 300.0
        return True
