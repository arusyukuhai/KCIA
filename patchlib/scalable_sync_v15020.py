"""Optional low-communication controls for certified KCIA rooms.

An honest sender's signed causal frontier is only an optimization hint; it is
NEVER proof of authority or a substitute for event signature verification.
Per-receiver mixing factors are stored next to original signed wires for exact
crash replay. No events are silently omitted from durable anti-entropy.
"""
from __future__ import annotations
import math
from typing import Sequence


def partial_target_indices(group_count: int, fraction: float, next_seq: int) -> tuple[int, ...] | None:
    """Rotate a fixed-size, sparse target window on each local event.

    None means a full update and therefore preserves legacy wire compatibility.
    The choice is made at the *beginning* of a training block, not after it.
    """
    if (type(group_count) is not int or group_count < 1 or
        not isinstance(fraction, (float, int)) or not math.isfinite(fraction) or
        not 0 < fraction <= 1 or type(next_seq) is not int or next_seq < 1):
        raise ValueError('invalid sparse LoHA target selector')
    k = max(1, math.ceil(group_count * fraction))
    if k == group_count:
        return None
    offset = ((next_seq - 1) * k) % group_count
    return tuple(sorted((offset + i) % group_count for i in range(k)))


def apply_training_mask(adapter, selected: Sequence[int] | None) -> None:
    """Freeze excluded local factors; do not train data that will be discarded."""
    if selected is not None and (tuple(sorted(set(selected))) != tuple(selected) or
                                 any(type(i) is not int or i < 0 or i >= len(adapter.groups) for i in selected)):
        raise ValueError('invalid target indices')
    enabled = set(selected) if selected is not None else None
    with adapter.lock:
        for i, group in enumerate(adapter.groups):
            for part in group.overlay.local.parts:
                active=enabled is None or i in enabled
                part.requires_grad_(active)
                if not active:
                    # Optimizers use grad, not requires_grad, to decide whether
                    # to update moments and apply decoupled weight decay.
                    part.grad=None


def staleness_weight(*, frontier: Sequence[tuple[str, int]], own_peer: str,
                     latest_local_seq: int, half_life: float) -> float:
    """Use signed observed own-origin prefix; neutral for unknown peers.

    A dishonest source may exaggerate its view; authentication remains separate
    and malicious-gradient detection must NOT rely on this advisory coefficient.
    """
    if not math.isfinite(half_life) or half_life < 0:
        raise ValueError('invalid staleness half-life')
    if half_life == 0:
        return 1.0
    seen = next((seq for peer, seq in frontier if peer == own_peer), None)
    if seen is None:
        return 1.0  # unknown is NOT automatically ancient
    age = max(0, latest_local_seq - seen)
    return max(0.0625, min(1.0, 2.0 ** (-age / half_life)))


def validate_mix_weight(value: float) -> float:
    if type(value) not in (float, int) or not math.isfinite(value) or not 0.0625 <= value <= 1.0:
        raise ValueError('invalid persistent signed-event mixing weight')
    return float(value)
