"""Bounded non-authoritative RAM diagnostics and soft-pressure reclamation.

This module NEVER mutates training factors, signed events, journal state or
unsealed gradients.  It can only reclaim unreachable Python objects and unused
Torch caching allocator blocks.  In particular, it cannot solve a model whose
live tensors intrinsically exceed physical RAM.
"""
from __future__ import annotations

import gc
import time

_MIB = 1024 * 1024


def memory_snapshot(guard, *, torch_module=None, device='cpu') -> dict:
    """Read the CURRENT process and host/cgroup usage, not a static startup cap."""
    proc = getattr(guard, '_process', None)
    try:
        rss = int(proc.memory_info().rss) if proc is not None else 0
    except (OSError, ValueError, AttributeError):
        rss = 0
    available = guard._available_bytes() if getattr(guard, '_memory', None) is not None else None
    report = {'rss_bytes': rss, 'rss_budget_bytes': int(getattr(guard, 'max_rss_bytes', 0)),
              'available_bytes': available, 'device_allocated_bytes': None,
              'device_driver_bytes': None, 'device_budget_bytes': None}
    if torch_module is not None:
        try:
            if str(device).startswith('mps'):
                report['device_allocated_bytes'] = int(torch_module.mps.current_allocated_memory())
                report['device_driver_bytes'] = int(torch_module.mps.driver_allocated_memory())
                maximum=getattr(torch_module.mps,'recommended_max_memory',None)
                if callable(maximum):
                    recommended=int(maximum())
                    fraction=float(getattr(getattr(guard,'policy',None),'gpu_memory_fraction',0.8))
                    if recommended > 0:
                        report['device_budget_bytes']=int(recommended*fraction)
            elif str(device).startswith('cuda'):
                report['device_allocated_bytes'] = int(torch_module.cuda.memory_allocated(device))
                report['device_driver_bytes'] = int(torch_module.cuda.memory_reserved(device))
        except (RuntimeError, AttributeError, OSError):
            pass
    return report


def soft_pressure(snapshot: dict, *, reserve_bytes=384 * _MIB) -> bool:
    """Protect both host RSS and the MPS driver's cached allocations.

    MPS uses unified RAM, but RSS does not reliably include cached Metal
    allocations.  An idle 600 MiB tensor footprint can retain 3 GiB in
    driver blocks and cause the *next* backward to hit the GPU waterline.
    """
    rss, limit = snapshot['rss_bytes'], snapshot['rss_budget_bytes']
    avail = snapshot['available_bytes']
    driver=snapshot.get('device_driver_bytes')
    allocated=snapshot.get('device_allocated_bytes')
    budget=snapshot.get('device_budget_bytes')
    mps_cache_pressure=bool(budget and driver is not None and allocated is not None
                            and driver >= budget * .67
                            and driver - allocated >= 512 * _MIB)
    return bool(mps_cache_pressure or (limit and rss and rss + reserve_bytes >= limit)
                or (avail is not None and avail < 2 * reserve_bytes))


class SoftMemoryReclaimer:
    def __init__(self, *, interval_seconds=30.0):
        self.interval_seconds = interval_seconds
        self.last_run = float('-inf')
        self.collections = 0

    async def maybe_reclaim(self, guard, *, torch_module=None, device='cpu', now=None):
        """Reclaim unreachable/cache-only objects, not live training state."""
        import asyncio
        now = time.monotonic() if now is None else now
        before = memory_snapshot(guard, torch_module=torch_module, device=device)
        if not soft_pressure(before) or now - self.last_run < self.interval_seconds:
            return None
        self.last_run = now
        await asyncio.to_thread(gc.collect)
        if torch_module is not None:
            if str(device).startswith('mps') and hasattr(torch_module.mps, 'empty_cache'):
                await asyncio.to_thread(torch_module.mps.empty_cache)
            elif str(device).startswith('cuda') and hasattr(torch_module.cuda, 'empty_cache'):
                await asyncio.to_thread(torch_module.cuda.empty_cache)
        self.collections += 1
        return before, memory_snapshot(guard,torch_module=torch_module,device=device)
