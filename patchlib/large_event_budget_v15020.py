"""No arbitrary 512-MiB event cap; bound *in-memory* RTC events by resources.

Current FPEL1 and aiortc pipelines still buffer full signed events, so do not
pretend that they are disk-streamed. The calculated headroom is an admission
limit against OOM, not an artificial model-size constant.
"""
from __future__ import annotations
import math
from pathlib import Path


def _cgroup_available_bytes() -> int | None:
    """Best-effort Linux cgroup v2/v1 budget; never use host RAM as a container limit."""
    candidates = [('/sys/fs/cgroup/memory.max', '/sys/fs/cgroup/memory.current'),
                  ('/sys/fs/cgroup/memory/memory.limit_in_bytes',
                   '/sys/fs/cgroup/memory/memory.usage_in_bytes')]
    for maximum, current in candidates:
        try:
            raw = Path(maximum).read_text().strip()
            if not raw.isdecimal():
                continue  # "max" = no cgroup limit
            limit = int(raw)
            if limit >= 1 << 60:  # cgroup v1 unlimited sentinel
                continue
            used = int(Path(current).read_text().strip())
            return max(0, limit - used)
        except (OSError, ValueError):
            continue
    return None


def event_limit_bytes(requested_mib: int, *, available_bytes: int | None = None) -> int:
    if type(requested_mib) is not int or requested_mib < 0:
        raise ValueError('max-patch-mb must be >=0 (0=RAM-aware)')
    if available_bytes is None:
        try:
            import psutil
            available_bytes = int(psutil.virtual_memory().available)
            group_available = _cgroup_available_bytes()
            if group_available is not None:
                available_bytes = min(available_bytes, group_available)
        except (ImportError, OSError, ValueError):
            # Conservative fallback when a memory probe is unavailable.
            available_bytes = 1024**3
    if type(available_bytes) is not int or available_bytes <= 0:
        raise ValueError('invalid memory headroom')
    # Safetensors decode + signed frame + pending validation may briefly hold
    # several copies. Keep at least three-quarters of available RAM untouched.
    if available_bytes < 4 * 1024**2:
        raise MemoryError('insufficient free memory for a signed event')
    safe = available_bytes // 4
    if requested_mib:
        return min(requested_mib * 1024**2, safe)
    return safe
