"""Cooperative space wait for an already prepared local signed update.

Unlike general training throttling, this protects the final 100+ MiB signed
append. Caller must NOT mutate the local adapter or advance its sequence while
waiting; the append's DiskPressureError originates before the SQLite insert.
"""
from __future__ import annotations

import asyncio

from .disk_health_v86 import DiskPressureError, require_space


async def wait_for_signed_append_capacity(path, *, reserve_mib, additional_bytes,
                                          shutdown, on_hold, on_pressure_async=None, sleep=asyncio.sleep,
                                          space_check=require_space):
    """Return False only if shutdown was requested before capacity returned.

    The retry threshold is the *actual* failed append's required bytes when
    available, not an outdated estimate that can cause a tight busy-spin.
    """
    if type(additional_bytes) is not int or additional_bytes < 0:
        raise ValueError('invalid expected signed event size')
    while not shutdown.is_set():
        try:
            space_check(path, additional=additional_bytes,
                        reserve_mib=reserve_mib,
                        action='pending signed local seal')
        except DiskPressureError as exc:
            on_hold(exc)
            # Keep reclaiming cautiously while a signed append is held. The
            # trainer must NOT take another optimizer step or discard a wire.
            # The storage manager supplies its own cooldown and error guards.
            if on_pressure_async is not None:
                await on_pressure_async()
            await sleep(5.)
        else:
            return True
    return False
