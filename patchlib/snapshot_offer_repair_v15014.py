"""Validate outgoing snapshot cache before advertising it on the network.

Never trust a manifest's existence alone: V86 outgoing GC, interrupted writes,
and disk corruption can leave missing blobs. The trainer rebuilds these from
its current model at an authenticated, journal-fenced export boundary.
"""
from __future__ import annotations

import logging
from pathlib import Path

from .core import PatchError
from .shards import read_manifest, verify_shards

log = logging.getLogger('kcia.snapshot')


def offer_is_complete(path: Path, store: Path, max_state_bytes: int) -> bool:
    """Return True only for an ordinary manifest with all verified objects.

    This function is disk-bound. The training loop calls it via
    asyncio.to_thread to avoid stalling WebRTC heartbeats.
    """
    path = Path(path)
    if path.is_symlink():
        raise PatchError('outgoing manifest symlink refused')
    if not path.exists():
        return False
    if not path.is_file():
        raise PatchError('outgoing manifest must be a regular file')
    try:
        meta = read_manifest(path, max_state_bytes=max_state_bytes)
        verify_shards(meta, store)
        return True
    except (PatchError, OSError, ValueError) as exc:
        log.warning('outgoing snapshot offer incomplete; re-export from current model: %s', exc)
        return False
