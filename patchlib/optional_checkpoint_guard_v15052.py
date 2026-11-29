"""v150.52: bounded, nonfatal optional full-model exports.

Signed journals and certified Epoch history are NOT optional; full GUI/EVAL/
shutdown checkpoint copies are.  Do not attempt a multi-GiB export when it
would consume the journal's reserved disk, or crash the worker on ENOSPC.
"""
from __future__ import annotations

import errno
from pathlib import Path

from .core import PatchError
from .disk_health_v86 import DiskPressureError, require_space

MIB = 1024 ** 2


def estimate_effective_export_bytes(model, adapter=None):
    """Metadata-only upper bound, no GPU->CPU tensor copies or dense updates.

    The output writer may deduplicate content-addressed blobs, but assume
    *none* is reusable when scheduling an optional export. This is deliberate
    on nearly full disks because the signed journal must have priority.
    """
    from .shard_runtime import effective_state_sources
    from contextlib import nullcontext
    lock=getattr(adapter,'lock',None)
    with lock if lock is not None else nullcontext():
        entries=effective_state_sources(model,adapter)
        total=sum(t.numel()*t.element_size() for t,_ in entries.values())
    if not isinstance(total,int) or total<=0:
        raise PatchError('invalid optional checkpoint size estimate')
    return total


def is_enospc(exc):
    return isinstance(exc,DiskPressureError) or (
        isinstance(exc,OSError) and getattr(exc,'errno',None) in
        (errno.ENOSPC, getattr(errno,'EDQUOT',errno.ENOSPC)))


async def try_optional_sharded_export(*, model, adapter, store, manifest,
                                      worker, device, exporter,
                                      reserve_mib=512, max_state_bytes=32*1024**3,
                                      warn=print, **export_kwargs):
    """Return (metadata, reason) with metadata None on disk-pressure only.

    Any non-capacity error is deliberately raised. At most ONE actual export
    is attempted; a partially generated manifest cannot be published by us.
    A caller must never sign a checkpoint descriptor on a skipped export.
    """
    try:
        estimated=await worker(estimate_effective_export_bytes,model,adapter,
                               device=device,model=model)
        if estimated>max_state_bytes:
            raise PatchError('checkpoint exceeds configured max_state_bytes')
        # Leave enough room for signed journal/SQLite WAL and metadata, even
        # if every tensor happens to change after the previous checkpoint.
        # Check against STORE's device, not the manifest's directory.
        required=estimated + 8*MIB
        require_space(store,additional=required,reserve_mib=reserve_mib,
                      action='optional full checkpoint')
        # If manifests live on another volume, protect that destination too.
        if Path(store).anchor != Path(manifest).anchor or (
                Path(store).exists() and Path(manifest).parent.exists() and
                Path(store).stat().st_dev!=Path(manifest).parent.stat().st_dev):
            require_space(manifest,additional=8*MIB,reserve_mib=reserve_mib,
                          action='optional checkpoint manifest')
    except DiskPressureError as exc:
        warn('KCIA OPTIONAL CHECKPOINT DEFERRED (disk budget): '
             f'{exc}; signed events and last verified checkpoint retained',flush=True)
        return None,'disk-budget'
    try:
        result=await worker(exporter,model,store,manifest,adapter=adapter,
                            max_state_bytes=max_state_bytes,device=device,
                            **export_kwargs)
        return result,'saved'
    except OSError as exc:
        if not is_enospc(exc):
            raise
        warn('KCIA OPTIONAL CHECKPOINT DEFERRED (ENOSPC while saving): '
             f'{exc}; signed journal remains authoritative; '
             'no manifest was certified',flush=True)
        return None,'enospc'
