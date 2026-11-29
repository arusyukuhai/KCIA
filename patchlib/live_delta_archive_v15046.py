"""Optional, LIVE v2 certified-epoch archival and verified startup hydration.

Important: This is intentionally *not* a new quorum/checkpoint wire format.
A certified full checkpoint is still created and served first. Only a
separate explicitly configured external volume receives delta archives;
otherwise automatic packaging would exacerbate low-disk conditions. All
verification uses the existing pinned v2 quorum trust roots.
"""
from __future__ import annotations

import hashlib
from contextlib import closing
import os
from pathlib import Path
import shutil

from .core import PatchError
from .epoch_delta_archive_v15045 import (
    open_offline_verified_ledger, verified_certificate_chain,
    pack_certified_delta, verify_certified_delta, hydrate_certified_delta,
    reclaim_abandoned_delta_builds,
)
from .shards import read_manifest, shard_map, has_object, verify_shards

MIN_FREE_ARCHIVE_BYTES = 512 * 1024 ** 2


def archive_path(archive_root, epoch, digest):
    if type(epoch) is not int or epoch < 2 or not isinstance(digest,str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
        raise PatchError('invalid live delta target epoch/hash')
    return Path(archive_root) / f'epoch-{epoch:08d}-{digest}'


def _pin(ledger_path, room, genesis, trusted):
    if not isinstance(trusted,dict) or not trusted:
        raise PatchError('live delta has no pinned quorum trust')
    return open_offline_verified_ledger(ledger_path,room=room,genesis=genesis,
                                        trusted=trusted)


def archive_committed_pair(*, ledger_path, room, genesis, trusted, epoch,
                           incoming, store, archive_root,
                           min_free_bytes=MIN_FREE_ARCHIVE_BYTES,
                           require_external_device=True):
    """Archive a newly committed generation without touching active training.

    Run from asyncio.to_thread, NEVER the trainer's SQLite connection.  A
    separately mounted volume is required by default: writing an archive to
    the same already-full disk would make the problem worse, not better.
    """
    archive_root=Path(archive_root)
    incoming=Path(incoming)
    store=Path(store)
    if (archive_root.is_symlink() or incoming.is_symlink() or store.is_symlink() or
            not archive_root.is_dir() or not incoming.is_dir() or not store.is_dir()):
        raise PatchError('live delta requires pre-existing safe directories')
    if require_external_device and archive_root.stat().st_dev==store.stat().st_dev:
        raise PatchError('live delta archives require a different storage volume; refusing to worsen local disk pressure')
    reclaimed_count,reclaimed_bytes=reclaim_abandoned_delta_builds(archive_root)
    with closing(_pin(ledger_path,room,genesis,trusted)) as ledger:
        verified_certificate_chain(ledger,epoch)
        previous=ledger.certified_epoch(epoch-1)['proposal']
        current=ledger.certified_epoch(epoch)['proposal']
        old=incoming/(previous['manifest']+'.fmanifest')
        new=incoming/(current['manifest']+'.fmanifest')
        target=archive_path(archive_root,epoch,current['manifest'])
        if target.exists() or target.is_symlink():
            # Never replace a possibly in-use or tampered archive. Valid
            # existing archives are idempotent; corrupt ones stop closed.
            result=verify_certified_delta(ledger=ledger,epoch=epoch,
                parent_manifest=old,parent_store=store,archive=target)
            return {**result,'status':'already-verified','archive':str(target),
                    'reclaimed_abandoned_bytes':reclaimed_bytes}
        space=shutil.disk_usage(archive_root).free
        if space < min_free_bytes + 1024*1024:
            raise PatchError(f'live delta archive volume needs at least {min_free_bytes//1048576} MiB free reserve')
        result=pack_certified_delta(ledger=ledger,epoch=epoch,
            parent_manifest=old,parent_store=store,target_manifest=new,
            target_store=store,archive=target,
            max_archive_bytes=space-min_free_bytes)
        # Archive must be independently verified before reporting success.
        verify_certified_delta(ledger=ledger,epoch=epoch,
            parent_manifest=old,parent_store=store,archive=target)
        return {**result,'status':'archived','archive':str(target),
                'reclaimed_abandoned_bytes':reclaimed_bytes}


def recover_certified_head_from_delta(*, ledger, epoch, views_root,
                                      archive_root, max_state_bytes=2*1024**4):
    """Optional cold-boot hydration, fail closed, never clobbers a bad shard.

    The full active checkpoint is preferred and does NOT depend on whether
    the external archive drive is currently connected.  When hydration is
    needed, its parent must independently verify and the pinned v2 chain
    must be complete. Existing corrupt active blobs are never replaced.
    """
    if type(epoch) is not int or epoch < 2:
        return False
    views_root=Path(views_root)
    archive_root=Path(archive_root)
    if views_root.is_symlink():
        raise PatchError('unsafe certified checkpoint view root')
    new_cert=ledger.certified_epoch(epoch)
    if new_cert is None:
        raise PatchError('missing certified current epoch')
    new_p=new_cert['proposal']
    child=views_root/new_p['manifest']
    new_manifest=child/'checkpoint.fmanifest'
    if child.is_symlink() or (child.exists() and not child.is_dir()):
        raise PatchError('unsafe certified active checkpoint view')
    if new_manifest.exists() or new_manifest.is_symlink():
        if (new_manifest.is_symlink() or
                hashlib.sha256(new_manifest.read_bytes()).hexdigest()!=new_p['manifest']):
            raise PatchError('certified active manifest mismatch: refusing automatic replacement')
        new_meta=read_manifest(new_manifest,max_state_bytes=max_state_bytes)
        missing=[]
        present=[]
        from .shards import _blob_path
        for digest,size in shard_map(new_meta).items():
            obj=_blob_path(child,digest)
            if obj.exists() or obj.is_symlink():
                if (obj.is_symlink() or not obj.is_file() or
                        obj.stat().st_size != size):
                    raise PatchError('active shard exists but is corrupt: refusing automatic delta repair')
                present.append((digest,size))
            else:
                missing.append(digest)
        if not missing:
            # The normal, mandatory certified boot already performs the full
            # SHA-256 verification. Do NOT double-read a multi-GiB active
            # model merely because the optional archive feature is enabled.
            return False
        # Partial repair is permitted only if *every existing* active shard
        # already verifies, so we never silently overwrite a corrupt object.
        for digest,size in present:
            if not has_object(child,digest,size):
                raise PatchError('active shard exists but is corrupt: refusing automatic delta repair')
    # A missing optional external volume must never prevent startup from
    # an otherwise good active checkpoint.  If recovery cannot proceed,
    # normal certified boot will reject its missing files as before.
    if not archive_root.is_dir() or archive_root.is_symlink():
        return False
    verified_certificate_chain(ledger,epoch)
    old_p=ledger.certified_epoch(epoch-1)['proposal']
    parent=views_root/old_p['manifest']
    old_manifest=parent/'checkpoint.fmanifest'
    if (parent.is_symlink() or old_manifest.is_symlink() or
            not old_manifest.is_file() or
            hashlib.sha256(old_manifest.read_bytes()).hexdigest()!=old_p['manifest']):
        raise PatchError('certified parent checkpoint manifest missing or tampered')
    old_meta=read_manifest(old_manifest,max_state_bytes=max_state_bytes)
    verify_shards(old_meta,parent)
    target=archive_path(archive_root,epoch,new_p['manifest'])
    if not target.is_dir() or target.is_symlink():
        return False
    hydrate_certified_delta(ledger=ledger,epoch=epoch,
        parent_manifest=old_manifest,parent_store=parent,archive=target,
        hydrate_store=child,output_manifest=new_manifest)
    verified=read_manifest(new_manifest,max_state_bytes=max_state_bytes)
    verify_shards(verified,child)
    return True
