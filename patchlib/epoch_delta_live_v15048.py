"""Explicit opt-in live delta quorum/adoption helpers (not a trust shortcut).

All paths are local data derived from a VERIFIED v2 proposal. Untrusted
WebRTC payloads become candidates only after full delta verification.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
import json
import os
import re
import tempfile

from .core import PatchError
from .shards import read_manifest, verify_shards, semantic_shard_sha256
from .epoch_delta_candidate_v15047 import verify_delta_candidate
from .epoch_delta_archive_v15045 import _fsync_dir

HEXDIGEST=re.compile(r'^[0-9a-f]{64}$')


def candidate_path(root, proposal):
    epoch=proposal['epoch'];digest=proposal['manifest']
    if type(epoch) is not int or not 2<=epoch<2**32 or not HEXDIGEST.fullmatch(digest):
        raise PatchError('unsafe live delta candidate identity')
    return Path(root) / f'epoch-{epoch:08d}-{digest}'


def parent_location(ledger, epoch, *,views_root, incoming, snapshot_store):
    """Locate EXACT certified parent; never trust a claimed parent pathname."""
    if type(epoch) is not int or epoch<2:
        return None
    cert=ledger.certified_epoch(epoch-1)
    if cert is None:return None
    p=cert['proposal'];digest=p['manifest']
    if not HEXDIGEST.fullmatch(digest):raise PatchError('invalid certified parent')
    choices=((Path(views_root)/digest/'checkpoint.fmanifest',Path(views_root)/digest),
             (Path(incoming)/(digest+'.fmanifest'),Path(snapshot_store)))
    for path,store in choices:
        if path.is_symlink() or store.is_symlink():
            raise PatchError('unsafe parent checkpoint path')
        if not path.is_file() or not store.is_dir():continue
        with path.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=digest:
                raise PatchError('certified parent checkpoint digest mismatch')
        meta=read_manifest(path)
        if semantic_shard_sha256(meta)!=p['semantic']:
            raise PatchError('certified parent semantic mismatch')
        verify_shards(meta,store)
        return path,store
    return None


def verify_received_candidate(ledger,p,archive,*,views_root,incoming,snapshot_store):
    parent=parent_location(ledger,p['epoch'],views_root=views_root,
                           incoming=incoming,snapshot_store=snapshot_store)
    if parent is None:
        raise PatchError('certified parent checkpoint not downloaded yet')
    verify_delta_candidate(ledger=ledger,proposal=p,parent_manifest=parent[0],
                           parent_store=parent[1],archive=archive)
    return parent


def restore_certified_candidate(ledger,p,archive,*,views_root,incoming,snapshot_store):
    """Hydrate child only when complete v2 certificate is already durable.

    Standard full model APIs see the same .fmanifest and fully hashed shards.
    A partial hydration never publishes its .fmanifest. Existing corrupt
    model blobs are NEVER silently rewritten.
    """
    cert=ledger.certified_epoch(p['epoch'])
    if cert is None or cert['proposal']!=p:
        raise PatchError('cannot hydrate uncertified delta epoch into active state')
    parent=verify_received_candidate(ledger,p,archive,views_root=views_root,
                                     incoming=incoming,snapshot_store=snapshot_store)
    manifest=Path(incoming)/(p['manifest']+'.fmanifest')
    if manifest.is_symlink():raise PatchError('unsafe existing epoch manifest')
    source=Path(archive)/'target.fmanifest'
    raw=source.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=p['manifest']:
        raise PatchError('delta archive manifest hash mismatch')
    if manifest.exists() and manifest.read_bytes()!=raw:
        raise PatchError('existing certified manifest mismatch')
    # This reconstructs only missing objects in the shared hash-addressed
    # store; all existing hash collisions are rejected by verification.
    from .shards import shard_map,_blob_path,has_object
    target=read_manifest(source)
    for digest,size in shard_map(target).items():
        path=_blob_path(snapshot_store,digest)
        if path.exists() or path.is_symlink():
            if not has_object(snapshot_store,digest,size):
                raise PatchError('corrupt existing target shard, refuse overwrite')
    verify_delta_candidate(ledger=ledger,proposal=p,parent_manifest=parent[0],
                           parent_store=parent[1],archive=archive,
                           hydrate_store=snapshot_store)
    verify_shards(target,snapshot_store)
    if not manifest.exists():
        manifest.parent.mkdir(parents=True,exist_ok=True)
        fd,tmp=tempfile.mkstemp(prefix='.certified-delta-',dir=manifest.parent)
        try:
            with os.fdopen(fd,'wb') as fp:
                fp.write(raw);fp.flush();os.fsync(fp.fileno())
            try:os.link(tmp,manifest)
            except FileExistsError:
                if manifest.read_bytes()!=raw:raise PatchError('manifest collision')
            _fsync_dir(manifest.parent)
        finally:Path(tmp).unlink(missing_ok=True)
    return manifest


class DeltaRetention:
    """Local, proof-based GC for PRIVATE delta carrier/candidate artifacts ONLY.

    Shared model Shards are managed by existing EpochCacheWorker leases and
    certified journal GC. This class cannot delete their bytes. A candidate
    referenced by a current transfer, current/previous epoch, or uncertified
    successor is NEVER discarded.
    """
    def __init__(self,root):
        self.root=Path(root)
        self.in_use=set()

    def pin(self,epoch,digest):
        key=(epoch,digest)
        if not HEXDIGEST.fullmatch(digest):raise PatchError('invalid retention pin')
        self.in_use.add(key)

    def unpin(self,epoch,digest):
        self.in_use.discard((epoch,digest))

    def collect(self,*,ledger,active_epoch,verified_active_checkpoint,limit=8):
        """Caller must establish no serving DataChannel references.

        GC requires a fully verified active checkpoint AND a valid certified
        chain, so deleting older *transport-only* candidate files does not
        remove the only durable model. Never runs on a running transfer.
        """
        if not verified_active_checkpoint or type(active_epoch) is not int or active_epoch<3:
            return (0,0)
        if ledger.certified_epoch(active_epoch) is None:
            raise PatchError('active epoch is not certified')
        if self.root.is_symlink() or not self.root.is_dir():return (0,0)
        import shutil
        removed=freed=0
        pattern=re.compile(r'^epoch-([0-9]{8})-([0-9a-f]{64})$')
        for path in sorted(self.root.iterdir()):
            if removed>=limit:break
            m=pattern.fullmatch(path.name)
            if not m:continue
            epoch=int(m.group(1));digest=m.group(2)
            if epoch>=active_epoch-1 or (epoch,digest) in self.in_use:continue
            cert=ledger.certified_epoch(epoch)
            if cert is None or cert['proposal']['manifest']!=digest:continue
            if path.is_symlink() or not path.is_dir():raise PatchError('unsafe candidate GC input')
            if set(x.name for x in path.iterdir())-{'objects','target.fmanifest','candidate.json','proposal.json','receipt.json','.owner.lock'}:
                continue # never delete private content we did not create
            obj=path/'objects'
            if obj.is_symlink():raise PatchError('unsafe delta object directory')
            files=list(path.rglob('*'))
            if any(x.is_symlink() for x in files):raise PatchError('symlink in delta GC')
            # Unknown nested files/folders are not ours to delete.  Keep the
            # entire candidate rather than recursively removing user data.
            if any(x.is_dir() and x != obj for x in files):continue
            if any(x.is_file() and x.parent==obj and
                   not re.fullmatch(r'[0-9a-f]{64}\.delta',x.name) for x in files):
                continue
            if any(x.is_file() and x.parent not in (obj,path) for x in files):continue
            freed+=sum(x.stat().st_size for x in files if x.is_file())
            shutil.rmtree(path)
            removed+=1
        return removed,freed
