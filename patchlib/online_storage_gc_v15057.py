"""Bounded, fail-closed GUI object GC with cooperative cross-process leases.

Only content-addressed objects in one GUI profile are collectible. Every room
manifest is treated as a root. Does not alter signed logs, checkpoints, fast
resume, epoch stores, snapshots or pinned/hardlinked objects. No implicit
claim that all third-party programs coordinate with this protocol.
"""
from __future__ import annotations

from contextlib import contextmanager
from . import platform_lock as fcntl
import json
import os
from pathlib import Path
import re
import stat
import time

from .core import PatchError
from .epoch_trainer_boot_v52 import read_durable_epoch_pointer
from .gui_shard_gc_v15053 import (
    gui_paths, _manifest_refs, _objects, _blob, _verify_exact, _fsync_dir,
    _PROFILE, _safe_root, _open_gc_lock,
)

MIB = 1024**2
_DEFAULT_AGE = 24*3600
_LOCK = '.kcia-online-object-barrier.lock'
_MARKERS = '.kcia-online-gc-peers'


def room_for_gui_store(store):
    """Return room ONLY for the exact GUI canonical store path; else None."""
    path=Path(store).expanduser().absolute()
    if (not _PROFILE.fullmatch(path.name) or path.parent.name!='models'
            or path.parent.parent.parent.name!='rooms'):
        return None
    if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink():
        raise PatchError('unsafe symlink in GUI model store')
    return path.parent.parent


@contextmanager
def store_use_lease(store):
    """Shared cross-process barrier for a WHOLE GUI checkpoint export/import.

    The outer export must retain this until its manifest is published. A
    per-object lock alone cannot protect an in-progress multi-shard snapshot.
    """
    room=room_for_gui_store(store)
    if room is None:
        yield
        return
    if not room.is_dir():
        raise PatchError('GUI room disappeared before storage operation')
    path=room/_LOCK
    if path.is_symlink():
        raise PatchError('symlinked GC barrier')
    fd=_open_gc_lock(path)
    try:
        fcntl.flock(fd,fcntl.LOCK_SH)
        yield
    finally:
        fcntl.flock(fd,fcntl.LOCK_UN)
        os.close(fd)


def _peer_marker(room, profile):
    return room/_MARKERS/(profile+'.json')


def _canonical_journal(journal):
    """Map the signed epoch writer to its stable GUI peer identity.

    No arbitrary `journals/` directory can authorize GC: only the exact
    `<base>.live-epoch/journals/epoch-NNNNNNNN.sqlite3` shape is accepted.
    """
    path=Path(getattr(journal,'path',journal)).expanduser().absolute()
    if (path.name=='events.sqlite3' and path.parent.parent.name=='peers'):
        return path
    if (re.fullmatch(r'epoch-[0-9]{8}\.sqlite3',path.name)
            and path.parent.name=='journals'
            and path.parent.parent.name.endswith('events.sqlite3.live-epoch')):
        base=path.parent.parent.with_name('events.sqlite3')
        if base.parent.parent.name=='peers':
            return base
    raise PatchError('online GC requires a canonical GUI peer journal identity')


def _active_epoch_journal(base):
    base=Path(base).expanduser().absolute()
    if base.is_symlink():
        raise PatchError('symlinked GUI journal')
    root=Path(str(base)+'.live-epoch')
    if root.is_symlink():
        raise PatchError('symlinked live epoch directory')
    pointer=read_durable_epoch_pointer(root/'active-epoch.json')
    if pointer is None:
        if not base.is_file():
            raise PatchError('no canonical journal or certified epoch pointer')
        return base
    if not root.is_dir():
        raise PatchError('missing live epoch root')
    active=root/'journals'/('epoch-%08d.sqlite3' % pointer['epoch'])
    if active.parent.is_symlink() or active.is_symlink() or not active.is_file():
        raise PatchError('certified active epoch journal is missing or unsafe')
    return active


def _online_gui_paths(journal):
    """The offline GC requires an existing base journal; online GC also
    accepts a *retired* base if the active certified epoch writer exists.
    """
    base=_canonical_journal(journal)
    profile=base.parent.name
    room=base.parent.parent.parent
    if (base.name!='events.sqlite3' or base.parent.parent.name!='peers'
            or not _PROFILE.fullmatch(profile) or room.parent.name!='rooms'):
        raise PatchError('invalid GUI peer layout')
    for item in (room.parent.parent,room.parent,room,room/'peers',base.parent,
                 room/'models',room/'models'/profile,
                 room/'models'/profile/'objects',room/'checkpoints'):
        _safe_root(item,'online GC room path')
    # Untrusted/missing active epoch metadata never enables destructive GC.
    _active_epoch_journal(base)
    return base,room,profile,room/'models'/profile,room/'.gui-shard-gc-quarantine'/profile


def _mark_peer(base, active_journal):
    base,room,profile,_,_=_online_gui_paths(base)
    active=Path(getattr(active_journal,'path',active_journal)).expanduser().absolute()
    if active != _active_epoch_journal(base):
        raise PatchError('online trainer journal does not match certified active pointer')
    root=room/_MARKERS
    if root.is_symlink():raise PatchError('unsafe GC marker directory')
    root.mkdir(mode=0o700,exist_ok=True)
    marker=_peer_marker(room,profile)
    if marker.is_symlink():raise PatchError('unsafe online GC marker')
    import secrets
    tmp=marker.with_name('.new-'+secrets.token_hex(12))
    payload=json.dumps({'version':15058,'pid':os.getpid(),
                        'journal':str(base),'active_journal':str(active)}).encode()
    fd=os.open(tmp,os.O_CREAT|os.O_EXCL|os.O_WRONLY|getattr(os,'O_NOFOLLOW',0),0o600)
    try:
        with os.fdopen(fd,'wb') as fp:
            fp.write(payload)
            fp.flush();os.fsync(fp.fileno())
        os.replace(tmp,marker)
    finally:
        tmp.unlink(missing_ok=True)
    return marker


class OnlinePeerCapability:
    """Stable profile lock survives epoch handoff, backed by heartbeat.

    The lock is independent from the epoch-specific EventJournal.train.lock.
    Other trainers without this capability are detected using their live epoch
    writer locks and make GC fail closed, even after the base is retired.
    """
    def __init__(self,journal,*,base_journal=None):
        self.marker=None
        self._stable_fd=None
        self.last=0.
        active=getattr(journal,'path',journal)
        try:
            self.base=_canonical_journal(base_journal if base_journal is not None else active)
            base,room,profile,_,_=_online_gui_paths(self.base)
            lock=room/_MARKERS/(profile+'.lock')
            root=lock.parent
            if root.is_symlink():raise PatchError('unsafe capability directory')
            root.mkdir(mode=0o700,exist_ok=True)
            if lock.is_symlink():raise PatchError('unsafe capability lock')
            fd=_open_gc_lock(lock)
            try:
                fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.marker=_mark_peer(self.base,active)
            except BaseException:
                os.close(fd)
                raise
            self._stable_fd=fd
        except (ValueError,PatchError,FileNotFoundError,OSError):
            # Non-GUI journal or inaccessible room. GC will fail closed.
            self.marker=None

    def beat(self):
        if self.marker is None:return
        now=time.monotonic()
        if now-self.last<20:return
        self.last=now
        try:
            if self.marker.is_symlink() or not self.marker.is_file():return
            val=json.loads(self.marker.read_text())
            if val.get('pid')==os.getpid() and val.get('version')==15058:
                os.utime(self.marker,None,follow_symlinks=False)
        except (OSError,ValueError,TypeError):pass

    def switch_journal(self,journal):
        """Publish new active writer once the certified pointer is durable."""
        if self._stable_fd is None:return
        self.marker=_mark_peer(self.base,journal)
        self.last=0.

    def close(self):
        try:
            if self.marker is not None and not self.marker.is_symlink():
                val=json.loads(self.marker.read_text())
                if val.get('pid')==os.getpid() and val.get('version')==15058:
                    self.marker.unlink(missing_ok=True)
        except (OSError,ValueError,TypeError):pass
        finally:
            if self._stable_fd is not None:
                os.close(self._stable_fd)
                self._stable_fd=None


def _lock_is_held(lock):
    if lock.parent.is_symlink() or lock.is_symlink():
        raise PatchError('symlinked trainer lock or directory')
    if not lock.parent.is_dir():
        return False
    fd=_open_gc_lock(lock)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return True
        else:
            fcntl.flock(fd,fcntl.LOCK_UN)
            return False
    finally:os.close(fd)


def _compatible_active_peers(room):
    """Verify current + retired-epoch trainers before allowing online GC.

    Both the epoch journal lock and independent stable capability lock are
    checked. An untracked old process running against a retired base or an
    earlier epoch is never treated as offline.
    """
    peers=_safe_root(room/'peers','peer root')
    for peer in peers.iterdir():
        if peer.is_symlink():raise PatchError('symlinked peer root')
        if not peer.is_dir():continue
        if not _PROFILE.fullmatch(peer.name):
            raise PatchError('unknown peer profile; refusing online GC')
        base=peer/'events.sqlite3'
        epoch_dir=Path(str(base)+'.live-epoch')
        if epoch_dir.is_symlink():raise PatchError('symlinked epoch journal root')
        journals=set()
        if base.is_symlink():raise PatchError('symlinked journal')
        if base.is_file() or Path(str(base)+'.train.lock').is_file():
            journals.add(base)  # detect locks even after source DB retirement
        if epoch_dir.is_dir():
            folder=epoch_dir/'journals'
            if folder.is_symlink():raise PatchError('symlinked epoch journals directory')
            if folder.is_dir():
                for entry in folder.iterdir():
                    if entry.is_symlink():raise PatchError('symlinked epoch journal')
                    if entry.is_file() and re.fullmatch(r'epoch-[0-9]{8}\.sqlite3',entry.name):
                        journals.add(entry)
                    elif entry.is_file() and re.fullmatch(r'epoch-[0-9]{8}\.sqlite3\.train\.lock',entry.name):
                        db=entry.with_name(entry.name[:-len('.train.lock')])
                        journals.add(db)
                    if len(journals)>4096:
                        raise PatchError('too many epoch journal locks to audit')
        held=[db for db in sorted(journals) if _lock_is_held(Path(str(db)+'.train.lock'))]
        stable=room/_MARKERS/(peer.name+'.lock')
        active_cap=_lock_is_held(stable)
        if not held and not active_cap:
            continue
        if not active_cap:
            raise PatchError('active trainer without v150.58 GC capability: '+peer.name)
        marker=_peer_marker(room,peer.name)
        if marker.is_symlink() or not marker.is_file():
            raise PatchError('active trainer without v150.58 GC capability: '+peer.name)
        if time.time()-marker.stat().st_mtime>120:
            raise PatchError('active trainer GC heartbeat expired: '+peer.name)
        try:val=json.loads(marker.read_text())
        except (OSError,ValueError) as exc:
            raise PatchError('unreadable GC trainer capability') from exc
        if (val.get('version')!=15058 or type(val.get('pid')) is not int or
                val['pid']<=0 or val.get('journal')!=str(base)):
            raise PatchError('invalid active GC trainer capability')
        try:
            if os.name=='nt':
                import psutil
                if not psutil.pid_exists(val['pid']):raise ProcessLookupError(val['pid'])
            else:os.kill(val['pid'],0)
        except ProcessLookupError as exc:
            raise PatchError('stale active GC trainer capability') from exc
        except PermissionError:
            raise PatchError('cannot verify active GC trainer identity')
        active=_active_epoch_journal(base)
        if val.get('active_journal')!=str(active):
            raise PatchError('stale epoch trainer capability')
        if not held or any(db != active for db in held):
            raise PatchError('untracked old-epoch trainer lock; refusing online GC')


def sweep(journal, *, dry_run=False, min_age_seconds=_DEFAULT_AGE,
          max_files=128, max_bytes=128*MIB):
    """Single bounded sweep. Safe to invoke while *cooperating* peers train.

    One exclusive barrier covers the complete manifest scan and deletion; any
    active v150.56/legacy trainer causes a fail-closed refusal. Explicit
    external/uncoordinated consumers are not supported by this GC protocol.
    """
    if os.name=='nt' and not dry_run:
        return {'status':'unsupported','files':0,'freed_estimate':0,'reason':'Windows online GC crash durability is not yet validated'}
    if (type(min_age_seconds) is not int or min_age_seconds<3600 or
            type(max_files) is not int or not 1<=max_files<=512 or
            type(max_bytes) is not int or not MIB<=max_bytes<=512*MIB):
        raise ValueError('invalid GC safety bounds')
    journal,room,profile,store,quarantine=_online_gui_paths(journal)
    lock_path=room/_LOCK
    if lock_path.is_symlink():raise PatchError('symlinked online GC barrier')
    fd=_open_gc_lock(lock_path)
    try:
        try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return {'status':'busy','files':0,'freed_estimate':0,'reason':'active checkpoint reader/writer'}
        # Staged retention manifests are temporarily off-line; do not sweep
        # the same object tree until the transaction is restored or purged.
        from .checkpoint_retention_v15059 import _has_pending
        if _has_pending(room):
            raise PatchError('unresolved checkpoint retention quarantine; restore/purge offline')
        _compatible_active_peers(room)
        # Any profile's unresolved quarantine can contain references that
        # are absent from the current manifest graph. Fail closed room-wide.
        from .checkpoint_retention_v15059 import _safe_no_other_gc
        _safe_no_other_gc(room)
        refs,manifest_fingerprints,_=_manifest_refs(room)
        inventory=_objects(store,refs)
        now=time.time_ns()
        selected=[];total=0
        for item in sorted(inventory['candidates'],key=lambda x:x['mtime_ns']):
            if now-item['mtime_ns'] < min_age_seconds*10**9:continue
            if total+item['size']>max_bytes:continue
            selected.append(item)
            total+=item['size']
            if len(selected)>=max_files:break
        if not dry_run and selected:
            if _manifest_refs(room)[1]!=manifest_fingerprints:
                raise PatchError('manifest references changed before online GC')
            # Verify all selected objects before any destructive action.
            for item in selected:_verify_exact(_blob(store,item['sha']),item)
            if _manifest_refs(room)[1]!=manifest_fingerprints:
                raise PatchError('manifest references changed during online GC verification')
            for item in selected:
                _verify_exact(_blob(store,item['sha']),item)
                os.unlink(_blob(store,item['sha']))
            _fsync_dir(store/'objects')
        return {'status':'preview' if dry_run else 'completed',
                'files':len(selected),'freed_estimate':sum(x['allocated'] for x in selected),
                'logical_bytes':total,'retained_manifests':len(manifest_fingerprints),
                'skipped_hardlinks':inventory['hardlink_skips'],
                'unknown_blobs':inventory['unknown'],
                'remaining_orphan_candidates':len(inventory['candidates'])-len(selected),
                'note':'physical free space depends on APFS clones; signed history untouched'}
    finally:
        try:fcntl.flock(fd,fcntl.LOCK_UN)
        finally:os.close(fd)
