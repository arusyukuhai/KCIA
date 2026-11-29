"""Crash-contained, bounded, pipelined writes for certified epoch exports.

This is a PRIVATE, disposable export staging area, NOT a signed journal or
checkpoint. A failed export never publishes its staged objects to the shared
verified object namespace. The certified checkpoint stays in the existing
v1 manifest format and must still pass the usual full verification and vote.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
try:
    import fcntl
except ImportError:  # Windows desktop Python
    fcntl = None
import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
import threading
import uuid

from .scratch_ownership import scratch_gate, open_lease
from .core import PatchError
from .shards import _blob_path, _check_hash, _write_verified_object, has_object

STAGE_PATTERN = re.compile(r'^stage-[0-9a-f]{32}$')
STAGING_DIR = '.compact-export-staging'


def _exclusive_lock(fd, *, blocking):
    if fcntl is not None:
        fcntl.flock(fd, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        return
    # Windows byte-range locks cover one byte of the private owner marker.
    import msvcrt
    os.lseek(fd, 0, os.SEEK_SET)
    try:
        msvcrt.locking(fd, msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        if not blocking:
            raise BlockingIOError('compact export stage is owned') from exc
        raise


def _stage_root(store):
    store = Path(store)
    if store.is_symlink() or store.parent.is_symlink():
        raise PatchError('unsafe compact export object store')
    return store.parent / STAGING_DIR


def _safe_stage_tree(path):
    """Never recursively unlink unexpected content or a symlink."""
    if path.is_symlink() or not path.is_dir() or not STAGE_PATTERN.fullmatch(path.name):
        raise PatchError('unexpected compact staging directory')
    for parent, dirs, files in os.walk(path, followlinks=False):
        rel=Path(parent).relative_to(path)
        if (rel != Path('.') and
            (len(rel.parts)>2 or rel.parts[0]!='objects' or
             (len(rel.parts)==2 and not re.fullmatch('[0-9a-f]{2}', rel.parts[1])))):
            raise PatchError('unexpected compact staging subdirectory')
        for name in dirs:
            if (Path(parent)/name).is_symlink():
                raise PatchError('symlink in compact staging tree')
        for name in files:
            p=Path(parent)/name
            if p.is_symlink() or not p.is_file():
                raise PatchError('unexpected compact staging object')
            if rel==Path('.'):
                if name!='owner.lock':
                    raise PatchError('unexpected compact staging root file')
            elif not re.fullmatch(r'[0-9a-f]{64}\.shard',name):
                raise PatchError('unexpected compact staging object name')
    return True


def reclaim_abandoned_stages(store):
    """Recover space after power failure without touching active exporters.

    Safe even when an exporter from another process is working: its advisory
    lock remains held. This only operates on a dedicated staging namespace,
    not the incoming/certified object store, journals, or checkpoints.
    """
    root=_stage_root(store)
    if root.is_symlink() or not root.is_dir():
        return (0,0)
    with scratch_gate(root, lambda fd, blocking: _exclusive_lock(fd, blocking=blocking)):
        count=bytes_freed=0
        for path in root.iterdir():
            if not STAGE_PATTERN.fullmatch(path.name):
                continue
            if path.is_symlink() or not path.is_dir():
                raise PatchError('unexpected compact staging directory')
            lockpath=path/'owner.lock'
            if not lockpath.is_file() or lockpath.is_symlink():
                continue  # no proof of ownership; preserve for manual inspection
            try:
                fd=open_lease(lockpath)
            except FileNotFoundError:
                continue
            try:
                try: _exclusive_lock(fd,blocking=False)
                except (BlockingIOError,PermissionError):
                    continue
                # Inspect only abandoned trees, never a concurrently written stage.
                _safe_stage_tree(path)
                size=sum(p.stat().st_size for p in path.rglob('*.shard'))
                # The root gate also excludes competing collectors on Windows.
                os.close(fd)
                fd=None
                shutil.rmtree(path)
                count+=1
                bytes_freed+=size
            finally:
                if fd is not None:os.close(fd)
        return count,bytes_freed


class CertifiedShardStage:
    """Pipeline CPU shard hashing/write with bounded memory and atomic publish.

    At most ``max_in_flight`` shards can be waiting in the thread pool, so
    extra memory is bounded by max_in_flight * shard_bytes. No published
    manifest references staging. Unmodified, already-verified objects are
    linked by content hash rather than copied. Publication to the canonical
    store uses hard links (same filesystem) and fsync before certification.
    """
    def __init__(self, store, *, workers=2, max_in_flight=3):
        if not 1<=workers<=4 or not workers<=max_in_flight<=8:
            raise ValueError('invalid bounded certified shard pipeline')
        self.store=Path(store)
        self.root=_stage_root(self.store)
        self.path=None
        self._fd=None
        self._executor=None
        self._queue=deque()
        self._seen=set()
        self._staged={}
        self._mutex=threading.Lock()
        self._workers=workers
        self._pending_limit=max_in_flight
        self._finished=False
        self._promoted=False

    def __enter__(self):
        self.root.mkdir(parents=True,exist_ok=True)
        if self.root.is_symlink():
            raise PatchError('unsafe compact stage root')
        with scratch_gate(self.root, lambda fd, blocking: _exclusive_lock(fd, blocking=blocking)):
            self.path=self.root/('stage-'+uuid.uuid4().hex)
            self.path.mkdir(mode=0o700)
            try:
                self._fd=open_lease(self.path/'owner.lock',create=True)
                _exclusive_lock(self._fd,blocking=True)
                self._executor=ThreadPoolExecutor(max_workers=self._workers,thread_name_prefix='kcia-shard')
            except BaseException:
                if self._fd is not None:
                    os.close(self._fd)
                    self._fd=None
                shutil.rmtree(self.path,ignore_errors=True)
                raise
        return self

    def _write(self, digest, contents):
        if has_object(self.store,digest,len(contents)):
            return
        _write_verified_object(self.path,digest,contents)
        with self._mutex:
            self._staged[digest]=len(contents)

    def __call__(self, contents):
        if self._executor is None or self._finished:
            raise PatchError('certified shard stage not accepting writes')
        digest=hashlib.sha256(contents).hexdigest()
        if digest not in self._seen:
            self._seen.add(digest)
            self._queue.append(self._executor.submit(self._write,digest,contents))
            if len(self._queue)>=self._pending_limit:
                self._queue.popleft().result()  # propagate disk or I/O error
        return digest

    def finish(self):
        while self._queue:
            self._queue.popleft().result()
        self._finished=True

    def promote(self):
        if not self._finished or self._promoted:
            raise PatchError('cannot publish incomplete compact shard stage')
        # Verify and sync staged content BEFORE creating any canonical link.
        # Newly published canonical names must not refer to undurable bytes.
        for digest, size in self._staged.items():
            source=_blob_path(self.path,digest)
            # The producer hashed immutable bytes before writing. Check the
            # regular-file identity and size, then sync. The exporter performs
            # full SHA256 verification of ALL canonical objects before signing
            # any receipt, so a second staged read would only duplicate I/O.
            mode=source.lstat().st_mode
            if not stat.S_ISREG(mode) or source.stat().st_size!=size:
                raise PatchError('staged shard changed before promotion')
            with source.open('rb') as fp:os.fsync(fp.fileno())
        fsynced=set()
        for digest, size in self._staged.items():
            source=_blob_path(self.path,digest)
            dest=_blob_path(self.store,digest)
            if dest.is_symlink() or dest.parent.is_symlink():
                raise PatchError('unsafe destination in compact object store')
            dest.parent.mkdir(parents=True,exist_ok=True)
            try:
                os.link(source,dest,follow_symlinks=False)
            except FileExistsError:
                if not has_object(self.store,digest,size):
                    raise PatchError('colliding corrupt compact destination')
            fsynced.add(dest.parent)
        for parent in fsynced:
            fd=os.open(parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
            try:os.fsync(fd)
            finally:os.close(fd)
        self._promoted=True

    def __exit__(self,*exc):
        try:
            if self._executor is not None:
                self._executor.shutdown(wait=True,cancel_futures=False)
            # Never remove an in-use stage; worker threads have all joined.
            with scratch_gate(self.root, lambda fd, blocking: _exclusive_lock(fd, blocking=blocking)):
                if self._fd is not None:
                    os.close(self._fd)
                    self._fd=None
                if self.path is not None and self.path.exists():
                    _safe_stage_tree(self.path)
                    shutil.rmtree(self.path)
        finally:
            if self._fd is not None:
                os.close(self._fd)
                self._fd=None
