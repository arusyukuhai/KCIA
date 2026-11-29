"""Separate mutable disk Linear scratch per live model/epoch.

A shadow model must NEVER truncate/overwrite the current worker's mmap base.
Crash leftovers are reclaimed under non-blocking file locks. Only locations
created by this allocator (scratch-*) are eligible for automatic deletion.
"""
from __future__ import annotations
from . import platform_lock as fcntl
import os
import re
import stat
import shutil
import uuid
import weakref
from pathlib import Path
from .scratch_ownership import scratch_gate, open_lease


def _lock(fd, blocking=True):
    fcntl.flock(fd,fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))


def _release(lease, scratch):
    scratch=Path(scratch)
    try:
        # Clear mapping cache while the workspace is still leased.
        try:
            from .layer_offload import _cached_cpu_mapping
        except ImportError:
            pass
        else:
            _cached_cpu_mapping.cache_clear()
    finally:
        try:
            with scratch_gate(scratch.parent,_lock):
                lease.close()
                shutil.rmtree(scratch,ignore_errors=True)
        finally:
            if not lease.closed:lease.close()


def allocate(root):
    root=Path(root)
    root.mkdir(parents=True,exist_ok=True)
    with scratch_gate(root,_lock):
        for scratch in root.iterdir():
            if not re.fullmatch(r'scratch-[0-9a-f]{32}',scratch.name):continue
            if scratch.is_symlink() or not scratch.is_dir():continue
            fd=None
            try:
                fd=open_lease(scratch/'lease')
                _lock(fd,False)
                if any(not stat.S_ISREG(p.lstat().st_mode) or p.stat().st_nlink!=1 or
                       not re.fullmatch(r'lease|[0-9a-f]{64}\.(?:weight|raw)',p.name)
                       for p in scratch.iterdir()):continue
                os.close(fd);fd=None
                shutil.rmtree(scratch)
            except OSError:
                continue
            finally:
                if fd is not None:os.close(fd)
        scratch=root/('scratch-'+uuid.uuid4().hex)
        scratch.mkdir(mode=0o700)
        fd=None
        try:
            fd=open_lease(scratch/'lease',create=True)
            _lock(fd)
            lease=os.fdopen(fd,'wb')
        except BaseException:
            if fd is not None:os.close(fd)
            shutil.rmtree(scratch,ignore_errors=True)
            raise
    return scratch,lease


def attach(model,scratch,lease):
    weakref.finalize(model,_release,lease,scratch)
    return model
