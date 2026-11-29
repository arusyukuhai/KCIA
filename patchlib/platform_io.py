"""Small platform primitives. Windows file data is flushed, but NTFS directory
power-loss durability is not equivalent to POSIX directory fsync.
"""
from __future__ import annotations
import os
import threading
from contextlib import nullcontext

# On Windows seek+read/write must not race with another operation on the same
# descriptor. The archive writer shares this gate; paged tensors also own a
# per-store lock. POSIX continues to use native offset I/O.
_offset_lock=threading.RLock()
def offset_gate():return _offset_lock if os.name=='nt' else nullcontext()

def pread(fd,n,offset):
    if hasattr(os,'pread'):return os.pread(fd,n,offset)
    with _offset_lock:
        original=os.lseek(fd,0,os.SEEK_CUR)
        try:os.lseek(fd,offset,os.SEEK_SET);return os.read(fd,n)
        finally:os.lseek(fd,original,os.SEEK_SET)

def pwrite(fd,data,offset):
    if hasattr(os,'pwrite'):return os.pwrite(fd,data,offset)
    with _offset_lock:
        original=os.lseek(fd,0,os.SEEK_CUR)
        try:os.lseek(fd,offset,os.SEEK_SET);return os.write(fd,data)
        finally:os.lseek(fd,original,os.SEEK_SET)

def sync_directory(path):
    if os.name=='nt':
        # No equivalent portable directory descriptor fsync. All publication
        # paths still flush file contents and replace using WRITE_THROUGH.
        return
    fd=os.open(path,os.O_RDONLY|os.O_DIRECTORY|getattr(os,'O_NOFOLLOW',0))
    try:os.fsync(fd)
    finally:os.close(fd)

def durable_replace(src,dst):
    if os.name!='nt':return os.replace(src,dst)
    import ctypes
    from ctypes import wintypes
    move=ctypes.WinDLL('kernel32',use_last_error=True).MoveFileExW
    move.argtypes=[wintypes.LPCWSTR,wintypes.LPCWSTR,wintypes.DWORD];move.restype=wintypes.BOOL
    # REPLACE_EXISTING | WRITE_THROUGH; never COPY_ALLOWED (same volume only).
    if not move(os.fsdecode(src),os.fsdecode(dst),0x1|0x8):raise ctypes.WinError(ctypes.get_last_error())


def sync_file(path):
    # FlushFileBuffers on Windows requires a handle with write access; do not
    # modify bytes, only acquire the access needed for durability.
    with open(path,'r+b' if os.name=='nt' else 'rb') as stream:
        os.fsync(stream.fileno())
