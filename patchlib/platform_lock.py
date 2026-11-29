"""OS-owned cross-process locks. Windows uses LockFileEx, not dummy locks."""
import os
if os.name != 'nt':
    from fcntl import *  # same API on POSIX
else:
    import ctypes, errno, msvcrt
    from ctypes import wintypes
    LOCK_SH=1; LOCK_EX=2; LOCK_NB=4; LOCK_UN=8
    class OVERLAPPED(ctypes.Structure):
        _fields_=[('Internal',ctypes.c_size_t),('InternalHigh',ctypes.c_size_t),('Offset',wintypes.DWORD),('OffsetHigh',wintypes.DWORD),('hEvent',wintypes.HANDLE)]
    _kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    _lock=_kernel.LockFileEx;_lock.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.DWORD,wintypes.DWORD,wintypes.DWORD,ctypes.POINTER(OVERLAPPED)];_lock.restype=wintypes.BOOL
    _unlock=_kernel.UnlockFileEx;_unlock.argtypes=[wintypes.HANDLE,wintypes.DWORD,wintypes.DWORD,wintypes.DWORD,ctypes.POINTER(OVERLAPPED)];_unlock.restype=wintypes.BOOL
    def flock(fd, flags):
        if hasattr(fd,'fileno'):fd=fd.fileno()
        handle=msvcrt.get_osfhandle(fd);ov=OVERLAPPED()
        # All KCIA lock files use the same first-byte lock, including empty files.
        if flags==LOCK_UN:
            ok=_unlock(handle,0,1,0,ctypes.byref(ov))
        else:
            if flags & ~(LOCK_EX|LOCK_SH|LOCK_NB) or bool(flags&LOCK_EX)==bool(flags&LOCK_SH):raise ValueError('invalid flock flags')
            native=(2 if flags&LOCK_EX else 0)|(1 if flags&LOCK_NB else 0)
            ok=_lock(handle,native,0,1,0,ctypes.byref(ov))
        if not ok:
            error=ctypes.get_last_error()
            if error in (32,33):raise BlockingIOError(errno.EAGAIN,'KCIA lock is held')
            raise ctypes.WinError(error)
