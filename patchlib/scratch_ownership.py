"""Serialize scratch publication and collection, not the actual long-running job.

All cooperating creators hold the root gate until the per-directory lease is
locked. Collectors hold it through removal. Never unlink the root gate inode.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import stat


def open_lease(path, *, create=False):
    flags = os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_NONBLOCK', 0)
    if create:
        flags |= os.O_CREAT | os.O_EXCL
    fd = os.open(path, flags, 0o600)
    try:
        s = os.fstat(fd)
        p = Path(path).lstat()
        if (not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or
                (s.st_dev, s.st_ino) != (p.st_dev, p.st_ino) or
                not stat.S_ISREG(p.st_mode)):
            raise OSError('unsafe scratch lease')
        return fd
    except BaseException:
        os.close(fd)
        raise


@contextmanager
def scratch_gate(root, lock):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise OSError('unsafe scratch root')
    path = root / '.kcia-scratch-gate.lock'
    try:
        fd = open_lease(path, create=True)
    except FileExistsError:
        fd = open_lease(path)
    try:
        lock(fd, True)
        yield
    finally:
        os.close(fd)
