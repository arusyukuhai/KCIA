"""Bound only explicitly supplied disposable GUI logs, never model files."""
import os
import stat
from pathlib import Path


def cap_log(path, *, limit=32*1024**2):
    if path is None:
        return
    try:
        fd = os.open(path, os.O_WRONLY | getattr(os, 'O_NOFOLLOW', 0) |
                     getattr(os, 'O_NONBLOCK', 0))
        try:
            info = os.fstat(fd)
            if stat.S_ISREG(info.st_mode) and info.st_nlink == 1 and info.st_size > limit:
                os.ftruncate(fd, 0)
        finally:
            os.close(fd)
    except OSError:
        pass


def log_tail(path, max_bytes):
    if path is None:
        return ''
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) |
                     getattr(os, 'O_NONBLOCK', 0))
        with os.fdopen(fd, 'rb') as source:
            info = os.fstat(source.fileno())
            if not stat.S_ISREG(info.st_mode):
                return ''
            source.seek(max(0, info.st_size-max_bytes))
            return source.read(max_bytes).decode('utf8', 'replace')
    except OSError:
        return ''


def cleanup_eval_scratch(output):
    """Only after the owning subprocess exited; retain result and log."""
    if output is None:
        return
    path = Path(output)
    suffix = '.output.json'
    token = path.name.removesuffix(suffix)
    if not path.name.endswith(suffix) or len(token) != 24 or any(c not in '0123456789abcdef' for c in token):
        return
    for name in (token+'.input.json', token+'.output.tmp'):
        try:
            (path.parent/name).unlink(missing_ok=True)
        except OSError:
            pass


class CompletedLogs:
    """Limit only logs retired by this controller; no cross-process scan."""
    def __init__(self, keep=4):
        self.keep = keep
        self.paths = []

    def retire(self, path):
        if path is None or path in self.paths:
            return
        cap_log(path)
        self.paths.append(path)
        while len(self.paths) > self.keep:
            old = Path(self.paths.pop(0))
            try:
                info = old.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    old.unlink()
            except OSError:
                pass
