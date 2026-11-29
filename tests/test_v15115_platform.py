import os, subprocess, sys
from pathlib import Path
import pytest
from patchlib import platform_lock as f
from patchlib.platform_io import pread, pwrite, durable_replace, sync_directory

@pytest.mark.parametrize('shared',[True,False])
def test_cross_process_lock(tmp_path,shared):
    path=tmp_path/'lock';fd=os.open(path,os.O_CREAT|os.O_RDWR,0o600)
    f.flock(fd,f.LOCK_SH if shared else f.LOCK_EX)
    code='''import os,sys
from patchlib import platform_lock as f
fd=os.open(sys.argv[1],os.O_RDWR)
try:
    f.flock(fd,int(sys.argv[2])|f.LOCK_NB)
except BlockingIOError: sys.exit(3)
finally: os.close(fd)
'''
    def child(flag):return subprocess.run([sys.executable,'-c',code,str(path),str(flag)]).returncode
    try:
        assert child(f.LOCK_EX)==3
        assert child(f.LOCK_SH)==(0 if shared else 3)
    finally:os.close(fd)
    assert child(f.LOCK_EX)==0

def test_offset_io_and_publish(tmp_path):
    src=tmp_path/'src';dst=tmp_path/'dst'
    fd=os.open(src,os.O_CREAT|os.O_RDWR|getattr(os,'O_BINARY',0),0o600)
    try:
        os.write(fd,b'a\x1a\r\nc');os.lseek(fd,2,os.SEEK_SET)
        assert pread(fd,4,0)==b'a\x1a\r\n'
        assert pwrite(fd,b'xy',1)==2
        assert os.lseek(fd,0,os.SEEK_CUR)==2
        os.fsync(fd)
    finally:os.close(fd)
    durable_replace(src,dst);sync_directory(tmp_path)
    assert dst.read_bytes()==b'axy\nc'
