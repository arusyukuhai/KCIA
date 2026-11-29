"""Static-audit regression cases; no actual training required."""
import json
import os
from pathlib import Path

import pytest

from patchlib.disk_health_v86 import cleanup_working_orphans, cleanup_working_temps
from patchlib.scratch_ownership import open_lease


def test_working_symlink_preserves_moments(tmp_path):
    j=tmp_path/'events.sqlite3'
    target=Path(str(j)+'.working.safetensors')
    target.symlink_to(tmp_path/'missing')
    stale=tmp_path/(target.name+'.moments-'+'a'*32)
    stale.mkdir()
    assert cleanup_working_orphans(j)==0 and stale.exists()


@pytest.mark.parametrize('meta',[[],{'disk_optimizer':[]},{'disk_optimizer':{'folder':'other'}}])
def test_malformed_working_metadata_preserves_moments(tmp_path,meta):
    import torch
    from safetensors.torch import save_file
    j=tmp_path/'events.sqlite3'
    target=Path(str(j)+'.working.safetensors')
    save_file({'x':torch.zeros(1)},str(target),metadata={'kcia':json.dumps(meta)})
    stale=tmp_path/(target.name+'.moments-'+'a'*32)
    stale.mkdir()
    assert cleanup_working_orphans(j)==0 and stale.exists()


def test_unpublished_working_temp_exact_name_only(tmp_path):
    j=tmp_path/'events.sqlite3'
    target=Path(str(j)+'.working.safetensors')
    target.write_bytes(b'keep')
    temp=tmp_path/(target.name+'.'+'1'*16+'.tmp');temp.write_bytes(b'temp')
    unknown=tmp_path/(target.name+'.notes.tmp');unknown.write_bytes(b'keep')
    link=tmp_path/(target.name+'.'+'2'*16+'.tmp');link.symlink_to(target)
    assert cleanup_working_temps(j)==1
    assert not temp.exists() and unknown.exists() and link.is_symlink()
    assert target.read_bytes()==b'keep'


def test_lease_refuses_hardlink(tmp_path):
    owner=tmp_path/'owner';owner.write_bytes(b'')
    other=tmp_path/'other';os.link(owner,other)
    with pytest.raises(OSError):open_lease(owner)


def test_disk_scratch_gc_preserves_active_and_unknown(tmp_path):
    from patchlib.live_disk_optimizer_v59 import reclaim_live_scratch,_scratch_lock
    active=tmp_path/('scratch-'+'a'*32);active.mkdir()
    stale=tmp_path/('scratch-'+'b'*32);stale.mkdir()
    unknown=tmp_path/('scratch-'+'c'*32);unknown.mkdir()
    (stale/'lease').touch();(stale/('1'*64+'.m.f32')).touch()
    (unknown/'lease').touch();(unknown/'notes').touch()
    fd=open_lease(active/'lease',create=True)
    try:
        _scratch_lock(fd)
        assert reclaim_live_scratch(tmp_path)==1
        assert active.exists() and unknown.exists() and not stale.exists()
    finally:os.close(fd)


def test_abandoned_linear_scratch_reclaimed(tmp_path):
    from patchlib.live_linear_workspace_v59 import allocate,_release
    stale=tmp_path/('scratch-'+'a'*32);stale.mkdir()
    (stale/'lease').touch();(stale/('b'*64+'.weight')).touch()
    scratch,lease=allocate(tmp_path)
    try:assert not stale.exists() and scratch.exists()
    finally:_release(lease,scratch)
