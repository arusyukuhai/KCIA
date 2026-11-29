"""Regression coverage for GC after retirement of the original signed journal."""
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from patchlib.core import PatchError
from patchlib.online_storage_gc_v15057 import (
    OnlinePeerCapability, _online_gui_paths, _active_epoch_journal, sweep,
)
from patchlib.storage_budget_v15057 import StorageBudgetManager
from patchlib.shards import save_object, _blob_path, manifest_bytes, verify_shards, read_manifest


@pytest.fixture
def epoch_site(tmp_path):
    room = tmp_path/'.kcia-gui'/'rooms'/'r1'
    profile='peer-'+'1'*16
    peer=room/'peers'/profile
    peer.mkdir(parents=True)
    base=peer/'events.sqlite3'
    base.write_bytes(b'signed-v1')
    store=room/'models'/profile
    (store/'objects').mkdir(parents=True)
    cp=room/'checkpoints'/profile/'effective.shards.json'
    cp.parent.mkdir(parents=True)
    good=save_object(store,b'good'*100)
    orphan=save_object(store,b'orphan'*100)
    meta={'format':'kcia-sharded-state','version':1,'model_id':'x',
          'revision':'rev','peer_id':'a','seq':1,'shard_bytes':65536,
          'total_tensor_bytes':400,'tensors':[{'name':'weight',
          'entry':'tensors/000000.bin','dtype':'torch.uint8','shape':[400],
          'bytes':400,'sha256':good,'shards':[{'sha256':good,'size':400}]}]}
    cp.write_bytes(manifest_bytes(meta))
    p=_blob_path(store,orphan)
    stamp=time.time()-72*3600
    os.utime(p,(stamp,stamp))
    root=Path(str(base)+'.live-epoch')
    (root/'journals').mkdir(parents=True)
    active=root/'journals'/'epoch-00000007.sqlite3'
    active.write_bytes(b'active signed epoch seven')
    pointer={'format':'kcia-hot-pointer-v1','epoch':7,
             'genesis':'a'*64,'checkpoint':'b'*64}
    (root/'active-epoch.json').write_text(json.dumps(pointer))
    Path(str(base)+'.retired.json').write_text('{}')
    base.unlink()
    return locals()


def test_retired_canonical_identity_resolves_to_certified_active_epoch(epoch_site):
    s=epoch_site
    assert _active_epoch_journal(s['base'])==s['active']
    assert _online_gui_paths(s['active'])[0]==s['base']
    assert sweep(s['base'],dry_run=True)['files']==1
    assert s['active'].read_bytes()==b'active signed epoch seven'


def test_online_gc_after_retirement_preserves_active_journal_and_checkpoint(epoch_site):
    s=epoch_site
    cap=OnlinePeerCapability(SimpleNamespace(path=s['active']),base_journal=s['base'])
    assert cap.marker is not None
    cap.beat()
    fd=os.open(str(s['active'])+'.train.lock',os.O_RDWR|os.O_CREAT,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        out=sweep(s['base'])
        assert out['status']=='completed' and out['files']==1
    finally:
        os.close(fd);cap.close()
    assert not _blob_path(s['store'],s['orphan']).exists()
    verify_shards(read_manifest(s['cp']),s['store'])
    assert s['active'].read_bytes()==b'active signed epoch seven'
    assert not s['base'].exists()


def test_uncoordinated_legacy_epoch_trainer_blocks_collection(epoch_site):
    s=epoch_site
    fd=os.open(str(s['active'])+'.train.lock',os.O_RDWR|os.O_CREAT,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(PatchError,match='without v150.58'):
            sweep(s['base'])
    finally:os.close(fd)
    assert _blob_path(s['store'],s['orphan']).exists()


def test_old_epoch_writer_refuses_even_when_new_epoch_has_valid_capability(epoch_site):
    s=epoch_site
    stale=s['root']/'journals'/'epoch-00000006.sqlite3'
    stale.write_bytes(b'previous signed epoch')
    cap=OnlinePeerCapability(SimpleNamespace(path=s['active']),base_journal=s['base'])
    fd_cur=os.open(str(s['active'])+'.train.lock',os.O_RDWR|os.O_CREAT,0o600)
    fd_old=os.open(str(stale)+'.train.lock',os.O_RDWR|os.O_CREAT,0o600)
    try:
        fcntl.flock(fd_cur,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fcntl.flock(fd_old,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(PatchError,match='old-epoch'):
            sweep(s['base'])
    finally:
        os.close(fd_cur);os.close(fd_old);cap.close()
    assert _blob_path(s['store'],s['orphan']).exists()


def test_pointer_or_active_journal_missing_rejects_deletion(epoch_site):
    s=epoch_site
    (s['root']/'active-epoch.json').unlink()
    with pytest.raises(PatchError,match='no canonical'):
        sweep(s['base'])
    assert _blob_path(s['store'],s['orphan']).exists()


def test_symlinked_epoch_writer_rejects_deletion(epoch_site):
    s=epoch_site
    s['active'].unlink()
    s['active'].symlink_to(s['cp'])
    with pytest.raises(PatchError,match='unsafe'):
        sweep(s['base'])


def test_budget_forecast_uses_live_epoch_writer_and_gc_uses_canonical(epoch_site,monkeypatch):
    import patchlib.storage_budget_v15057 as budget
    s=epoch_site
    seen=[]
    monkeypatch.setattr(budget,'free_bytes',lambda path:(seen.append(Path(path)),900*1024**2)[1])
    b=StorageBudgetManager(SimpleNamespace(path=s['active']),canonical_journal=s['base'])
    b.pressure()
    assert seen==[s['active']]
    assert b.canonical_journal==s['base']


@pytest.mark.asyncio
async def test_storage_budget_can_recover_after_canonical_retired(epoch_site,monkeypatch):
    import patchlib.storage_budget_v15057 as budget
    s=epoch_site
    cap=OnlinePeerCapability(SimpleNamespace(path=s['active']),base_journal=s['base'])
    fd=os.open(str(s['active'])+'.train.lock',os.O_RDWR|os.O_CREAT,0o600)
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    monkeypatch.setattr(budget,'free_bytes',lambda _:100*1024**2)
    try:
        b=StorageBudgetManager(SimpleNamespace(path=s['active']),canonical_journal=s['base'])
        out=await b.recover()
        assert out['status']=='completed' and out['files']==1
    finally:os.close(fd);cap.close()


def test_capability_changes_epoch_identity_without_releasing_stable_lock(epoch_site):
    s=epoch_site
    cap=OnlinePeerCapability(SimpleNamespace(path=s['active']),base_journal=s['base'])
    try:
        assert cap.marker is not None
        original_fd=cap._stable_fd
        next_journal=s['root']/'journals'/'epoch-00000008.sqlite3'
        next_journal.write_bytes(b'next signed writer')
        pointer=json.loads((s['root']/'active-epoch.json').read_text())
        pointer['epoch']=8
        (s['root']/'active-epoch.json').write_text(json.dumps(pointer))
        cap.switch_journal(next_journal)
        marker=json.loads(cap.marker.read_text())
        assert marker['active_journal']==str(next_journal)
        assert cap._stable_fd==original_fd
    finally:cap.close()


def test_retired_original_journal_lock_still_blocks_legacy_trainer(epoch_site):
    s=epoch_site
    lock=Path(str(s['base'])+'.train.lock')
    fd=os.open(lock,os.O_CREAT|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(PatchError,match='without v150.58'):
            sweep(s['base'])
    finally:os.close(fd)
    assert _blob_path(s['store'],s['orphan']).exists()


def test_retired_previous_epoch_lock_without_database_blocks(epoch_site):
    s=epoch_site
    retired=s['root']/'journals'/'epoch-00000006.sqlite3'
    fd=os.open(str(retired)+'.train.lock',os.O_CREAT|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(PatchError,match='without v150.58'):
            sweep(s['base'])
    finally:os.close(fd)
    assert _blob_path(s['store'],s['orphan']).exists()
