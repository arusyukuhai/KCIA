"""v150.57 online mark/sweep: root integrity, writer leases and fail-closed policy."""
import fcntl
import hashlib
import json
import os
import time
from pathlib import Path

import pytest

from patchlib.core import PatchError
from patchlib.online_storage_gc_v15057 import (
    sweep, store_use_lease, OnlinePeerCapability, _peer_marker, room_for_gui_store,
)
from patchlib.storage_budget_v15057 import StorageBudgetManager
from patchlib.shards import save_object, _blob_path, manifest_bytes, verify_shards, read_manifest


@pytest.fixture
def site(tmp_path):
    room=tmp_path/'.kcia-gui'/'rooms'/'a_room'
    profile='peer-'+'1'*16
    parent=room/'peers'/profile
    parent.mkdir(parents=True)
    journal=parent/'events.sqlite3';journal.write_bytes(b'important signed bytes')
    store=room/'models'/profile
    (store/'objects').mkdir(parents=True)
    checkpoint=room/'checkpoints'/profile/'effective.shards.json'
    checkpoint.parent.mkdir(parents=True)
    live=b'x'*4096;old=b'y'*8192
    good=save_object(store,live);orphan=save_object(store,old)
    meta={'format':'kcia-sharded-state','version':1,'model_id':'x',
          'revision':'rev','peer_id':'a','seq':1,'shard_bytes':65536,
          'total_tensor_bytes':len(live),'tensors':[{'name':'weight',
          'entry':'tensors/000000.bin','dtype':'torch.uint8','shape':[len(live)],
          'bytes':len(live),'sha256':good,'shards':[{'sha256':good,'size':len(live)}]}]}
    checkpoint.write_bytes(manifest_bytes(meta))
    # simulated aged orphan (24 hours cutoff); fresh objects are excluded
    oldpath=_blob_path(store,orphan)
    stamp=time.time()-72*3600
    os.utime(oldpath,(stamp,stamp))
    return locals()


def test_preview_does_not_delete(site):
    o=_blob_path(site['store'],site['orphan'])
    preview=sweep(site['journal'],dry_run=True)
    assert preview['files']==1
    assert o.exists()
    assert site['journal'].read_bytes()==b'important signed bytes'


def test_online_sweep_preserves_referenced_and_signed(site):
    res=sweep(site['journal'])
    assert res['status']=='completed' and res['files']==1
    assert not _blob_path(site['store'],site['orphan']).exists()
    verify_shards(read_manifest(site['checkpoint']),site['store'])
    assert site['journal'].read_bytes()==b'important signed bytes'


def test_fresh_orphan_not_reclaimed(site):
    p=_blob_path(site['store'],site['orphan'])
    os.utime(p,None)
    assert sweep(site['journal'])['files']==0
    assert p.exists()


def test_manifest_in_other_profile_protects_digest(site):
    path=site['room']/'checkpoints'/('peer-'+'2'*16)/'copied.shards.json'
    path.parent.mkdir()
    meta=json.loads(site['checkpoint'].read_bytes())
    meta['tensors'][0]['shards'][0]['sha256']=site['orphan']
    meta['tensors'][0]['shards'][0]['size']=8192
    meta['tensors'][0]['shape']=[8192]
    meta['tensors'][0]['bytes']=8192
    meta['tensors'][0]['sha256']=site['orphan']
    meta['total_tensor_bytes']=8192
    path.write_bytes(manifest_bytes(meta))
    assert sweep(site['journal'])['files']==0
    assert _blob_path(site['store'],site['orphan']).exists()


def test_active_legacy_trainer_causes_fail_closed(site):
    lock=Path(str(site['journal'])+'.train.lock')
    fd=os.open(lock,os.O_CREAT|os.O_RDWR)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(PatchError,match='without v150.58'):
            sweep(site['journal'])
    finally:os.close(fd)
    assert _blob_path(site['store'],site['orphan']).exists()


def test_active_cooperating_trainer_is_permitted(site):
    cap=OnlinePeerCapability(site['journal'])
    cap.beat()
    lock=Path(str(site['journal'])+'.train.lock')
    fd=os.open(lock,os.O_CREAT|os.O_RDWR)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert sweep(site['journal'])['files']==1
    finally:
        os.close(fd);cap.close()


def test_checkpoint_export_lease_blocks_online_gc(site):
    with store_use_lease(site['store']):
        res=sweep(site['journal'])
        assert res['status']=='busy'
    assert _blob_path(site['store'],site['orphan']).exists()


def test_hardlinks_not_deleted(site,tmp_path):
    other=tmp_path/'elsewhere'
    os.link(_blob_path(site['store'],site['orphan']),other)
    assert sweep(site['journal'])['files']==0
    assert other.read_bytes()==b'y'*8192


def test_malformed_manifest_blocks_gc(site):
    (site['checkpoint'].parent/'corrupt.shards.json').write_text('INVALID')
    with pytest.raises((PatchError,ValueError)):
        sweep(site['journal'])
    assert _blob_path(site['store'],site['orphan']).exists()


def test_online_gc_does_not_operate_on_other_store(site,tmp_path):
    assert room_for_gui_store(tmp_path/'objects') is None
    with store_use_lease(tmp_path/'objects'):
        pass


def test_storage_budget_forecast_and_hysteresis(site,monkeypatch):
    import patchlib.storage_budget_v15057 as budget
    b=StorageBudgetManager(site['journal'],reserve_mib=512,
                           estimated_signed_bytes=90*1024**2)
    monkeypatch.setattr(budget,'free_bytes',lambda _: 500*1024**2)
    assert b.pressure()['shortfall_bytes']>0
    b.observe_signed_wire(130*1024**2)
    assert b.predicted_signed_bytes>=130*1024**2


@pytest.mark.asyncio
async def test_budget_recovers_then_throttles(site,monkeypatch):
    import patchlib.storage_budget_v15057 as budget
    count=[]
    def clean(journal,**kwargs):
        count.append(1)
        return {'status':'completed','files':1,'freed_estimate':8192}
    monkeypatch.setattr(budget,'sweep',clean)
    monkeypatch.setattr(budget,'free_bytes',lambda _: 100*1024**2)
    b=StorageBudgetManager(site['journal'],cooldown_seconds=60)
    assert (await b.recover())['files']==1
    assert (await b.recover())['status']=='cooldown'
    assert len(count)==1


def test_fast_resume_reuses_verified_gui_object_hardlink(site):
    payload=b'x'*4096
    source=_blob_path(site['store'],site['a'] if 'a' in site else site['good'])
    resume=site['journal'].with_name(site['journal'].name+'.fast-resume')/'store'
    digest=save_object(resume,payload)
    dest=_blob_path(resume,digest)
    assert dest.stat().st_ino==source.stat().st_ino
    assert dest.stat().st_nlink>=2
    assert dest.read_bytes()==payload
    assert sweep(site['journal'])['status']=='completed'
    assert dest.read_bytes()==payload


def test_fast_resume_does_not_link_different_payload(site):
    resume=site['journal'].with_name(site['journal'].name+'.fast-resume')/'store'
    digest=save_object(resume,b'different')
    assert _blob_path(resume,digest).read_bytes()==b'different'


def test_real_checkpoint_writer_holds_lease_until_manifest_published(site):
    import threading
    import torch
    from patchlib.shards import export_state_sharded
    entered=threading.Event();release=threading.Event();exceptions=[]
    model=torch.nn.Linear(2,2)
    path=site['checkpoint'].parent/'inflight.shards.json'
    def saver(data):
        entered.set()
        if not release.wait(5):raise TimeoutError('test checkpoint writer blocked too long')
        return save_object(site['store'],data)
    def run():
        try:
            export_state_sharded(model,site['store'],path,model_id='x',
                revision='rev',peer_id='a',shard_bytes=65536,
                save_shard=saver)
        except Exception as exc:exceptions.append(exc)
    thread=threading.Thread(target=run)
    thread.start()
    try:
        assert entered.wait(5)
        assert sweep(site['journal'])['status']=='busy'
        assert _blob_path(site['store'],site['orphan']).exists()
    finally:
        release.set();thread.join(timeout=8)
    assert not thread.is_alive() and not exceptions
    verify_shards(read_manifest(path),site['store'])


@pytest.mark.asyncio
async def test_signed_append_wait_can_retry_gc_without_losing_prepared_wire():
    import asyncio
    from patchlib.disk_health_v86 import DiskPressureError
    from patchlib.signed_append_wait_v15049 import wait_for_signed_append_capacity
    checks=[];sweeps=[]
    def check(*args,**kwargs):
        checks.append(1)
        if len(checks)<=2:raise DiskPressureError('not enough space')
    async def recover():sweeps.append(1)
    async def no_sleep(_):await asyncio.sleep(0)
    assert await wait_for_signed_append_capacity(
        'test',reserve_mib=512,additional_bytes=64*1024**2,
        shutdown=asyncio.Event(),on_hold=lambda _:None,
        on_pressure_async=recover,sleep=no_sleep,space_check=check)
    assert len(checks)==3 and len(sweeps)==2


def test_trainer_capability_stable_lock_across_epoch_handoff(site):
    from types import SimpleNamespace
    cap=OnlinePeerCapability(SimpleNamespace(path=site['journal']))
    assert cap._stable_fd is not None
    lock_path=cap.marker.with_suffix('.lock')
    probe=os.open(lock_path,os.O_RDWR)
    try:
        with pytest.raises(BlockingIOError):
            fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
    finally:os.close(probe)
    cap.close()
    probe=os.open(lock_path,os.O_RDWR)
    try:fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
    finally:os.close(probe)
