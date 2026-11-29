"""Offline transactional GUI checkpoint retirement regression tests."""
import fcntl
import json
import os
from pathlib import Path
import time

import pytest

from patchlib.core import PatchError
from patchlib.shards import save_object, manifest_bytes, _blob_path
from patchlib.checkpoint_retention_v15059 import (
    preview, stage, restore, purge, assert_no_pending_retention,
)
from patchlib.online_storage_gc_v15057 import sweep


@pytest.fixture
def site(tmp_path):
    room=tmp_path/'.kcia-gui'/'rooms'/'room'
    profile='peer-'+'a'*16
    peer=room/'peers'/profile
    peer.mkdir(parents=True)
    journal=peer/'events.sqlite3'
    journal.write_bytes(b'durable signed journal')
    store=room/'models'/profile
    (store/'objects').mkdir(parents=True)
    cpdir=room/'checkpoints'/profile
    cpdir.mkdir(parents=True)
    objs=[];manifests=[]
    age=time.time()-3*3600
    for number in range(1,7):
        data=f'checkpoint-{number}'.encode()*40
        sha=save_object(store,data)
        meta={'format':'kcia-sharded-state','version':1,'model_id':'test',
            'revision':'1','peer_id':'p','seq':number,
            'shard_bytes':65536,'total_tensor_bytes':len(data),
            'tensors':[{'name':'w','entry':'tensors/000000.bin',
            'dtype':'torch.uint8','shape':[len(data)],'bytes':len(data),
            'sha256':sha,'shards':[{'sha256':sha,'size':len(data)}]}]}
        path=cpdir/f'effective-{number:04d}.shards.json'
        path.write_bytes(manifest_bytes(meta))
        os.utime(path,(age+number,age+number))
        objs.append(sha);manifests.append(path)
    return locals()


def test_preview_keeps_3_and_never_mutates(site):
    before={p:p.read_bytes() for p in site['manifests']}
    result=preview(site['journal'])
    assert result['retire_manifests']==3
    assert result['candidate_objects']==3
    assert result['pin_protections']==0
    assert all(p.read_bytes()==v for p,v in before.items())


def test_stage_restore_preserves_all_signed_and_effective(site):
    s=site
    staged=stage(s['journal'],offline_confirmed=True)
    assert staged['manifests']==3 and staged['objects']==3
    assert not s['manifests'][0].exists()
    assert not _blob_path(s['store'],s['objs'][0]).exists()
    assert s['manifests'][-1].exists()
    assert_no_pending_error(s['journal'])
    restored=restore(s['journal'],staged['run_id'],offline_confirmed=True)
    assert restored['objects']==3 and restored['manifests']==3
    assert all(p.exists() for p in s['manifests'])
    assert all(_blob_path(s['store'],sha).exists() for sha in s['objs'])
    assert s['journal'].read_bytes()==b'durable signed journal'
    assert preview(s['journal'])['retire_manifests']==3


def assert_no_pending_error(journal):
    with pytest.raises(PatchError,match='retention quarantine'):
        assert_no_pending_retention(journal)


def test_purge_requires_external_backup_and_removes_only_retired(site):
    s=site
    run=stage(s['journal'],offline_confirmed=True)['run_id']
    with pytest.raises(PatchError,match='backup-verified'):
        purge(s['journal'],run,offline_confirmed=True)
    out=purge(s['journal'],run,offline_confirmed=True,backup_verified=True)
    assert out['deleted_objects']==3 and out['deleted_manifests']==3
    assert all(not p.exists() for p in s['manifests'][:3])
    assert all(p.exists() for p in s['manifests'][3:])
    assert all(_blob_path(s['store'],sha).exists() for sha in s['objs'][3:])
    assert s['journal'].read_bytes()==b'durable signed journal'
    assert_no_pending_retention(s['journal'])
    assert preview(s['journal'])['retire_manifests']==0


def test_pinned_checkpoint_protected(site):
    s=site
    pin=s['room']/'.kcia-retention-pins.json'
    pin.write_text(json.dumps({'version':1,'keep':[s['profile']+'/'+s['manifests'][0].name]}))
    result=preview(s['journal'])
    assert result['retire_manifests']==2 and result['candidate_objects']==2
    stage_result=stage(s['journal'],offline_confirmed=True)
    assert s['manifests'][0].exists()
    restore(s['journal'],stage_result['run_id'],offline_confirmed=True)


def test_json_reference_pins_checkpoint(site):
    s=site
    (s['room']/'latest-eval.json').write_text(json.dumps({'selected_checkpoint':str(s['manifests'][1])}))
    assert preview(s['journal'])['retire_manifests']==2


def test_keep_preserves_external_manifest_digest(site):
    s=site
    cert=s['room']/'checkpoints'/'certified'/'checkpoint.fmanifest'
    cert.parent.mkdir(parents=True)
    cert.write_bytes(s['manifests'][0].read_bytes())
    result=preview(s['journal'])
    assert result['retire_manifests']==3
    assert result['candidate_objects']==2
    stage_result=stage(s['journal'],offline_confirmed=True)
    assert _blob_path(s['store'],s['objs'][0]).exists()
    restore(s['journal'],stage_result['run_id'],offline_confirmed=True)


def test_active_base_writer_refuses_retirement(site):
    s=site
    lock=Path(str(s['journal'])+'.train.lock')
    fd=os.open(lock,os.O_CREAT|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(PatchError,match='active trainer'):
            stage(s['journal'],offline_confirmed=True)
    finally:os.close(fd)
    assert all(p.exists() for p in s['manifests'])


def test_active_epoch_writer_refuses_retirement(site):
    s=site
    journal=s['peer']/'events.sqlite3.live-epoch'/'journals'/'epoch-00000007.sqlite3'
    journal.parent.mkdir(parents=True)
    journal.write_bytes(b'signed epoch')
    fd=os.open(str(journal)+'.train.lock',os.O_CREAT|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(PatchError,match='active trainer'):
            stage(s['journal'],offline_confirmed=True)
    finally:os.close(fd)


def test_unresolved_retention_blocks_online_gc(site):
    s=site
    run=stage(s['journal'],offline_confirmed=True)['run_id']
    with pytest.raises(PatchError,match='retention quarantine'):
        sweep(s['journal'])
    restore(s['journal'],run,offline_confirmed=True)


def test_broken_retained_checkpoint_blocks_stage(site):
    s=site
    _blob_path(s['store'],s['objs'][-1]).unlink()
    with pytest.raises(PatchError,match='missing or corrupt'):
        stage(s['journal'],offline_confirmed=True)
    assert all(p.exists() for p in s['manifests'])


def test_corrupt_retiring_blob_blocks_stage(site):
    s=site
    _blob_path(s['store'],s['objs'][0]).write_bytes(b'Z'*len(b'checkpoint-1'*40))
    with pytest.raises(PatchError,match='digest mismatch'):
        stage(s['journal'],offline_confirmed=True)
    assert all(p.exists() for p in s['manifests'])


def test_symlinked_manifest_blocks_preview(site):
    s=site
    (s['cpdir']/'aliased.shards.json').symlink_to(s['manifests'][0])
    with pytest.raises(PatchError):preview(s['journal'])


def test_purge_refuses_new_pin_and_restores(site):
    s=site
    run=stage(s['journal'],offline_confirmed=True)['run_id']
    (s['room']/'.kcia-retention-pins.json').write_text(json.dumps({
        'version':1,'keep':[s['profile']+'/'+s['manifests'][0].name]}))
    with pytest.raises(PatchError,match='pinned|referenced'):
        purge(s['journal'],run,offline_confirmed=True,backup_verified=True)
    restore(s['journal'],run,offline_confirmed=True)


def test_restore_after_partial_staging_interruption(site,monkeypatch):
    from patchlib import checkpoint_retention_v15059 as r
    s=site;real_rename=r.os.rename
    counter=[0]
    def interruption(src,dst):
        counter[0]+=1
        if counter[0]==2:raise OSError('injected crash in stage')
        return real_rename(src,dst)
    monkeypatch.setattr(r.os,'rename',interruption)
    with pytest.raises(OSError,match='injected'):
        stage(s['journal'],offline_confirmed=True)
    monkeypatch.setattr(r.os,'rename',real_rename)
    root=s['room']/'.kcia-retention-quarantine'/s['profile']
    runs=list(root.glob('gc-*'))
    assert len(runs)==1
    restored=restore(s['journal'],runs[0].name,offline_confirmed=True)
    assert restored['manifests']==1
    assert all(p.exists() for p in s['manifests'])


def test_retention_does_not_block_new_gui_room_without_journal(tmp_path):
    room=tmp_path/'.kcia-gui'/'rooms'/'new'
    peer=room/'peers'/('peer-'+'f'*16)
    peer.mkdir(parents=True)
    assert_no_pending_retention(peer/'events.sqlite3')


def test_stage_is_offline_explicit(site):
    with pytest.raises(PatchError,match='offline-confirmed'):
        stage(site['journal'])


def test_hardlink_object_is_never_quarantined_or_deleted(site,tmp_path):
    s=site
    duplicate=tmp_path/'external-hardlink'
    os.link(_blob_path(s['store'],s['objs'][0]),duplicate)
    assert preview(s['journal'])['skipped_hardlinks']==1
    run=stage(s['journal'],offline_confirmed=True)['run_id']
    assert _blob_path(s['store'],s['objs'][0]).exists()
    purge(s['journal'],run,offline_confirmed=True,backup_verified=True)
    assert duplicate.read_bytes()==b'checkpoint-1'*40
    assert _blob_path(s['store'],s['objs'][0]).exists()


def test_purge_refuses_additional_manifest_after_quarantine(site):
    s=site
    run=stage(s['journal'],offline_confirmed=True)['run_id']
    extra=s['cpdir']/'newly-published.shards.json'
    extra.write_bytes(s['manifests'][-1].read_bytes())
    with pytest.raises(PatchError,match='new/changed'):
        purge(s['journal'],run,offline_confirmed=True,backup_verified=True)
    extra.unlink()
    restore(s['journal'],run,offline_confirmed=True)


def test_retired_base_journal_uses_certified_epoch_pointer(site):
    s=site
    root=Path(str(s['journal'])+'.live-epoch')
    (root/'journals').mkdir(parents=True)
    active=root/'journals'/'epoch-00000007.sqlite3'
    active.write_bytes(b'durable new signed epoch')
    (root/'active-epoch.json').write_text(json.dumps({
        'format':'kcia-hot-pointer-v1','epoch':7,'genesis':'a'*64,'checkpoint':'b'*64}))
    s['journal'].unlink()
    assert preview(s['journal'])['retire_manifests']==3
    run=stage(s['journal'],offline_confirmed=True)['run_id']
    restore(s['journal'],run,offline_confirmed=True)
    assert active.read_bytes()==b'durable new signed epoch'
    assert not s['journal'].exists()


def test_runtime_version_current():
    from patchlib.release_provenance_v15109 import runtime_source_status
    assert runtime_source_status()['integrity']=='matched'


def test_crash_before_initial_state_can_be_restored(site,monkeypatch):
    from patchlib import checkpoint_retention_v15059 as r
    s=site
    original=r._replace_state
    def fail_first_state(path,value):
        if value=='preparing':raise OSError('injected state initialization crash')
        return original(path,value)
    monkeypatch.setattr(r,'_replace_state',fail_first_state)
    with pytest.raises(OSError,match='injected'):
        stage(s['journal'],offline_confirmed=True)
    monkeypatch.setattr(r,'_replace_state',original)
    root=s['room']/'.kcia-retention-quarantine'/s['profile']
    run=next(root.glob('gc-*'))
    assert_no_pending_error(s['journal'])
    result=restore(s['journal'],run.name,offline_confirmed=True)
    assert result['manifests']==0 and result['objects']==0
    assert all(m.exists() for m in s['manifests'])
