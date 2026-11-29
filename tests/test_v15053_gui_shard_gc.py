"""End-to-end offline GUI-shard GC with rollback, manifest and multi-peer locks."""
from __future__ import annotations

import fcntl
import hashlib
import os
from pathlib import Path

import pytest

from patchlib.core import PatchError
from patchlib.gui_shard_gc_v15053 import (preview,stage,purge,restore,gui_paths)
from patchlib.shards import manifest_bytes,read_manifest,verify_shards,shard_map,save_object,_blob_path


def _manifest(path,blob,*,seq=1):
    digest=hashlib.sha256(blob).hexdigest()
    meta={'format':'kcia-sharded-state','version':1,'model_id':'test/model',
          'revision':'main','peer_id':'p'+'a'*32,'seq':seq,
          'shard_bytes':65536,'total_tensor_bytes':len(blob),
          'tensors':[{'name':'param','entry':'tensors/000000.bin',
                      'dtype':'torch.uint8','shape':[len(blob)],'bytes':len(blob),
                      'sha256':digest,'shards':[{'sha256':digest,'size':len(blob)}]}]}
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_bytes(manifest_bytes(meta))
    return digest


@pytest.fixture
def room(tmp_path):
    root=tmp_path/'.kcia-gui'/'rooms'/'testroom'
    profile='peer-'+'1'*16
    peer=root/'peers'/profile
    peer.mkdir(parents=True)
    journal=peer/'events.sqlite3';journal.write_bytes(b'signed-history-must-remain')
    store=root/'models'/profile;store.mkdir(parents=True)
    (store/'objects').mkdir()
    check=root/'checkpoints'/profile
    check.mkdir(parents=True)
    a=b'a'*1024;b=b'b'*2048;c=b'c'*3000
    sha_a=save_object(store,a)
    sha_b=save_object(store,b)
    sha_c=save_object(store,c)
    cp=check/'effective-001.shards.json'
    _manifest(cp,a)
    return {'journal':journal,'root':root,'profile':profile,'store':store,
            'check':check,'checkpoint':cp,'a':sha_a,'b':sha_b,'c':sha_c,
            'signed':journal.read_bytes(),'blob_b':b,'blob_c':c}


def test_readonly_preview_is_not_destructive(room):
    journal=room['journal']
    before={p: p.read_bytes() for p in (room['store']/'objects').rglob('*.shard')}
    result=preview(journal)
    assert result['mode']=='preview'
    assert result['manifests']==1
    assert result['orphan_candidates']==2
    assert result['candidate_logical_bytes']==2048+3000
    assert {p:p.read_bytes() for p in before}==before
    assert journal.read_bytes()==room['signed']


def test_staged_gc_can_be_restored_without_losing_checkpoint(room):
    j=room['journal'];store=room['store']
    with pytest.raises(PatchError,match='offline-confirmed'):
        stage(j)
    result=stage(j,offline_confirmed=True)
    assert result['files']==2
    assert result['bytes']==2048+3000
    assert not _blob_path(store,room['b']).exists()
    verify_shards(read_manifest(room['checkpoint']),store)
    returned=restore(j,result['run_id'],offline_confirmed=True)
    assert returned['restored_files']==2
    assert _blob_path(store,room['b']).read_bytes()==room['blob_b']
    assert j.read_bytes()==room['signed']
    assert preview(j)['orphan_candidates']==2


def test_purge_only_exclusive_unreferenced_and_keeps_signed_events(room):
    j=room['journal'];store=room['store']
    result=stage(j,offline_confirmed=True)
    report=purge(j,result['run_id'],offline_confirmed=True)
    assert report['purged_files']==2
    assert report['purged_logical_bytes']==5048
    assert _blob_path(store,room['a']).exists()
    assert not _blob_path(store,room['b']).exists()
    assert not _blob_path(store,room['c']).exists()
    verify_shards(read_manifest(room['checkpoint']),store)
    assert j.read_bytes()==room['signed']
    assert preview(j)['orphan_candidates']==0
    with pytest.raises(PatchError,match='already restored'):
        purge(j,result['run_id'],offline_confirmed=True)


def test_reference_added_during_quarantine_is_restored_before_purge(room):
    staged=stage(room['journal'],offline_confirmed=True)
    _manifest(room['check']/'effective-002.shards.json',room['blob_b'],seq=2)
    result=purge(room['journal'],staged['run_id'],offline_confirmed=True)
    assert result['restored_newly_referenced_files']==1
    assert result['purged_files']==1
    assert _blob_path(room['store'],room['b']).read_bytes()==room['blob_b']
    assert not _blob_path(room['store'],room['c']).exists()
    verify_shards(read_manifest(room['check']/'effective-002.shards.json'),room['store'])


def test_other_profile_manifest_protects_shared_digest(room):
    other=room['root']/'checkpoints'/('peer-'+'2'*16)
    _manifest(other/'another.shards.json',room['blob_b'])
    assert preview(room['journal'])['orphan_candidates']==1
    staged=stage(room['journal'],offline_confirmed=True)
    assert staged['files']==1
    assert _blob_path(room['store'],room['b']).exists()
    assert _blob_path(room['store'],room['c']).exists() is False


def test_corrupt_manifest_is_fail_closed_even_when_other_is_valid(room):
    (room['check']/'suspicious.shards.json').write_text('{garbage')
    with pytest.raises((PatchError,ValueError)):
        preview(room['journal'])
    with pytest.raises((PatchError,ValueError)):
        stage(room['journal'],offline_confirmed=True)
    assert _blob_path(room['store'],room['b']).exists()


def test_hardlinked_unreferenced_blobs_are_retained(room,tmp_path):
    outside=tmp_path/'external-reader';outside.mkdir()
    os.link(_blob_path(room['store'],room['b']),outside/'pinned.shard')
    assert preview(room['journal'])['orphan_candidates']==1
    run=stage(room['journal'],offline_confirmed=True)
    assert run['files']==1
    assert _blob_path(room['store'],room['b']).exists()
    assert (outside/'pinned.shard').read_bytes()==room['blob_b']


def test_running_peer_blocks_mutation_across_entire_room(room):
    other=room['root']/'peers'/('peer-'+'2'*16)
    other.mkdir();journal=other/'events.sqlite3';journal.write_bytes(b'present')
    lock=Path(str(journal)+'.train.lock')
    fd=os.open(lock,os.O_CREAT|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(PatchError,match='active KCIA trainer'):
            stage(room['journal'],offline_confirmed=True)
    finally:os.close(fd)
    assert preview(room['journal'])['orphan_candidates']==2


def test_symlink_store_and_object_refused(room,tmp_path):
    victim=tmp_path/'victim';victim.write_bytes(b'transient data')
    link=room['store']/'objects'/'ab'
    link.symlink_to(victim)
    with pytest.raises(PatchError):stage(room['journal'],offline_confirmed=True)
    assert victim.read_bytes()==b'transient data'
    link.unlink()
    path=_blob_path(room['store'],room['c'])
    path.unlink()
    path.symlink_to(victim)
    with pytest.raises(PatchError):preview(room['journal'])
    assert victim.read_bytes()==b'transient data'


def test_partial_crash_stage_can_be_restored_without_plan_reexecution(room):
    result=stage(room['journal'],offline_confirmed=True)
    run=room['root']/'.gui-shard-gc-quarantine'/room['profile']/result['run_id']
    # Simulate an interrupted operation: mark preparing, restore both blobs.
    from patchlib.gui_shard_gc_v15053 import _replace_state
    _replace_state(run/'state.json','preparing')
    with pytest.raises(PatchError,match='incomplete'):
        purge(room['journal'],result['run_id'],offline_confirmed=True)
    answer=restore(room['journal'],result['run_id'],offline_confirmed=True)
    assert answer['restored_files']==2
    assert _blob_path(room['store'],room['b']).exists()


def test_changed_candidate_inode_before_staging_is_rejected(room,monkeypatch):
    from patchlib import gui_shard_gc_v15053 as gc
    real=gc._verify_exact
    def mutating(path,record,**kw):
        if path==_blob_path(room['store'],room['b']):
            path.write_bytes(b'new')
        return real(path,record,**kw)
    monkeypatch.setattr(gc,'_verify_exact',mutating)
    with pytest.raises(PatchError,match='changed after planning'):
        stage(room['journal'],offline_confirmed=True)
    assert room['journal'].read_bytes()==room['signed']


def test_rejects_path_traversal_through_run_id(room):
    with pytest.raises(PatchError,match='invalid GUI GC run id'):
        purge(room['journal'],'../../outside',offline_confirmed=True)



def test_disk_report_distinguishes_quarantine_from_freed_space(room):
    from patchlib.disk_health_v86 import snapshot_cache_report
    before=snapshot_cache_report(room['journal'])
    assert before['GUI GC quarantine (not freed)']==0
    mark=stage(room['journal'],offline_confirmed=True)
    staged=snapshot_cache_report(room['journal'])
    assert staged['GUI GC quarantine (not freed)']>=5048
    assert staged['GUI model object store']<before['GUI model object store']
    purge(room['journal'],mark['run_id'],offline_confirmed=True)
    finished=snapshot_cache_report(room['journal'])
    assert finished['GUI GC quarantine (not freed)']<staged['GUI GC quarantine (not freed)']


def test_purged_run_cannot_be_falsely_restored(room):
    mark=stage(room['journal'],offline_confirmed=True)
    purge(room['journal'],mark['run_id'],offline_confirmed=True)
    with pytest.raises(PatchError,match='already permanently purged'):
        restore(room['journal'],mark['run_id'],offline_confirmed=True)


def test_v15096_offline_gc_obeys_shared_store_lease(room):
    from patchlib.online_storage_gc_v15057 import store_use_lease
    with store_use_lease(room['store']):
        with pytest.raises(PatchError, match='active checkpoint reader/writer'):
            stage(room['journal'], offline_confirmed=True)
    assert _blob_path(room['store'],room['b']).exists()


def test_v15096_offline_gc_checks_retired_epoch_lock(room):
    folder=Path(str(room['journal'])+'.live-epoch')/'journals'
    folder.mkdir(parents=True)
    lock=folder/'epoch-00000007.sqlite3.train.lock'
    fd=os.open(lock,os.O_CREAT|os.O_RDWR,0o600)
    try:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with pytest.raises(PatchError,match='active trainer or epoch writer'):
            stage(room['journal'],offline_confirmed=True)
    finally:os.close(fd)


def test_v15096_pending_retention_blocks_shard_gc(room):
    root=room['root']/'.kcia-retention-quarantine'/room['profile']/('gc-'+'a'*24)
    root.mkdir(parents=True)
    (root/'state.json').write_text('{"state":"staged"}')
    with pytest.raises(PatchError,match='retention quarantine'):
        stage(room['journal'],offline_confirmed=True)
    assert _blob_path(room['store'],room['b']).exists()


def test_v15096_online_gc_checks_other_profile_quarantine(room):
    from patchlib.online_storage_gc_v15057 import sweep
    old=room['root']/'.gui-shard-gc-quarantine'/('peer-'+'2'*16)/('gc-'+'a'*24)/'objects'/'ab'
    old.mkdir(parents=True)
    (old/('ab'+'1'*62+'.shard')).write_bytes(b'quarantined')
    with pytest.raises(PatchError,match='old GUI GC quarantine'):
        sweep(room['journal'])


def test_v15096_purge_started_cannot_be_reported_restored(room):
    from patchlib.gui_shard_gc_v15053 import _replace_state
    result=stage(room['journal'],offline_confirmed=True)
    run=room['root']/'.gui-shard-gc-quarantine'/room['profile']/result['run_id']
    _replace_state(run/'state.json','purging')
    with pytest.raises(PatchError,match='purge already begun'):
        restore(room['journal'],result['run_id'],offline_confirmed=True)


def test_v15096_lock_rejects_nonregular_inode(room):
    from patchlib.gui_shard_gc_v15053 import _open_gc_lock
    path=room['root']/'test-fifo.lock'
    os.mkfifo(path)
    with pytest.raises(PatchError,match='unsafe GC lock inode'):
        _open_gc_lock(path)


def test_v15096_retention_uses_exact_parsed_manifest(room,monkeypatch):
    from patchlib import checkpoint_retention_v15059 as retention
    def unexpected(*args,**kwargs):
        raise AssertionError('manifest must not be reopened')
    monkeypatch.setattr(retention,'read_manifest',unexpected)
    maps,fingerprints,_=retention._roots(room['root'])
    assert maps[room['checkpoint']]=={room['a']:1024}
    assert room['checkpoint'] in fingerprints
