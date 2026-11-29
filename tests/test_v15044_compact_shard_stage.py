"""Certified epoch staging: no silent disk leak, no unverified publication."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import threading

import pytest
import torch

from patchlib.core import PatchError
from patchlib.epoch_shard_stage_v15044 import (
    CertifiedShardStage, reclaim_abandoned_stages,
)
from patchlib.shards import (
    _blob_path, export_state_sharded, read_manifest, shard_map, verify_shards,
)


def test_staged_checkpoint_is_byte_identical_to_standard_export(tmp_path):
    model=torch.nn.Sequential(torch.nn.Linear(64,64), torch.nn.Linear(64,12))
    store=tmp_path/'objects'; output=tmp_path/'staged.fmanifest'
    standard=tmp_path/'standard.fmanifest'
    kw=dict(model_id='demo',revision='one',peer_id='alice',seq=9,
            shard_bytes=65536)
    expected=export_state_sharded(model,tmp_path/'reference',standard,**kw)
    with CertifiedShardStage(store) as stage:
        got=export_state_sharded(model,store,output,save_shard=stage,**kw)
        stage.finish()
        assert not list(store.glob('objects/*/*.shard'))
        stage.promote()
    assert got==expected
    assert output.read_bytes()==standard.read_bytes()
    verify_shards(read_manifest(output),store)
    assert not list((store.parent/'.compact-export-staging').glob('stage-*'))


def test_failed_mid_export_cannot_publish_or_strand_new_shards(tmp_path):
    store=tmp_path/'objects'
    original=b'a'*65536
    with pytest.raises(OSError,match='simulated ENOSPC'):
        with CertifiedShardStage(store) as stage:
            stage(original)
            stage.finish()
            raise OSError('simulated ENOSPC')
    assert not list(store.glob('objects/*/*.shard'))
    assert reclaim_abandoned_stages(store)==(0,0)


def test_active_export_never_reclaimed_by_other_process(tmp_path):
    store=tmp_path/'objects'
    with CertifiedShardStage(store) as stage:
        stage(b'c'*65536)
        stage.finish()
        assert reclaim_abandoned_stages(store)==(0,0)
        assert stage.path.is_dir()
    assert reclaim_abandoned_stages(store)==(0,0)


def test_crash_abandoned_stage_cleanup_only_private_unpublished_bytes(tmp_path):
    store=tmp_path/'objects'
    stage=CertifiedShardStage(store).__enter__()
    try:
        digest=stage(b'd'*65536)
        stage.finish()
        # Simulate process death: no __exit__, lock owner gone.
        stage._executor.shutdown(wait=True)
        os.close(stage._fd)
        stage._fd=None
        assert _blob_path(stage.path,digest).is_file()
        n,freed=reclaim_abandoned_stages(store)
        assert n==1 and freed==65536
        assert not _blob_path(store,digest).exists()
        assert not stage.path.exists()
    finally:
        if stage._fd is not None: os.close(stage._fd)


def test_corrupt_shared_object_never_accepted(tmp_path):
    store=tmp_path/'objects'
    data=b'z'*65536
    digest=hashlib.sha256(data).hexdigest()
    corrupt=_blob_path(store,digest)
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b'0'*len(data))
    with pytest.raises(PatchError,match='colliding corrupt'):
        with CertifiedShardStage(store) as stage:
            assert stage(data)==digest
            stage.finish()
            stage.promote()
    assert corrupt.read_bytes()==b'0'*len(data)


def test_duplicate_shards_reuse_one_content_address(tmp_path):
    store=tmp_path/'objects'; data=b'A'*65536
    with CertifiedShardStage(store,workers=2,max_in_flight=3) as stage:
        keys=[stage(data) for _ in range(9)]
        stage.finish()
        assert len(set(keys))==1
        assert len(stage._staged)==1
        stage.promote()
    assert _blob_path(store,keys[0]).read_bytes()==data
    with CertifiedShardStage(store) as again:
        again(data)
        again.finish()
        assert not again._staged
        again.promote()


def test_malicious_stage_symlink_fails_closed(tmp_path):
    store=tmp_path/'objects'
    root=store.parent/'.compact-export-staging'
    victim=tmp_path/'important'; victim.write_text('retain')
    fake=root/('stage-'+'0'*32)
    fake.mkdir(parents=True)
    (fake/'owner.lock').write_bytes(b'')
    (fake/'objects').symlink_to(victim)
    with pytest.raises(PatchError, match='unexpected compact staging object|symlink'):
        reclaim_abandoned_stages(store)
    assert victim.read_text()=='retain'


def test_rejected_cut_has_no_published_objects(tmp_path,monkeypatch):
    # The trained model can be exported, but the certification cut is bad.
    from patchlib.epoch_export_v57 import export_at_step_boundary
    from patchlib.identity import generate_keypair,signer_from_pem
    from patchlib.core import UniversalAdapter
    from patchlib.elastic import EventJournal
    model=torch.nn.Linear(8,4)
    adapter=UniversalAdapter(model,'demo','v1',kind='loha',rank=8)
    journal=EventJournal(tmp_path/'events.sqlite3','a'*64)
    key=tmp_path/'id.key'; public=tmp_path/'id.pub'
    generate_keypair(key,public)
    try:
        def fail_cut(*args,**kwargs):
            raise PatchError('simulated invalid certified-cut')
        import patchlib.epoch_export_v57 as exporter
        monkeypatch.setattr(exporter,'_indexed_frontier',fail_cut)
        with pytest.raises(PatchError,match='invalid certified-cut'):
            export_at_step_boundary(journal=journal,model=model,adapter=adapter,
                store=tmp_path/'store',incoming=tmp_path/'incoming',
                room='test',epoch=1,parent='0'*64,replicas=['alice'],
                signer=signer_from_pem(key),peer='alice',max_state_bytes=2*1024**2,
                shard_bytes=65536)
        assert not list((tmp_path/'store').glob('objects/*/*.shard'))
    finally:journal.close()
