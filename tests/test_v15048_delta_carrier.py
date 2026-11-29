"""Authenticated ShardSession carrier reconstructs existing delta-first bytes."""
import hashlib
from pathlib import Path
import pytest
from patchlib.core import PatchError
from patchlib.epoch_delta_carrier_v15048 import (
    export_candidate_carrier,import_candidate_carrier,carrier_identity,MODEL_ID)
from patchlib.shards import read_manifest,shard_map,verify_shards
from patchlib.epoch_delta_candidate_v15047 import verify_delta_candidate
from test_v15047_delta_first_quorum import export, setting


def test_web_rtc_carrier_roundtrip(setting,tmp_path):
    candidate,p,pages=export(setting)
    tx=tmp_path/'tx';rx=tmp_path/'rx'
    m=tmp_path/'carrier.fmanifest';store=tx/'store';rxstore=rx/'store'
    h=export_candidate_carrier(candidate,store,m,epoch=2,manifest_hash=p['manifest'],
                                peer_id='alice',shard_bytes=65536)
    meta=read_manifest(m)
    assert meta['model_id']==MODEL_ID
    assert carrier_identity(meta)==(2,p['manifest'])
    # Fake a completed _verified_ ShardSession: the real channel only transfers
    # objects from its signed manifest and checks each hash before commit.
    from patchlib.shards import _blob_path,save_object
    for digest,size in shard_map(meta).items():
        data=_blob_path(store,digest).read_bytes()
        assert len(data)==size
        assert save_object(rxstore,data)==digest
    verify_shards(meta,rxstore)
    source=tmp_path/'bob-reconstructed'
    assert import_candidate_carrier(m,rxstore,source)[0:2]==(2,p['manifest'])
    for file in candidate.rglob('*'):
        if file.is_file() and file.name!='.owner.lock':
            assert (source/file.relative_to(candidate)).read_bytes()==file.read_bytes()
    bob=setting['ledgers']['bob']
    check=verify_delta_candidate(ledger=bob,proposal=p,
       parent_manifest=setting['parent_manifest'],parent_store=setting['parent_store'],archive=source)
    assert check['manifest_sha256']==p['manifest']


def test_wrong_carrier_identity_refuses_activation(setting,tmp_path):
    candidate,p,pages=export(setting)
    store=tmp_path/'store';manifest=tmp_path/'carrier.fmanifest'
    with pytest.raises(PatchError):
        export_candidate_carrier(candidate,store,manifest,epoch=2,manifest_hash='0'*64,
                                 peer_id='alice',shard_bytes=65536)
    assert not manifest.exists()


def test_carrier_cannot_overwrite_received_checkpoint(setting,tmp_path):
    candidate,p,pages=export(setting)
    store=tmp_path/'store';manifest=tmp_path/'carrier.fmanifest'
    export_candidate_carrier(candidate,store,manifest,epoch=2,manifest_hash=p['manifest'],
                             peer_id='alice',shard_bytes=65536)
    target=tmp_path/'existing';target.mkdir();marker=target/'retain';marker.write_text('safe')
    with pytest.raises(PatchError):import_candidate_carrier(manifest,store,target)
    assert marker.read_text()=='safe'
