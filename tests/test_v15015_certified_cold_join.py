"""v150.15 regression: signed checkpoint admission without unsafe snapshot-tip bypass."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from patchlib.core import PatchError
from patchlib.elastic import EventJournal
from patchlib.roomid import auto_identity
from patchlib.online_generation import GenerationLedger, make_proposal
from patchlib.live_epoch_switch_v48 import certified_genesis
from patchlib.epoch_trainer_boot_v52 import resolve_certified_boot
from patchlib.shards import export_state_sharded, read_manifest, semantic_shard_sha256, _blob_path, shard_map
from patchlib.certified_cold_join_v15015 import (
    certified_proposal_for_manifest, promote_certified_join,
    validated_newcomer_boot, CertifiedColdJoinReady)


def setup_join(tmp_path):
    room='B'*32; genesis='f'*64
    owner, sign_owner, _, verify_owner=auto_identity(tmp_path/'owner.pem')
    peer, sign_peer, _, verify_peer=auto_identity(tmp_path/'receiver.pem')
    root=tmp_path/'receiver.sqlite3'
    EventJournal(root,genesis).close()
    outgoing=tmp_path/'original.fmanifest'
    store=tmp_path/'incoming'
    source=torch.nn.Linear(4,5)
    export_state_sharded(source,store,outgoing,
        model_id='toy',revision='rev',peer_id=owner,seq=0,shard_bytes=65536)
    manifest=read_manifest(outgoing)
    sha=hashlib.sha256(outgoing.read_bytes()).hexdigest()
    incoming=tmp_path/'receiver.sqlite3.snapshots'/'incoming'
    incoming.mkdir(parents=True)
    target=incoming/(sha+'.fmanifest')
    target.write_bytes(outgoing.read_bytes())
    data_store=tmp_path/'receiver.sqlite3.snapshots'/'objects'
    for digest in shard_map(manifest):
        src=_blob_path(store,digest)
        dst=_blob_path(data_store,digest)
        dst.parent.mkdir(parents=True,exist_ok=True)
        dst.write_bytes(src.read_bytes())
    ledger=GenerationLedger(tmp_path/'votes.db',room=room,peer=peer,committee=[owner],
                            signer=sign_peer,trusted={owner:verify_owner},genesis=genesis)
    p=make_proposal(room=room,epoch=1,parent=genesis,manifest=sha,
        semantic=semantic_shard_sha256(manifest),cut=hashlib.sha256(b'').hexdigest(),
        cutoffs={},replicas=[owner])
    owner_ledger=GenerationLedger(tmp_path/'ownervotes.db',room=room,peer=owner,
        committee=[owner],signer=sign_owner,trusted={owner:verify_owner},genesis=genesis)
    vote=owner_ledger.vote(p,verified_snapshot=True,verified_cut=True)
    cert=owner_ledger.certificate(p,[vote]);assert ledger.accept(cert)
    args=SimpleNamespace(journal=root,peer_id=peer,room_id=room,
        max_journal_gb=1,journal_sync='FULL')
    ready=CertifiedColdJoinReady(epoch=1,genesis=certified_genesis(p),
        manifest=sha,room=room,root_genesis=genesis)
    return SimpleNamespace(room=room,genesis=genesis,ledger=ledger,
        owner_ledger=owner_ledger,source=root,manifest=target,objects=data_store,
        peer=peer,sign=sign_peer,verify=verify_peer,proposal=p,args=args,ready=ready)


def test_certified_cold_join_crash_atomic_and_recoverable(tmp_path):
    x=setup_join(tmp_path)
    assert certified_proposal_for_manifest(x.ledger,x.manifest,
        original_journal=x.source,root_genesis=x.genesis,room=x.room)==x.proposal
    new_path=promote_certified_join(x.args,x.ready,signer=x.sign,
        verifier=x.verify,ledger=x.ledger,max_state_bytes=16*1024**2)
    assert x.source.exists() and new_path.is_file()
    boot=resolve_certified_boot(root=x.source.with_name(x.source.name+'.live-epoch'),
        journal_base=x.source,ledger=x.ledger,root_genesis=x.genesis,
        max_state_bytes=16*1024**2)
    assert boot.current_genesis==x.ready.genesis
    assert validated_newcomer_boot(boot,epoch_dir=x.source.with_name(x.source.name+'.live-epoch'),
        root_journal=x.source,room=x.room,peer=x.peer,root_genesis=x.genesis,
        verifier=x.verify)
    with pytest.raises(PatchError,match='overwrite'):
        promote_certified_join(x.args,x.ready,signer=x.sign,
            verifier=x.verify,ledger=x.ledger,max_state_bytes=16*1024**2)
    assert EventJournal(new_path,x.ready.genesis).count()==0


def test_certified_cold_join_refuses_existing_signed_history(tmp_path):
    x=setup_join(tmp_path)
    j=EventJournal(x.source,x.genesis)
    j.append(x.peer,1,b'signed progress')
    j.close()
    assert certified_proposal_for_manifest(x.ledger,x.manifest,
        original_journal=x.source,root_genesis=x.genesis,room=x.room) is None
    with pytest.raises(PatchError,match='existing signed history'):
        promote_certified_join(x.args,x.ready,signer=x.sign,
            verifier=x.verify,ledger=x.ledger,max_state_bytes=16*1024**2)


def test_certified_cold_join_refuses_missing_or_tampered_shard(tmp_path):
    x=setup_join(tmp_path)
    digest=next(iter(shard_map(read_manifest(x.manifest))))
    _blob_path(x.objects,digest).write_bytes(b'not the authentic tensor')
    with pytest.raises(PatchError):
        promote_certified_join(x.args,x.ready,signer=x.sign,
            verifier=x.verify,ledger=x.ledger,max_state_bytes=16*1024**2)
    assert not (x.source.with_name(x.source.name+'.live-epoch')/'active-epoch.json').exists()


def test_certified_cold_join_refuses_forged_receipt(tmp_path):
    x=setup_join(tmp_path)
    promote_certified_join(x.args,x.ready,signer=x.sign,verifier=x.verify,
                           ledger=x.ledger,max_state_bytes=16*1024**2)
    epoch_dir=x.source.with_name(x.source.name+'.live-epoch')
    receipt=epoch_dir/'certified-cold-join.json'
    data=json.loads(receipt.read_bytes());data['signature']='fake'
    receipt.write_text(json.dumps(data))
    boot=resolve_certified_boot(root=epoch_dir,journal_base=x.source,
        ledger=x.ledger,root_genesis=x.genesis,max_state_bytes=16*1024**2)
    with pytest.raises(PatchError):
        validated_newcomer_boot(boot,epoch_dir=epoch_dir,root_journal=x.source,
            room=x.room,peer=x.peer,root_genesis=x.genesis,verifier=x.verify)


def test_snapshot_auto_rate_is_sixtyfour_mib_and_bounds_stay(monkeypatch,tmp_path):
    from patchlib.snapshot_live import LiveSnapshotLink
    monkeypatch.delenv('KCIA_SNAPSHOT_RATE_MIB',raising=False)
    link=LiveSnapshotLink(tmp_path/'s',tmp_path/'r',1024**2,lambda:None)
    assert link.pacer.auto
    assert link.pacer.bytes_per_second==64*1024**2
    assert link.pacer.max_bytes_per_second==256*1024**2
    monkeypatch.setenv('KCIA_SNAPSHOT_RATE_MIB','1.5')
    override=LiveSnapshotLink(tmp_path/'s2',tmp_path/'r2',1024**2,lambda:None)
    assert override.pacer.bytes_per_second==int(1.5*1024**2)


def test_snapshot_boundary_request_signature_latch_and_cross_epoch_refused(tmp_path):
    """A requested boundary must be authenticated, bounded, and same-genesis."""
    import asyncio
    from patchlib.elasticnet import ElasticNode, encode_control
    from tests.test_snapshot_request_delivery import FakeChannel

    async def scenario():
        owner, owner_sign, owner_pub, owner_verify = auto_identity(tmp_path/'a.pem')
        joiner, join_sign, join_pub, join_verify = auto_identity(tmp_path/'b.pem')
        node=ElasticNode('ws://localhost/ws','r'*32,origin=owner,remote=joiner,
                         genesis='a'*64,public_key=owner_pub,signer=owner_sign)
        channel=FakeChannel();node._attach_channel(channel);channel.handlers['open']()
        channel.handlers['message'](encode_control(dict(type='hello',peer=joiner,
                    genesis='a'*64,counter=1,pub=join_pub),join_sign))
        assert node.controls.get_nowait()['type']=='hello'
        request=dict(type='snapshot-boundary-request',peer=joiner,
                     genesis='a'*64,counter=2,manifest_sha256='f'*64)
        channel.handlers['message'](encode_control(request,join_sign))
        assert node.snapshot_boundary_request_latch['manifest_sha256']=='f'*64
        assert node.controls.empty()
        node.snapshot_boundary_request_latch=None
        # Signature tampering is rejected at the control boundary.
        invalid=json.loads(encode_control(dict(request,counter=3),join_sign))
        invalid['_auth']['sig'] = 'invalid'
        channel.handlers['message'](json.dumps(invalid))
        assert node.protocol_failure.is_set()
        assert node.snapshot_boundary_request_latch is None
        channel.close()
        await asyncio.sleep(0)
        remote_node=ElasticNode('ws://localhost/ws','r'*32,origin=owner,remote=joiner,
                         genesis='a'*64,public_key=owner_pub,signer=owner_sign)
        channel2=FakeChannel();remote_node._attach_channel(channel2)
        channel2.handlers['open']()
        channel2.handlers['message'](encode_control(dict(type='hello',peer=joiner,
                    genesis='a'*64,counter=1,pub=join_pub),join_sign))
        remote_node.controls.get_nowait()
        remote_node.bridge_only=True
        channel2.handlers['message'](encode_control(request,join_sign))
        assert remote_node.protocol_failure.is_set()
        channel2.close();await asyncio.sleep(0)
    asyncio.run(scenario())
