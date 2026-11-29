"""Isolated fault injection: proof forgery, nonempty journals, handshake and file transport."""
from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PrivateFormat, PublicFormat, NoEncryption

from patchlib.core import PatchError, _canonical_json
from patchlib.genesis_autosync_v1509 import (
    attest_source, check_received_archive, empty_unready_journal,
    validate_attestation, promote_received, restore_receipt, AutoGenesisReceived,
)
from patchlib.room_manifest import make_hf_manifest
from patchlib.roomid import auto_identity
from patchlib.state import export_state, semantic_state_sha256
from patchlib.elasticnet import ElasticNode, HandshakeError
from patchlib.elastic import EventJournal


def setup(tmp_path):
    own=Ed25519PrivateKey.generate()
    pub=base64.b64encode(own.public_key().public_bytes(Encoding.Raw,PublicFormat.Raw)).decode('ascii')
    sources=[dict(repo='roneneldan/TinyStories',revision='main',config=None,split='train',columns={'text':'text'},weight=1.)]
    manifest=make_hf_manifest('org/model','main',sources)
    manifest['generation']={'owner':pub}
    folder=tmp_path/'room';folder.mkdir()
    private=folder/'generation-owner.pem'
    private.write_bytes(own.private_bytes(Encoding.PEM,PrivateFormat.PKCS8,NoEncryption()))
    private.chmod(0o600)
    mf=folder/'manifest.json';mf.write_text(json.dumps(manifest))
    # The *same* model can have different base bytes even when the same seed
    # was supplied: no automatic root inference without cryptographic data.
    def archive(name, value):
        model=torch.nn.Linear(2,1,bias=False)
        with torch.no_grad(): model.weight.fill_(value)
        path=tmp_path/name
        export_state(model,path,model_id='org/model',revision='main',peer_id='genesis')
        return path
    source=archive('source.fstate',1.)
    local=archive('wrong.fstate',2.)
    stable={'model_id':'org/model','revision':'main','layout':'same-model-layout',
            'kind':'loha','rank':16,'alpha':1.0,'room_fingerprint':'f'*64,
            'optimizer_protocol':'continual-elastic-fedsum-relora-mixed-async-v6',
            'reinit_every':20}
    left={**stable,'checkpoint_sha256':semantic_state_sha256(source)}
    right={**stable,'checkpoint_sha256':semantic_state_sha256(local)}
    left['revision']='fstate-sha256:'+left['checkpoint_sha256']
    right['revision']='fstate-sha256:'+right['checkpoint_sha256']
    root_left=hashlib.sha256(_canonical_json(left)).hexdigest()
    root_right=hashlib.sha256(_canonical_json(right)).hexdigest()
    room='r'*32
    proof=attest_source(manifest=manifest,manifest_path=mf,room=room,
                        genesis_input=left,genesis=root_left,archive=source,max_bytes=10**7)
    return SimpleNamespace(manifest=manifest,room=room,manifest_file=mf,owner=own,
         source=source,local=local,left=left,right=right,root_left=root_left,root_right=root_right,proof=proof)


def test_owner_signed_proof_and_full_state_verified(tmp_path):
    x=setup(tmp_path)
    assert x.root_left!=x.root_right
    p=validate_attestation(x.proof,manifest=x.manifest,room=x.room,
          genesis_input=x.right, max_bytes=10**7,announced_genesis=x.root_left)
    assert p['semantic']==semantic_state_sha256(x.source)
    assert check_received_archive(x.source,x.proof,manifest=x.manifest,room=x.room,
                                  genesis_input=x.right,max_bytes=10**7)==p
    wrong=copy.deepcopy(x.proof);wrong['payload']['file_bytes']+=1
    with pytest.raises(PatchError, match='signed|invalid|wrong|not signed'):
        validate_attestation(wrong,manifest=x.manifest,room=x.room,genesis_input=x.right,max_bytes=10**7)
    bad_root=copy.deepcopy(x.proof);bad_root['payload']['genesis']='f'*64
    with pytest.raises(PatchError):
        validate_attestation(bad_root,manifest=x.manifest,room=x.room,genesis_input=x.right,max_bytes=10**7)
    bad_context={**x.right,'reinit_every':21}
    with pytest.raises(PatchError,match='room/model/layout/protocol'):
        validate_attestation(x.proof,manifest=x.manifest,room=x.room,genesis_input=bad_context,max_bytes=10**7)
    with pytest.raises(PatchError,match='archive SHA-256'):
        check_received_archive(x.local,x.proof,manifest=x.manifest,room=x.room,genesis_input=x.right,max_bytes=10**7)


def test_no_journal_overwrite_and_persistent_restore(tmp_path):
    x=setup(tmp_path)
    original=tmp_path/'events.sqlite3'
    j=EventJournal(original,x.root_right)
    j.close()
    assert empty_unready_journal(original)
    received=AutoGenesisReceived(x.source,x.proof,original,x.local,x.manifest,x.room,x.right,10**7)
    args=SimpleNamespace(journal=original,room_id=x.room,room_manifest=x.manifest_file,
                         auto_state=True,state_base=str(x.local))
    receipt=promote_received(args,received)
    assert Path(receipt['base']).is_file() and Path(receipt['journal'])!=original
    assert original.is_file() and x.local.is_file(), 'never delete the provisional state or journal'
    assert restore_receipt(args)
    assert Path(args.state_base)==Path(receipt['base'])
    assert Path(args.journal)==Path(receipt['journal'])
    assert semantic_state_sha256(args.state_base)==x.proof['payload']['semantic']


def test_historical_journal_refuses_promote(tmp_path):
    x=setup(tmp_path)
    original=tmp_path/'events.sqlite3'
    j=EventJournal(original,x.root_right)
    with j.db:
        j.db.execute("INSERT INTO meta(name,value) VALUES('initial_ready','1')")
    j.close()
    assert not empty_unready_journal(original)
    args=SimpleNamespace(journal=original)
    incoming=AutoGenesisReceived(x.source,x.proof,original,x.local,x.manifest,x.room,x.right,10**7)
    with pytest.raises(PatchError,match='history or confirmed'):
        promote_received(args,incoming)
    assert original.is_file() and x.local.is_file()


class SimChannel:
    def __init__(self):
        self.readyState='open';self.bufferedAmount=0;self.handlers={};self.peer=None
    def on(self,name):
        def deco(cb):self.handlers[name]=cb;return cb
        return deco
    def send(self,msg):
        if self.peer and self.peer.readyState=='open':
            loop=asyncio.get_running_loop()
            loop.call_soon(lambda: self.peer.handlers['message'](msg))
    def close(self):
        if self.readyState=='closed':return
        self.readyState='closed'
        if 'close' in self.handlers:self.handlers['close']()

def pair():
    a=SimChannel();b=SimChannel();a.peer=b;b.peer=a
    return a,b


def test_signed_hello_accepts_only_owner_attested_bootstrap_and_streams(tmp_path):
    x=setup(tmp_path)
    async def run():
        local,local_sign,local_pub,_=auto_identity(tmp_path/'a.pem')
        remote,remote_sign,remote_pub,_=auto_identity(tmp_path/'b.pem')
        # Source runs under canonical genesis; recipient has an independently
        # initialized, uncommitted genesis and cannot train on that root.
        source=ElasticNode('ws://localhost/ws','x'*32,origin=local,remote=remote,
            genesis=x.root_left,public_key=local_pub,signer=local_sign,
            genesis_bootstrap=dict(room=x.room,manifest_sha=__import__('patchlib.room_manifest',fromlist=['manifest_digest']).manifest_digest(x.manifest),
              manifest_data=x.manifest,genesis_input=x.left,attestation=x.proof,
              source_file=x.source,max_bytes=10**7))
        target=ElasticNode('ws://localhost/ws','x'*32,origin=remote,remote=local,
            genesis=x.root_right,public_key=remote_pub,signer=remote_sign,
            genesis_bootstrap=dict(room=x.room,manifest_sha=__import__('patchlib.room_manifest',fromlist=['manifest_digest']).manifest_digest(x.manifest),
              manifest_data=x.manifest,genesis_input=x.right,
              destination=tmp_path/'downloads',max_bytes=10**7))
        ca,cb=pair();sa,sb=pair()
        source._attach_channel(ca);target._attach_channel(cb)
        source._attach_genesis_channel(sa);target._attach_genesis_channel(sb)
        # Genesis channels are already 'open'; control HELLO sends signed
        # proof and recipient requests the archive without user intervention.
        source.control('hello', pub=local_pub, **source._bootstrap_hello())
        target.control('hello', pub=remote_pub, **target._bootstrap_hello())
        for _ in range(300):
            if target.bootstrap_downloaded is not None or target.last_error:break
            await asyncio.sleep(.025)
        assert source.bootstrap_only and target.bootstrap_only
        assert source.verified_at>0 and target.verified_at>0
        assert target.bootstrap_downloaded and target.bootstrap_downloaded.is_file(),(str(target.last_error),str(source.last_error))
        assert not source.control('need',events=[[remote,1]])
        assert not target.control('snapshot-request')
        check_received_archive(target.bootstrap_downloaded,target.bootstrap_remote_attestation,
                               manifest=x.manifest,room=x.room,genesis_input=x.right,max_bytes=10**7)
        ca.close();cb.close();sa.close();sb.close()
    asyncio.run(run())


def test_owner_original_genesis_attestation_with_live_epoch_hello(tmp_path):
    """Signed HELLO for a newer epoch must authenticate its ORIGINAL root.

    v150.9 compared the owner-attested original root to the current epoch
    and rejected a real Mac->Colab link before requesting Genesis bytes.
    """
    x=setup(tmp_path)
    epoch='e'*64
    assert epoch not in (x.root_left,x.root_right)
    proof=validate_attestation(
        x.proof,manifest=x.manifest,room=x.room,genesis_input=x.right,
        max_bytes=10**7,announced_genesis=epoch,
        announced_generation_root=x.root_left,announced_generation_v1=True)
    assert proof['genesis']==x.root_left

    # The same signed owner payload may NOT authorize an arbitrary advertised
    # epoch without a signed generation-v1 claim pinned to the original root.
    with pytest.raises(PatchError,match='HELLO genesis/generation_root'):
        validate_attestation(x.proof,manifest=x.manifest,room=x.room,
            genesis_input=x.right,max_bytes=10**7,announced_genesis=epoch)
    with pytest.raises(PatchError,match='HELLO genesis/generation_root'):
        validate_attestation(x.proof,manifest=x.manifest,room=x.room,
            genesis_input=x.right,max_bytes=10**7,announced_genesis=epoch,
            announced_generation_v1=True,announced_generation_root='b'*64)
    with pytest.raises(PatchError,match='HELLO genesis/generation_root'):
        validate_attestation(x.proof,manifest=x.manifest,room=x.room,
            genesis_input=x.right,max_bytes=10**7,announced_genesis=epoch,
            announced_generation_v1=False,announced_generation_root=x.root_left)
    with pytest.raises(PatchError,match='invalid signed peer HELLO genesis'):
        validate_attestation(x.proof,manifest=x.manifest,room=x.room,
            genesis_input=x.right,max_bytes=10**7,announced_genesis='not-a-digest',
            announced_generation_v1=True,announced_generation_root=x.root_left)

    # A forged proof cannot be used even if both signed HELLO roots appear
    # plausible: its Ed25519 owner signature remains mandatory.
    bad=copy.deepcopy(x.proof)
    bad['signature']=base64.b64encode(b'X'*64).decode('ascii')
    with pytest.raises(PatchError,match='not signed'):
        validate_attestation(bad,manifest=x.manifest,room=x.room,
            genesis_input=x.right,max_bytes=10**7,announced_genesis=epoch,
            announced_generation_v1=True,announced_generation_root=x.root_left)


def test_live_epoch_bootstrap_then_generation_bridge_without_reimport(tmp_path):
    """Exercise actual signed HELLO callbacks on both sides, not only validators."""
    x=setup(tmp_path)
    epoch='e'*64

    async def run():
        owner_id,owner_sign,owner_pub,_=auto_identity(tmp_path/'owner.pem')
        joiner_id,joiner_sign,joiner_pub,_=auto_identity(tmp_path/'joiner.pem')
        from patchlib.room_manifest import manifest_digest
        shared=dict(room=x.room,manifest_sha=manifest_digest(x.manifest),
            manifest_data=x.manifest,max_bytes=10**7)

        def owner_node():
            return ElasticNode('ws://localhost/ws','x'*32,origin=owner_id,remote=joiner_id,
                genesis=epoch,public_key=owner_pub,signer=owner_sign,
                enable_generation=True,generation_root=x.root_left,
                genesis_bootstrap={**shared,'genesis_input':x.left,
                                   'attestation':x.proof,'source_file':x.source})

        def joiner_node(root,*,download_dir):
            return ElasticNode('ws://localhost/ws','x'*32,origin=joiner_id,remote=owner_id,
                genesis=root,public_key=joiner_pub,signer=joiner_sign,
                enable_generation=True,generation_root=root,
                genesis_bootstrap={**shared,'genesis_input':x.right,
                                   'destination':download_dir})

        def hello(a,b):
            a.control('hello',pub=owner_pub,generation_v1=True,
                generation_root=x.root_left,**a._bootstrap_hello())
            b.control('hello',pub=joiner_pub,generation_v1=True,
                generation_root=b.generation_root,**b._bootstrap_hello())

        # Phase 1: Colab has independently generated bytes. Its local root
        # differs from both the owner's original root and its live epoch.
        source,target=owner_node(),joiner_node(x.root_right,download_dir=tmp_path/'incoming')
        ca,cb=pair();sa,sb=pair()
        source._attach_channel(ca);target._attach_channel(cb)
        source._attach_genesis_channel(sa);target._attach_genesis_channel(sb)
        hello(source,target)
        # Regression: a trainer may try publishing control data immediately
        # after sending its OWN HELLO but before receiving the remote HELLO.
        # In v150.10 this sent a generation/snapshot frame into an otherwise
        # valid bootstrap session, causing `cross-genesis training control
        # forbidden during bootstrap` and terminating the Mac-Colab link.
        assert not source.hello_received and not target.hello_received
        assert not source.control('generation-head',head={})
        assert not target.control('generation-head',head={})
        assert not source.control('inventory',ids=[])
        assert not target.control('snapshot-request',request_id='a'*16)
        for _ in range(300):
            if target.bootstrap_downloaded is not None or target.last_error or source.last_error:
                break
            await asyncio.sleep(.025)
        assert target.bootstrap_only and source.bootstrap_only
        assert target.bootstrap_remote_attestation is not None
        assert target.bootstrap_downloaded is not None, (str(target.last_error),str(source.last_error))
        check_received_archive(target.bootstrap_downloaded,target.bootstrap_remote_attestation,
            manifest=x.manifest,room=x.room,genesis_input=x.right,max_bytes=10**7)
        assert not source.control('need',events=[[joiner_id,1]])
        assert not target.control('snapshot-request')
        ca.close();cb.close();sa.close();sb.close()

        # Phase 2: After the owner-attested source is pinned, original roots
        # match. A live owner epoch is now a certified-generation bridge, NOT
        # another automatic Genesis download/restart. The normal generation
        # protocol must prove a certified successor before any training data.
        source2=owner_node()
        target2=joiner_node(x.root_left,download_dir=tmp_path/'should-not-download')
        ca,cb=pair();source2._attach_channel(ca);target2._attach_channel(cb)
        hello(source2,target2)
        for _ in range(100):
            if source2.verified_at and target2.verified_at:
                break
            await asyncio.sleep(.015)
        assert source2.bridge_only and target2.bridge_only, (
            str(source2.last_error),str(target2.last_error))
        assert not source2.bootstrap_only and not target2.bootstrap_only
        assert target2.bootstrap_remote_attestation is None
        assert target2.bootstrap_downloaded is None
        assert not source2.control('need',events=[[joiner_id,1]])
        assert not target2.control('snapshot-request')
        ca.close();cb.close()

    asyncio.run(run())
