"""Lossless, certificate-bound delta checkpoints (offline, fail closed)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from patchlib.core import PatchError
from patchlib.epoch_certificate_v46 import CompactEpochLedger, PROTOCOL, proposal_v2
from patchlib.epoch_delta_archive_v15045 import (
    pack_certified_delta, verify_certified_delta,
)
from patchlib.frontier_commitment_v44 import build_frontier_pages
from patchlib.identity import generate_keypair, signer_from_pem, verifier_from_pem
from patchlib.online_generation import _digest, _sign
from patchlib.shards import export_state_sharded, semantic_shard_sha256, verify_shards, read_manifest


def build_pair(tmp_path):
    private, public=tmp_path/'secret.pem',tmp_path/'public.pem'
    generate_keypair(private,public)
    sign=signer_from_pem(private)
    ledger=CompactEpochLedger(tmp_path/'certs.sqlite3',room='delta-room',peer='alice',
            committee=['alice'],signer=sign,trusted={'alice':verifier_from_pem(public)},genesis='a'*64)
    frontier,_=build_frontier_pages({})
    model=torch.nn.Sequential(torch.nn.Linear(256,256,bias=False),torch.nn.Linear(256,256,bias=False))
    with torch.no_grad():
        model[0].weight.zero_()
        model[1].weight.fill_(0.5)
    def add_epoch(n, parent):
        store=tmp_path/f'objects-{n}'
        manifest=tmp_path/f'epoch-{n}.fmanifest'
        meta=export_state_sharded(model,store,manifest,model_id='tiny',revision='rev1',
               peer_id='alice',seq=n,shard_bytes=65536,max_state_bytes=10*1024*1024)
        p=proposal_v2(room='delta-room',epoch=n,parent=parent,
               manifest=hashlib.sha256(manifest.read_bytes()).hexdigest(),
               semantic=semantic_shard_sha256(meta),inventory='b'*64,
               frontier_header=frontier,replicas=['alice'])
        signed=_sign({'protocol':PROTOCOL,'kind':'vote','room':'delta-room',
                       'epoch':n,'proposal':_digest(p)},'alice',sign)
        ledger.accept(ledger.certificate(p,[signed]))
        return store,manifest,p
    store0,path0,p0=add_epoch(1,'a'*64)
    with torch.no_grad():model[0].weight[5:9,20:25]=0.0001
    store1,path1,p1=add_epoch(2,_digest(p0))
    return ledger,store0,path0,store1,path1


def test_roundtrip_lossless_rehydrate_all_hashes(tmp_path):
    ledger,store0,path0,store1,path1=build_pair(tmp_path)
    try:
        archive=tmp_path/'archive'
        stats=pack_certified_delta(ledger=ledger,epoch=2,
             parent_manifest=path0,parent_store=store0,
             target_manifest=path1,target_store=store1,archive=archive)
        assert stats['archive_bytes'] > 0
        assert stats['archive_bytes'] < stats['full_shard_bytes']
        report=verify_certified_delta(ledger=ledger,epoch=2,parent_manifest=path0,
             parent_store=store0,archive=archive,hydrate_store=tmp_path/'hydrated')
        assert report['manifest_sha256']==hashlib.sha256(path1.read_bytes()).hexdigest()
        verify_shards(read_manifest(path1),tmp_path/'hydrated')
        assert (archive/'target.fmanifest').read_bytes() == path1.read_bytes()
    finally: ledger.close()


def test_corrupt_payload_rejected_without_mutating_target(tmp_path):
    ledger,store0,path0,store1,path1=build_pair(tmp_path)
    try:
        archive=tmp_path/'archive'
        pack_certified_delta(ledger=ledger,epoch=2,
            parent_manifest=path0,parent_store=store0,
            target_manifest=path1,target_store=store1,archive=archive)
        file=next((archive/'objects').glob('*.delta'))
        file.write_bytes(file.read_bytes()[:-1]+b'X')
        with pytest.raises(PatchError):
            verify_certified_delta(ledger=ledger,epoch=2,parent_manifest=path0,
                parent_store=store0,archive=archive)
    finally: ledger.close()


def test_missing_parent_rejected(tmp_path):
    ledger,store0,path0,store1,path1=build_pair(tmp_path)
    try:
        archive=tmp_path/'archive'
        pack_certified_delta(ledger=ledger,epoch=2,
            parent_manifest=path0,parent_store=store0,
            target_manifest=path1,target_store=store1,archive=archive)
        with pytest.raises(PatchError):
            verify_certified_delta(ledger=ledger,epoch=2,parent_manifest=path0,
                parent_store=tmp_path/'missing',archive=archive)
    finally: ledger.close()


def test_existing_archive_never_overwritten(tmp_path):
    ledger,store0,path0,store1,path1=build_pair(tmp_path)
    try:
        archive=tmp_path/'archive';archive.mkdir()
        marker=archive/'important.txt';marker.write_text('keep')
        with pytest.raises(PatchError):
            pack_certified_delta(ledger=ledger,epoch=2,
                parent_manifest=path0,parent_store=store0,
                target_manifest=path1,target_store=store1,archive=archive)
        assert marker.read_text()=='keep'
    finally: ledger.close()


def test_offline_pinned_reader_and_hydration_publication(tmp_path):
    import json
    from patchlib.epoch_delta_archive_v15045 import (
        open_offline_verified_ledger, verified_certificate_chain,
        hydrate_certified_delta,
    )
    from patchlib.epoch_delta_cli_v15045 import main
    ledger,store0,path0,store1,path1=build_pair(tmp_path)
    ledger.close()
    # The test harness owns the keypair; production requires explicitly pinned
    # public keys and never reads trust from an unverified journal claim.
    trust={'room':'delta-room','genesis':'a'*64,
           'public_keys':{'alice':str(tmp_path/'public.pem')}}
    config=tmp_path/'trust.json';config.write_text(json.dumps(trust))
    cert=tmp_path/'certs.sqlite3'
    reader=open_offline_verified_ledger(cert,room='delta-room',genesis='a'*64,
              trusted={'alice':verifier_from_pem(tmp_path/'public.pem')})
    try:
        assert verified_certificate_chain(reader,2) is True
    finally:reader.close()
    archive=tmp_path/'archive'
    opts=['--ledger',str(cert),'--trust',str(config),'--epoch','2',
        '--parent-manifest',str(path0),'--parent-store',str(store0),
        '--archive',str(archive)]
    assert main('epoch-delta-pack',opts+['--target-manifest',str(path1),
                     '--target-store',str(store1)])==0
    assert main('epoch-delta-verify',opts)==0
    hydrated=tmp_path/'output_objects'
    manifest=tmp_path/'output.fmanifest'
    assert main('epoch-delta-hydrate',opts+['--output-store',str(hydrated),
                     '--output-manifest',str(manifest)])==0
    assert manifest.read_bytes()==path1.read_bytes()
    verify_shards(read_manifest(manifest),hydrated)
    # Existing certified full checkpoint never deleted by delta archive commands.
    verify_shards(read_manifest(path1),store1)


def test_offline_wrong_trust_does_not_open(tmp_path):
    from patchlib.epoch_delta_archive_v15045 import open_offline_verified_ledger
    ledger,store0,path0,store1,path1=build_pair(tmp_path)
    ledger.close()
    with pytest.raises(PatchError):
        open_offline_verified_ledger(tmp_path/'certs.sqlite3',
                room='delta-room',genesis='c'*64,
                trusted={'alice':verifier_from_pem(tmp_path/'public.pem')})


def test_delta_output_manifest_is_fail_closed(tmp_path):
    from patchlib.epoch_delta_archive_v15045 import hydrate_certified_delta
    ledger,store0,path0,store1,path1=build_pair(tmp_path)
    try:
        archive=tmp_path/'archive'
        pack_certified_delta(ledger=ledger,epoch=2,parent_manifest=path0,
                parent_store=store0,target_manifest=path1,target_store=store1,archive=archive)
        output=tmp_path/'published.fmanifest';output.write_text('an earlier different checkpoint')
        with pytest.raises(PatchError):
            hydrate_certified_delta(ledger=ledger,epoch=2,parent_manifest=path0,
               parent_store=store0,archive=archive,hydrate_store=tmp_path/'hydrate',
               output_manifest=output)
        assert output.read_text()=='an earlier different checkpoint'
    finally:ledger.close()


def test_parent_manifest_swap_and_archive_symlink_refused(tmp_path):
    ledger,store0,path0,store1,path1=build_pair(tmp_path)
    try:
        archive=tmp_path/'archive'
        pack_certified_delta(ledger=ledger,epoch=2,parent_manifest=path0,
                parent_store=store0,target_manifest=path1,target_store=store1,archive=archive)
        with pytest.raises(PatchError):
            verify_certified_delta(ledger=ledger,epoch=2,
                        parent_manifest=path1,parent_store=store0,archive=archive)
        (archive/'objects').rename(archive/'actual-objects')
        (archive/'objects').symlink_to(archive/'actual-objects',target_is_directory=True)
        with pytest.raises(PatchError):
            verify_certified_delta(ledger=ledger,epoch=2,parent_manifest=path0,
                    parent_store=store0,archive=archive)
    finally:ledger.close()
