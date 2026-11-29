"""Two independent pinned quorum voters validate a streamed delta candidate."""
from __future__ import annotations
import hashlib
import os
from pathlib import Path
import shutil
import sqlite3
import threading
from types import SimpleNamespace

import pytest
import torch

from patchlib.core import PatchError
from patchlib.epoch_delta_candidate_v15047 import (
    export_delta_candidate, verify_delta_candidate,
)
from patchlib.epoch_certificate_v46 import CompactEpochLedger
from patchlib.epoch_export_v57 import export_at_step_boundary,verify_receipt
from patchlib.identity import generate_keypair, signer_from_pem, verifier_from_pem
from patchlib.online_generation import _digest
from patchlib.shards import export_state_sharded,verify_shards,read_manifest


class DummyJournal:
    def __init__(self):
        self.db=sqlite3.connect(':memory:')
        self.db.execute('CREATE TABLE events(origin TEXT,seq INT,digest TEXT,PRIMARY KEY(origin,seq))')
    def count(self):
        return self.db.execute('SELECT COUNT(*) FROM events').fetchone()[0]


@pytest.fixture
def setting(tmp_path):
    torch.manual_seed(23)
    keys={};signers={};trusted={}
    for peer in ('alice','bob'):
        private=tmp_path/f'{peer}.key';pub=tmp_path/f'{peer}.pub'
        generate_keypair(private,pub)
        keys[peer]=private
        signers[peer]=signer_from_pem(private)
        trusted[peer]=verifier_from_pem(pub)
    ledgers={peer:CompactEpochLedger(tmp_path/f'{peer}.sqlite3',room='room',peer=peer,
                     committee=['alice','bob'],signer=signers[peer],trusted=trusted,genesis='a'*64)
             for peer in ('alice','bob')}
    journal=DummyJournal()
    model=torch.nn.Sequential(torch.nn.Linear(64,64,bias=False),torch.nn.Linear(64,64,bias=False))
    with torch.no_grad():
        model[0].weight.fill_(0.7);model[1].weight.fill_(-0.2)
    adapter=SimpleNamespace(model_id='tiny',revision='r',groups=[],lock=threading.RLock())
    parent_store=tmp_path/'parent-objects';incoming=tmp_path/'parent-incoming'
    p0,pages0,receipt0=export_at_step_boundary(journal=journal,model=model,adapter=adapter,
        store=parent_store,incoming=incoming,room='room',epoch=1,parent='a'*64,
        replicas=['alice','bob'],signer=signers['alice'],peer='alice',
        max_state_bytes=1024*1024,shard_bytes=65536)
    assert verify_receipt(receipt0,p0,trusted=trusted,committee=['alice','bob'])
    votes=[ledgers[peer].vote(p0,pages=pages0,journal_db=journal.db,
           manifest_path=incoming/(p0['manifest']+'.fmanifest'),shard_store=parent_store)
           for peer in ('alice','bob')]
    certificate=ledgers['alice'].certificate(p0,votes)
    assert all(ledger.accept(certificate) for ledger in ledgers.values())
    parent_manifest=incoming/(p0['manifest']+'.fmanifest')
    with torch.no_grad():model[0].weight[:2,:2].add_(0.003)
    result=dict(tmp_path=tmp_path,keys=keys,signers=signers,trusted=trusted,
                ledgers=ledgers,journal=journal,model=model,adapter=adapter,
                parent_manifest=parent_manifest,parent_store=parent_store)
    try:yield result
    finally:
        for ledger in ledgers.values():ledger.close()
        journal.db.close()


def export(setting):
    s=setting
    candidate=s['tmp_path']/'delta-candidate'
    p,pages,receipt=export_delta_candidate(ledger=s['ledgers']['alice'],
        journal=s['journal'],model=s['model'],adapter=s['adapter'],
        parent_manifest=s['parent_manifest'],parent_store=s['parent_store'],
        archive=candidate,room='room',epoch=2,replicas=['alice','bob'],
        signer=s['signers']['alice'],peer='alice',max_state_bytes=1024*1024,
        shard_bytes=65536)
    assert verify_receipt(receipt,p,trusted=s['trusted'],committee=['alice','bob'])
    return candidate,p,pages


def test_two_quorum_peers_vote_without_full_child_shards(setting):
    s=setting;candidate,p,pages=export(s)
    remote=s['tmp_path']/'bob-received'
    shutil.copytree(candidate,remote)  # simulate transfer, NOT live P2P
    assert not list(s['tmp_path'].glob('**/unused-full-store/objects/*/*.shard'))
    a=verify_delta_candidate(ledger=s['ledgers']['alice'],proposal=p,
              parent_manifest=s['parent_manifest'],parent_store=s['parent_store'],archive=candidate)
    b=verify_delta_candidate(ledger=s['ledgers']['bob'],proposal=p,
              parent_manifest=s['parent_manifest'],parent_store=s['parent_store'],archive=remote)
    assert a==b
    votes=[]
    for peer,arc in [('alice',candidate),('bob',remote)]:
        votes.append(s['ledgers'][peer].vote(p,pages=pages,journal_db=s['journal'].db,
            delta_candidate=arc,parent_manifest=s['parent_manifest'],
            parent_store=s['parent_store']))
    certificate=s['ledgers']['alice'].certificate(p,votes)
    assert all(ledger.accept(certificate) for ledger in s['ledgers'].values())
    # Full manifest is IDENTICAL to legacy canonical full export.
    full=s['tmp_path']/'compare-full.fmanifest'
    store=s['tmp_path']/'compare-objects'
    export_state_sharded(s['model'],store,full,model_id='tiny',revision='r',
                         peer_id='alice',seq=0,adapter=s['adapter'],shard_bytes=65536,
                         max_state_bytes=1024*1024)
    assert full.read_bytes()==(candidate/'target.fmanifest').read_bytes()
    restored=s['tmp_path']/'hydrate'
    # Hydration itself is not a reason to advance/journal-GC.
    info=verify_delta_candidate(ledger=s['ledgers']['alice'],proposal=p,
        parent_manifest=s['parent_manifest'],parent_store=s['parent_store'],
        archive=candidate,hydrate_store=restored)
    verify_shards(read_manifest(full),restored)
    assert info['manifest_sha256']==p['manifest']


def test_corrupt_candidate_rejected_before_any_vote(setting):
    s=setting;candidate,p,pages=export(s)
    payload=next((candidate/'objects').glob('*.delta'))
    data=payload.read_bytes();payload.write_bytes(data[:-1]+bytes([data[-1]^1]))
    with pytest.raises(PatchError):
        s['ledgers']['bob'].vote(p,pages=pages,journal_db=s['journal'].db,
            delta_candidate=candidate,parent_manifest=s['parent_manifest'],
            parent_store=s['parent_store'])
    assert s['ledgers']['bob'].db.execute('SELECT COUNT(*) FROM votes WHERE epoch=2').fetchone()[0]==0


def test_missing_parent_and_fake_parent_rejected(setting):
    s=setting;candidate,p,pages=export(s)
    with pytest.raises(PatchError):
        verify_delta_candidate(ledger=s['ledgers']['bob'],proposal=p,
          parent_manifest=s['parent_manifest'],parent_store=s['tmp_path']/'missing',archive=candidate)
    with pytest.raises(PatchError):
        verify_delta_candidate(ledger=s['ledgers']['bob'],proposal={**p,'parent':'f'*64},
          parent_manifest=s['parent_manifest'],parent_store=s['parent_store'],archive=candidate)


def test_tampered_frontier_not_signed(setting):
    s=setting;candidate,p,pages=export(s)
    with pytest.raises(PatchError):
        s['ledgers']['bob'].vote({**p,'inventory':'0'*64},pages=pages,
            journal_db=s['journal'].db,delta_candidate=candidate,
            parent_manifest=s['parent_manifest'],parent_store=s['parent_store'])


def test_failed_export_does_not_publish_candidate(setting,monkeypatch):
    s=setting
    import patchlib.epoch_delta_candidate_v15047 as unit
    original=unit._encode
    def fail(*args,**kwargs):raise OSError('simulated disk full')
    monkeypatch.setattr(unit,'_encode',fail)
    output=s['tmp_path']/'never-published'
    with pytest.raises(OSError,match='simulated disk full'):
        export_delta_candidate(ledger=s['ledgers']['alice'],journal=s['journal'],
            model=s['model'],adapter=s['adapter'],parent_manifest=s['parent_manifest'],
            parent_store=s['parent_store'],archive=output,room='room',epoch=2,
            replicas=['alice','bob'],signer=s['signers']['alice'],peer='alice',
            max_state_bytes=1024*1024,shard_bytes=65536)
    assert not output.exists()
    assert not list(s['tmp_path'].glob('.delta-first-building-*'))


def test_ambiguous_full_and_delta_vote_rejected(setting):
    s=setting;candidate,p,pages=export(s)
    with pytest.raises(PatchError,match='ambiguous'):
        s['ledgers']['bob'].vote(p,pages=pages,journal_db=s['journal'].db,
            delta_candidate=candidate,parent_manifest=s['parent_manifest'],
            parent_store=s['parent_store'],manifest_path=s['parent_manifest'])


def test_crash_staging_reclaim_releases_only_abandoned_bytes(setting):
    from patchlib.epoch_delta_candidate_v15047 import reclaim_abandoned_delta_candidates
    from patchlib.epoch_delta_archive_v15045 import _lock_stage
    import uuid
    s=setting
    stage=s['tmp_path']/('.delta-first-building-'+uuid.uuid4().hex[:8])
    stage.mkdir()
    lock=stage/'.owner.lock';lock.touch()
    blobdir=stage/'objects';blobdir.mkdir()
    payload=blobdir/(hashlib.sha256(b'x').hexdigest()+'.delta')
    payload.write_bytes(b'x'*5000)
    fd=os.open(lock,os.O_RDWR)
    try:
        _lock_stage(fd)
        assert reclaim_abandoned_delta_candidates(s['tmp_path'])==(0,0)
        assert stage.exists()
    finally:os.close(fd)
    count,bytes_freed=reclaim_abandoned_delta_candidates(s['tmp_path'])
    assert count==1 and bytes_freed>=5000
    assert not stage.exists()
    candidate,p,pages=export(s)
    assert reclaim_abandoned_delta_candidates(s['tmp_path'])==(0,0)
    assert candidate.is_dir()


def test_delta_first_bounded_write_budget(setting):
    s=setting
    with pytest.raises(PatchError,match='capacity'):
        export_delta_candidate(ledger=s['ledgers']['alice'],journal=s['journal'],
            model=s['model'],adapter=s['adapter'],parent_manifest=s['parent_manifest'],
            parent_store=s['parent_store'],archive=s['tmp_path']/'no-output',room='room',
            epoch=2,replicas=['alice','bob'],signer=s['signers']['alice'],peer='alice',
            max_state_bytes=1024*1024,shard_bytes=65536,max_archive_bytes=16)
    assert not (s['tmp_path']/'no-output').exists()


def test_pinned_offline_cli_verify_and_certified_hydrate(setting,tmp_path):
    import json
    from patchlib.epoch_delta_candidate_cli_v15047 import main
    s=setting
    archive,p,pages=export(s)
    trust=tmp_path/'trust.json'
    trust.write_text(json.dumps({'room':'room','genesis':'a'*64,
        'public_keys':{peer:str(tmp_path/f'{peer}.pub') for peer in ('alice','bob')}}))
    common=['--ledger',str(tmp_path/'alice.sqlite3'),'--trust',str(trust),
        '--parent-manifest',str(s['parent_manifest']),
        '--parent-store',str(s['parent_store']),'--candidate',str(archive)]
    assert main('epoch-delta-candidate-verify',common)==0
    destination=tmp_path/'final.fmanifest'
    args=common+['--output-store',str(tmp_path/'hydrated-objects'),
                 '--output-manifest',str(destination)]
    with pytest.raises(PatchError,match='before quorum'):
        main('epoch-delta-candidate-hydrate',args)
    assert not destination.exists()
    votes=[s['ledgers'][peer].vote(p,pages=pages,journal_db=s['journal'].db,
        delta_candidate=archive,parent_manifest=s['parent_manifest'],
        parent_store=s['parent_store']) for peer in ('alice','bob')]
    cert=s['ledgers']['alice'].certificate(p,votes)
    for ledger in s['ledgers'].values():ledger.accept(cert)
    assert main('epoch-delta-candidate-hydrate',args)==0
    assert hashlib.sha256(destination.read_bytes()).hexdigest()==p['manifest']
    verify_shards(read_manifest(destination),tmp_path/'hydrated-objects')
    with pytest.raises(PatchError,match='overwrite'):
        main('epoch-delta-candidate-hydrate',args)


def test_symlink_delta_payload_rejected(setting):
    s=setting;candidate,p,pages=export(s)
    payload=next((candidate/'objects').glob('*.delta'))
    victim=s['tmp_path']/'unrelated';victim.write_bytes(payload.read_bytes())
    payload.unlink()
    payload.symlink_to(victim)
    with pytest.raises(PatchError):
        verify_delta_candidate(ledger=s['ledgers']['bob'],proposal=p,
            parent_manifest=s['parent_manifest'],parent_store=s['parent_store'],
            archive=candidate)


def test_wrong_model_identity_is_rejected_even_with_signed_proposal(setting,monkeypatch):
    s=setting;candidate,p,pages=export(s)
    import json
    from patchlib.core import _canonical_json
    from patchlib.online_generation import _digest
    meta=json.loads((candidate/'target.fmanifest').read_bytes())
    # A signed proposal cannot authorize changing the model id in place.
    meta['model_id']='different-model'
    (candidate/'target.fmanifest').write_bytes(_canonical_json(meta))
    with pytest.raises(PatchError):
        verify_delta_candidate(ledger=s['ledgers']['bob'],proposal=p,
            parent_manifest=s['parent_manifest'],parent_store=s['parent_store'],
            archive=candidate)
