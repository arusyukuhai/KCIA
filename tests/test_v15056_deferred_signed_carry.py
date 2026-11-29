"""Signed suffix can be staged/replayed with exactly one model resident."""
import asyncio
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from patchlib.core import PatchError,_canonical_json
from patchlib.elastic import EventJournal,EventInfo
from patchlib.epoch_carry_v46 import CrossEpochCarryArchive
from patchlib.epoch_deferred_carry_v15056 import DeferredCertifiedCarry


class OldEngine:
    genesis='a'*64
    def __init__(self,files):self.files=files;self.checks=0
    def _check(self,wire):
        self.checks+=1
        for (peer,seq),record in self.files.items():
            if record==wire:
                return EventInfo(peer,seq,hashlib.sha256(wire).hexdigest(),1,self.genesis),None
        raise PatchError('invalid signed event / untrusted signature')


class NewEngine:
    genesis='b'*64
    unsafe=False
    trusted={'peer':object()}
    def __init__(self,old):self.old=old;self.applied=[]
    def _check(self,wire,*,authenticated_source_genesis):
        assert authenticated_source_genesis=='a'*64
        return self.old._check(wire)
    def _apply_checked(self,info,prepared):
        assert info.genesis=='a'*64
        self.applied.append((info.origin,info.seq))


def setup(tmp_path,*,first_size=15,second_size=30,third_size=32):
    source=EventJournal(tmp_path/'source.sqlite3','a'*64,min_free_mib=0)
    origin='peer'
    files={(origin,1):b'1'*first_size,(origin,2):b'2'*second_size,
           (origin,3):b'3'*third_size}
    for (o,s),raw in files.items():source.append(o,s,raw)
    digest=hashlib.sha256(_canonical_json([origin,1,
        hashlib.sha256(files[(origin,1)]).hexdigest()])+b'\n').hexdigest()
    proposal={'epoch':1,'manifest':'c'*64,'cut':digest,'cutoffs':{origin:1}}
    archive=CrossEpochCarryArchive(tmp_path/'carry.sqlite3',source_genesis=source.genesis,
        target_genesis='b'*64,certified_manifest='c'*64,epoch=1,cutoffs=proposal['cutoffs'])
    old=OldEngine(files)
    return source,archive,old,proposal


@pytest.mark.asyncio
async def test_archive_original_suffix_without_touching_model(tmp_path):
    source,archive,old,proposal=setup(tmp_path)
    try:
        runner=DeferredCertifiedCarry(source,archive,old,proposal,
            batch_limit=2,max_batch_bytes=65536)
        assert not archive._replayed
        assert runner.validate_cut()[0]==1
        await runner.tick();await runner.tick()
        receipt=await runner.finish_under_ingress_barrier()
        assert archive.journal.count()==2
        assert receipt['source_rowid']==3 and receipt['total_archived']==2
        assert not archive._replayed
        assert old.checks==2
        new=NewEngine(old)
        assert archive.replay(new)==2
        assert new.applied==[('peer',2),('peer',3)]
        assert runner.verify_handoff_receipt()==receipt
    finally:archive.close();source.close()


@pytest.mark.asyncio
async def test_prefix_above_transfer_budget_is_never_retransmitted(tmp_path):
    source,archive,old,proposal=setup(tmp_path,first_size=200_000)
    try:
        stage=DeferredCertifiedCarry(source,archive,old,proposal,max_batch_bytes=65536)
        stage.validate_cut()
        receipt=await stage.finish_under_ingress_barrier()
        assert receipt['total_archived']==2 and stage.bytes_carried==62
        assert old.checks==2
    finally:archive.close();source.close()


@pytest.mark.asyncio
async def test_large_uncovered_event_rejected_without_corrupting_source(tmp_path):
    source,archive,old,proposal=setup(tmp_path,second_size=130_000)
    try:
        stage=DeferredCertifiedCarry(source,archive,old,proposal,max_batch_bytes=65536)
        stage.validate_cut()
        with pytest.raises(PatchError,match='uncovered carry event exceeds'):
            await stage.tick()
        assert archive.journal.count()==0
        assert source.count()==3
    finally:archive.close();source.close()


@pytest.mark.asyncio
async def test_restarting_stage_does_not_duplicate_durable_archives(tmp_path):
    source,archive,old,proposal=setup(tmp_path)
    try:
        first=DeferredCertifiedCarry(source,archive,old,proposal,batch_limit=2,max_batch_bytes=65536)
        first.validate_cut()
        await first.tick()
        before=archive.journal.count()
        assert before==1
        restarted=DeferredCertifiedCarry(source,archive,old,proposal,max_batch_bytes=65536)
        restarted.validate_cut()
        await restarted.finish_under_ingress_barrier()
        assert archive.journal.count()==2
        await restarted.finish_under_ingress_barrier()
        assert archive.journal.count()==2
    finally:archive.close();source.close()


@pytest.mark.asyncio
async def test_signature_mismatch_fails_without_appending_signed_bytes(tmp_path):
    source,archive,old,proposal=setup(tmp_path)
    try:
        old.files={} # fake bad signer / mismatched identity
        stage=DeferredCertifiedCarry(source,archive,old,proposal,max_batch_bytes=65536)
        stage.validate_cut()
        with pytest.raises(PatchError,match='invalid signed'):
            await stage.tick()
        assert archive.journal.count()==0
    finally:archive.close();source.close()


@pytest.mark.asyncio
async def test_source_growing_after_writer_fence_never_gets_an_old_receipt(tmp_path):
    source,archive,old,proposal=setup(tmp_path)
    try:
        stage=DeferredCertifiedCarry(source,archive,old,proposal,max_batch_bytes=65536)
        stage.validate_cut()
        await stage.finish_under_ingress_barrier()
        # External ingress during/after the barrier invalidates any source tip.
        source.append('peer',4,b'4'*10)
        assert stage.verify_handoff_receipt()['source_rowid']!=source.db.execute(
            'SELECT MAX(rowid) FROM events').fetchone()[0]
    finally:archive.close();source.close()
