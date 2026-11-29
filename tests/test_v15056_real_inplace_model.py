"""Real PyTorch factor checkpoint replacement; no second model in production path."""
import asyncio
import hashlib
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from patchlib.core import UniversalAdapter,PatchError
from patchlib.continual import ContinualElasticEngine
from patchlib.elastic import EventJournal
from patchlib.identity import generate_keypair,signer_from_pem,verifier_from_pem
from patchlib.epoch_hot_swap_v45 import TrainerGeneration
from patchlib.epoch_carry_v46 import CrossEpochCarryArchive
from patchlib.epoch_deferred_carry_v15056 import DeferredCertifiedCarry
from patchlib.epoch_inplace_model_v15056 import (
    replace_certified_model_in_place,replay_certified_carry_on_model_worker)
from patchlib.shards import export_state_sharded,read_manifest,semantic_shard_sha256,apply_sharded_effective_state


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer=torch.nn.Linear(4,4,bias=False)
    def forward(self):return self.layer(torch.ones(4)).square().sum()


def make_source(tmp_path):
    torch.manual_seed(41)
    mdl=Tiny()
    adapter=UniversalAdapter(mdl,'tiny','r1',kind='loha',rank=2)
    src=EventJournal(tmp_path/'old.db','a'*64,min_free_mib=0)
    prv=tmp_path/'alice.key';pub=tmp_path/'alice.pub'
    generate_keypair(prv,pub)
    trust={'alice':verifier_from_pem(pub)}
    engine=ContinualElasticEngine(adapter,'alice','a'*64,src,
        signer=signer_from_pem(prv),trusted=trust,unsafe=False)
    opt=torch.optim.AdamW(list(adapter.trainable_parameters()),lr=.005)
    mdl().backward();opt.step();opt.zero_grad(set_to_none=True)
    wire=engine.seal_local(1)
    assert len(wire)>0 and src.count()==1
    return mdl,adapter,src,engine,opt,trust


def make_checkpoint(tmp_path):
    torch.manual_seed(73)
    model=Tiny()
    adapter=UniversalAdapter(model,'tiny','r1',kind='loha',rank=2)
    with torch.no_grad():
        for g in adapter.groups:
            g.overlay.local.parts[0].add_(.0125)
    store=tmp_path/'shards'
    manifest=tmp_path/'target.fmanifest'
    export_state_sharded(model,store,manifest,model_id='tiny',revision='r1',
                         adapter=adapter,peer_id='alice',seq=0,shard_bytes=65536)
    return SimpleNamespace(manifest=manifest,store=store),model,adapter


def setup(tmp_path):
    model,adapter,source,old_engine,old_opt,trusted=make_source(tmp_path)
    candidate,_,_=make_checkpoint(tmp_path)
    manifest_hash=hashlib.sha256(candidate.manifest.read_bytes()).hexdigest()
    archive=CrossEpochCarryArchive(tmp_path/'carried.db',source_genesis='a'*64,
        target_genesis='b'*64,certified_manifest=manifest_hash,epoch=1,cutoffs={})
    old=TrainerGeneration(0,'a'*64,'0'*64,model,adapter,old_opt,source)
    new_journal=EventJournal(tmp_path/'new.db','b'*64,min_free_mib=0)
    new_optimizer=torch.optim.AdamW(list(adapter.trainable_parameters()),lr=.005)
    new=TrainerGeneration(1,'b'*64,manifest_hash,model,adapter,new_optimizer,new_journal)
    p={'epoch':1,'manifest':manifest_hash,'cut':hashlib.sha256(b'').hexdigest(),
       'cutoffs':{}}
    return old,new,candidate,archive,old_engine,trusted,p


@pytest.mark.asyncio
async def test_real_single_resident_import_and_authenticated_carry(tmp_path):
    old,new,stage,archive,source_engine,trusted,p=setup(tmp_path)
    try:
        signed=DeferredCertifiedCarry(old.journal,archive,source_engine,p)
        signed.validate_cut()
        receipt=await signed.finish_under_ingress_barrier()
        assert receipt['total_archived']==1
        # The 'next generation' shares EXACTLY the same nn.Module and
        # UniversalAdapter. Staging never builds a second model object.
        assert old.model is new.model and old.adapter is new.adapter
        # Build a separate baseline in the TEST only, against which the
        # single-resident implementation's result will be compared.
        reference=Tiny()
        reference_adapter=UniversalAdapter(reference,'tiny','r1',kind='loha',rank=2)
        apply_sharded_effective_state(reference,reference_adapter,
            stage.manifest,stage.store,model_id='tiny',revision='r1')
        reference_journal=EventJournal(tmp_path/'reference.db','b'*64,min_free_mib=0)
        reference_engine=ContinualElasticEngine(reference_adapter,'alice','b'*64,
            reference_journal,trusted=trusted,unsafe=False)
        other_archive=CrossEpochCarryArchive(tmp_path/'referencecarry.db',
            source_genesis='a'*64,target_genesis='b'*64,
            certified_manifest=p['manifest'],epoch=1,cutoffs={})
        for wire in old.journal.events():
            other_archive.journal.append('alice',1,wire)
        assert other_archive.replay(reference_engine)==1

        assert replace_certified_model_in_place(old,new,stage,archive,
            max_state_bytes=1024**2) is True
        next_engine=ContinualElasticEngine(new.adapter,'alice','b'*64,new.journal,
            trusted=trusted,unsafe=False,anchors_preinstalled=True)
        from patchlib.mps_runtime_v91 import model_task
        async def gpu_apply(info,prepared):
            return await model_task(next_engine._apply_checked,info,prepared,
                                    device='cpu',model=old.model)
        count=await replay_certified_carry_on_model_worker(
            archive,next_engine,apply_async=gpu_apply)
        assert count==1 and next_engine.adapter is old.adapter
        assert archive.journal.count()==1 and old.journal.count()==1
        # Certified shards encode EFFECTIVE dense weights, not the peer's
        # private random LoHA factors. Those factors may differ across peers
        # while their frozen anchors cancel identically in the effective model.
        assert torch.allclose(old.model.layer.weight,reference.layer.weight,atol=1e-5)
        assert torch.allclose(old.model(),reference(),atol=1e-5)
        assert old.optimizer.state=={}  # previous AdamW moments cannot leak
        assert not new.optimizer.state  # fresh optimizer starts from step zero
        for g in old.adapter.groups:
            assert hasattr(g.overlay,'anchor')
        with pytest.raises(PatchError,match='twice'):
            replace_certified_model_in_place(old,new,stage,archive,
                max_state_bytes=1024**2)
        other_archive.close();reference_journal.close()
    finally:
        archive.close();new.journal.close();old.journal.close()


def test_real_inplace_failure_is_not_silently_rolled_back(tmp_path,monkeypatch):
    old,new,stage,archive,source_engine,trusted,p=setup(tmp_path)
    try:
        baseline=old.model.layer.parametrizations.weight.original.detach().clone()
        import patchlib.epoch_inplace_model_v15056 as importer
        def fail_mid_import(*unused,**kwargs):
            with torch.no_grad():
                old.model.layer.parametrizations.weight.original.add_(1.)
            raise RuntimeError('injected after base overwritten')
        monkeypatch.setattr(importer,'apply_sharded_effective_state',fail_mid_import)
        with pytest.raises(RuntimeError,match='injected'):
            replace_certified_model_in_place(old,new,stage,archive,
                max_state_bytes=1024**2)
        assert old.journal.count()==1  # durable source remains intact
        assert not torch.equal(old.model.layer.parametrizations.weight.original,baseline)
        assert archive.journal.count()==0
        # The router, not this low-level helper, enforces fail-closed reboot.
    finally:
        archive.close();new.journal.close();old.journal.close()


def test_in_place_rejects_existing_optimizer_or_unexpected_certificate(tmp_path):
    old,new,stage,archive,source_engine,trusted,p=setup(tmp_path)
    try:
        wrong=TrainerGeneration(1,'b'*64,'f'*64,old.model,old.adapter,
                                new.optimizer,new.journal)
        with pytest.raises(PatchError,match='mismatch'):
            replace_certified_model_in_place(old,wrong,stage,archive,
                max_state_bytes=1024**2)
        assert old.journal.count()==1 and archive.journal.count()==0
        assert old.model.layer.parametrizations.weight.original.device.type=='cpu'
    finally:
        archive.close();new.journal.close();old.journal.close()

@pytest.mark.asyncio
async def test_signed_carry_failure_poison_prevents_accidental_second_application(tmp_path):
    old,new,stage,archive,source_engine,trusted,p=setup(tmp_path)
    try:
        deferred=DeferredCertifiedCarry(old.journal,archive,source_engine,p)
        deferred.validate_cut()
        await deferred.finish_under_ingress_barrier()
        replace_certified_model_in_place(old,new,stage,archive,max_state_bytes=1024**2)
        next_engine=ContinualElasticEngine(new.adapter,'alice','b'*64,new.journal,
            trusted=trusted,unsafe=False,anchors_preinstalled=True)
        attempts=[]
        async def fail_apply(info,parts):
            attempts.append(info.seq)
            raise RuntimeError('injected halfway through signed carry apply')
        with pytest.raises(RuntimeError,match='injected halfway'):
            await replay_certified_carry_on_model_worker(
                archive,next_engine,apply_async=fail_apply)
        assert attempts==[1]
        assert archive._poisoned and not archive._replayed
        assert old.journal.count()==1 and archive.journal.count()==1
        with pytest.raises(PatchError,match='poisoned'):
            await replay_certified_carry_on_model_worker(
                archive,next_engine,apply_async=fail_apply)
    finally:
        archive.close();new.journal.close();old.journal.close()
