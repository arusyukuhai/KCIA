"""Single-MPS-generation switch: exact fence and publication ordering.

No external GPUs are required to prove rollback and alias properties.
"""
import asyncio
from types import SimpleNamespace

import pytest

from patchlib.core import PatchError
from patchlib.epoch_hot_swap_v45 import TrainerGeneration,TrainerStepRouter


def generations():
    model=object();adapter=object()
    old=TrainerGeneration(0,'a'*64,'c'*64,model,adapter,object(),
                          SimpleNamespace(genesis='a'*64))
    new=TrainerGeneration(1,'b'*64,'c'*64,model,adapter,object(),
                          SimpleNamespace(genesis='b'*64))
    return old,new


@pytest.mark.asyncio
async def test_in_place_phases_are_fenced_carried_before_model_mutation(tmp_path):
    old,new=generations()
    router=TrainerStepRouter(old)
    phase=[];running=asyncio.Event();release=asyncio.Event()
    async def old_step():
        async with router.step() as g:
            assert g is old
            running.set();await release.wait()
    step=asyncio.create_task(old_step())
    await running.wait()
    async def flush(_):phase.append('freeze')
    async def carry(*_):phase.append('signed-carry')
    async def materialize(old,new):
        assert router.fatal
        assert router.current is old
        phase.append('overwrite-ONE-model')
    async def attest(_):phase.append('durable-attest');return True
    async def network(*_):phase.append('network');return True
    switch=asyncio.create_task(router.switch_in_place(new,verified=lambda _:True,
        flush_old=flush,carry_old=carry,materialize=materialize,
        attest_new=attest,pointer=tmp_path/'pointer.json',activate_new=network))
    await asyncio.sleep(.03)
    assert not switch.done() and phase==[]
    release.set();await step
    assert await switch is old
    assert phase==['freeze','signed-carry','overwrite-ONE-model','durable-attest','network']
    assert router.current is new and not router.fatal
    assert new.model is old.model and new.adapter is old.adapter
    assert (tmp_path/'pointer.json').is_file()


@pytest.mark.parametrize('failed_phase',[0,1,2,3])
@pytest.mark.asyncio
async def test_any_failure_after_fence_requires_clean_restart(tmp_path,failed_phase):
    old,new=generations()
    router=TrainerStepRouter(old)
    progress=[]
    def failure(name,index, result=None):
        progress.append(name)
        if failed_phase==index:raise RuntimeError('injected '+name)
        return result
    with pytest.raises(RuntimeError,match='injected'):
        await router.switch_in_place(new,verified=lambda _:True,
            flush_old=lambda _:failure('freeze',0),
            carry_old=lambda *_:failure('carry',1),
            materialize=lambda *_:failure('overwrite',2),
            attest_new=lambda _:failure('attest',3,True),
            pointer=tmp_path/'pointer.json')
    assert router.fatal and router.current is old
    assert not (tmp_path/'pointer.json').exists()
    with pytest.raises(PatchError,match='restart'):
        async with router.step():pass


@pytest.mark.asyncio
async def test_in_place_alias_violation_does_not_fence_old_writer(tmp_path):
    old,new=generations()
    other=TrainerGeneration(1,'b'*64,'c'*64,object(),new.adapter,new.optimizer,new.journal)
    router=TrainerStepRouter(old)
    with pytest.raises(PatchError,match='reuse ONE model'):
        await router.switch_in_place(other,verified=lambda _:True,
            flush_old=lambda _:None,carry_old=lambda *_:None,
            materialize=lambda *_:None,attest_new=lambda _:True,
            pointer=tmp_path/'pointer.json')
    assert not router.fatal
    async with router.step() as active:assert active is old


@pytest.mark.asyncio
async def test_in_place_new_optimizer_isolation_is_mandatory(tmp_path):
    old,new=generations();router=TrainerStepRouter(old)
    same=TrainerGeneration(1,'b'*64,'c'*64,old.model,old.adapter,old.optimizer,new.journal)
    with pytest.raises(PatchError,match='independent optimizer'):
        await router.switch_in_place(same,verified=lambda _:True,
            flush_old=lambda _:None,carry_old=lambda *_:None,
            materialize=lambda *_:None,attest_new=lambda _:True,
            pointer=tmp_path/'pointer.json')
    assert not router.fatal


@pytest.mark.asyncio
async def test_publish_failure_does_not_reapply_signed_carry(tmp_path):
    old,new=generations();router=TrainerStepRouter(old)
    calls={'materialize':0,'publish':0}
    def mutate(*_):calls['materialize']+=1
    def publish(*_):
        calls['publish']+=1
        return calls['publish']>=2
    with pytest.raises(PatchError,match='activation failed'):
        await router.switch_in_place(new,verified=lambda _:True,
            flush_old=lambda _:None,carry_old=lambda *_:None,
            materialize=mutate,attest_new=lambda _:True,
            pointer=tmp_path/'pointer.json',activate_new=publish)
    assert router.pending_publication and router.fatal
    assert (tmp_path/'pointer.json').is_file()
    assert await router.resume_publication()
    assert not router.fatal and router.current is new
    assert calls=={'materialize':1,'publish':2}


@pytest.mark.asyncio
async def test_failing_last_certificate_check_forces_restart(tmp_path):
    old,new=generations();router=TrainerStepRouter(old)
    checks=[True,False]
    def verify(_):return checks.pop(0)
    with pytest.raises(PatchError,match='certificate'):
        await router.switch_in_place(new,verified=verify,
            flush_old=lambda _:None,carry_old=lambda *_:None,
            materialize=lambda *_:None,attest_new=lambda _:True,
            pointer=tmp_path/'pointer.json')
    assert router.fatal and not (tmp_path/'pointer.json').exists()


@pytest.mark.asyncio
async def test_cancellation_before_fence_keeps_old_trainable(tmp_path):
    old,new=generations();router=TrainerStepRouter(old)
    ready=asyncio.Event();release=asyncio.Event()
    async def step():
        async with router.step():ready.set();await release.wait()
    worker=asyncio.create_task(step());await ready.wait()
    switch=asyncio.create_task(router.switch_in_place(new,verified=lambda _:True,
        flush_old=lambda _:None,carry_old=lambda *_:None,
        materialize=lambda *_:None,attest_new=lambda _:True,
        pointer=tmp_path/'pointer.json'))
    await asyncio.sleep(.03);switch.cancel()
    with pytest.raises(asyncio.CancelledError):await switch
    release.set();await worker
    assert not router.fatal
    async with router.step() as active:assert active is old

@pytest.mark.asyncio
async def test_inplace_live_service_prewarm_and_single_model_publish(tmp_path):
    from patchlib.live_epoch_switch_v48 import (
        LiveEpochSwitchService,PreparedEpoch,certified_genesis)
    from patchlib.online_generation import _digest
    old,_=generations()
    p={'epoch':1,'manifest':'d'*64,'semantic':'e'*64,
       'room':'test','parent':'f'*64,'cut':'0'*64,'cutoffs':{}}
    gen=certified_genesis(p)
    target=TrainerGeneration(1,gen,p['manifest'],old.model,old.adapter,
                             object(),SimpleNamespace(genesis=gen))
    class Ledger:
        def latest(self):return {'proposal':p}
        def certified_epoch(self,ep):return {'proposal':p} if ep==1 else None
    phases=[]
    frozen=[False]
    async def flush(_):
        frozen[0]=True;phases.append('freeze')
    async def carry(*_):
        assert frozen[0];phases.append('carry')
    async def materialize(a,b,prepared,proposal):
        assert a.model is b.model and frozen[0]
        phases.append('materialize')
    async def attest(*_):
        phases.append('attest');return True
    async def network(*_):
        phases.append('network');return True
    async def shadow(proposal):
        phases.append('stage-only')
        return PreparedEpoch(1,_digest(proposal),p['manifest'],target,
                             tmp_path/'manifest',tmp_path/'store')
    svc=LiveEpochSwitchService(ledger=Ledger(),router=TrainerStepRouter(old),
        root=tmp_path,build_shadow=shadow,verify_local=lambda *_:True,
        flush_unpublished=flush,carry_suffix=carry,attest_journal=attest,
        transport_handoff=network,validate_shards=False,
        single_resident_materialize=materialize)
    assert not await svc.activate_next(prepare_only=True)
    assert svc.shadow_ready and phases==['stage-only']
    assert await svc.activate_next()
    assert svc.router.current is target
    assert old.model is target.model
    assert phases==['stage-only','freeze','carry','materialize','attest','network']
    assert (tmp_path/'active-epoch.json').exists()

@pytest.mark.asyncio
async def test_inplace_service_failed_materialization_aborts_instead_of_retrying(tmp_path):
    from patchlib.live_epoch_switch_v48 import (
        LiveEpochSwitchService,PreparedEpoch,certified_genesis)
    from patchlib.online_generation import _digest
    old,_=generations()
    proposal={'epoch':1,'manifest':'d'*64,'semantic':'e'*64,'room':'r',
              'parent':'f'*64,'cut':'0'*64,'cutoffs':{}}
    gen=certified_genesis(proposal)
    target=TrainerGeneration(1,gen,proposal['manifest'],old.model,old.adapter,
                             object(),SimpleNamespace(genesis=gen))
    class Ledger:
        def latest(self):return {'proposal':proposal}
        def certified_epoch(self,epoch):return {'proposal':proposal} if epoch==1 else None
    async def fail(*_):raise RuntimeError('during GPU checkpoint replacement')
    async def stage(_):
        return PreparedEpoch(1,_digest(proposal),proposal['manifest'],target,
                             tmp_path/'candidate.fmanifest',tmp_path/'store')
    svc=LiveEpochSwitchService(ledger=Ledger(),router=TrainerStepRouter(old),
        root=tmp_path,build_shadow=stage,verify_local=lambda *_:True,
        flush_unpublished=lambda _:None,carry_suffix=lambda *_:None,
        attest_journal=lambda _:True,transport_handoff=lambda *_:True,
        validate_shards=False,single_resident_materialize=fail)
    assert not await svc.activate_next(prepare_only=True)
    with pytest.raises(RuntimeError,match='during GPU'):
        await svc.activate_next()
    assert svc.router.fatal and not (tmp_path/'active-epoch.json').exists()
