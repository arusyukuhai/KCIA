"""Regression: exhausted Metal OOM and full signed append must not corrupt KCIA."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import torch

from patchlib.mps_capacity_hold_v15049 import (
    MpsCapacityHold, MpsOOMExhausted, discard_uncommitted_window)
from patchlib.mps_memory_v15031 import MpsPTGradientReplay
from patchlib.training_health_v15041 import classify_training
from patchlib.disk_health_v86 import DiskPressureError
from patchlib.live_telemetry import _TELEMETRY_STATES


def test_exhausted_mps_oom_does_not_get_misclassified_as_general_error(monkeypatch):
    import patchlib.mps_runtime_v91 as rt
    async def worker(fn, *args, **kwargs):
        return fn(*args)
    monkeypatch.setattr(rt, 'model_task', worker)
    monkeypatch.setattr(torch.mps, 'empty_cache', lambda: None)
    args=SimpleNamespace(max_length=64, grad_accum=4, hf_task='causal-lm')
    replay=MpsPTGradientReplay(args,device='mps')
    class Optim:
        def __init__(self):self.grad=0
        def zero_grad(self, **kw):self.grad=0
    opt=Optim()
    adapter=SimpleNamespace(lock=threading.RLock())
    model=object()
    calls=[]
    def fail(_model,_adapter,_optimizer,batch,_args):
        opt.grad+=1
        calls.append(batch['input_ids'].shape[-1])
        raise RuntimeError('MPS backend out of memory (simulated)')
    async def step(record):
        batch={'input_ids':torch.ones(1,64,dtype=torch.long),'labels':torch.ones(1,64,dtype=torch.long)}
        if record:record(batch)
        return fail(model,adapter,opt,batch,args)
    with pytest.raises(MpsOOMExhausted,match='MPS OOM persists'):
        asyncio.run(replay.step(step,model=model,adapter=adapter,optimizer=opt,run_step=fail))
    assert opt.grad==0
    assert args.max_length<=16 or len(calls)==6
    assert replay.history  # caller explicitly discards on entering hold
    pending=[3]
    steps,dropped=discard_uncommitted_window(23,pending,replay)
    assert steps==20 and dropped==3 and pending==[0] and replay.history==[]


def test_mps_hold_never_retries_without_headroom():
    m=1024*1024
    state={'driver':3500*m}
    fake=SimpleNamespace(mps=SimpleNamespace(
        recommended_max_memory=lambda:5400*m,
        driver_allocated_memory=lambda:state['driver']))
    hold=MpsCapacityHold(fraction=.8,resume_headroom_mib=1024,cooldown=30)
    hold.enter(now=100)
    assert not hold.ready(fake,now=129)
    assert not hold.ready(fake,now=135)  # 4320-3500=820 MiB
    assert hold.active
    state['driver']=3050*m
    assert hold.ready(fake,now=140)
    assert not hold.active and hold.failures==1


def test_mps_headroom_telemetry_explains_hold():
    assert 'mps-pressure' in _TELEMETRY_STATES
    now=2200000000.
    sample={'wall_time_epoch':now,'steps':10,'state':'mps-pressure'}
    result=classify_training(running=True,samples=[sample],now=now)
    assert result['state']=='mps-pressure'
    assert 'MPS' in result['label'] and result['alert']


def test_replay_preserves_committed_progress_and_refuses_invalid_window():
    class Replay:
        def __init__(self):self.history=[1,2]
        def reset(self):self.history=[]
    r=Replay();pending=[0]
    assert discard_uncommitted_window(9,pending,r)==(9,0)
    assert not r.history
    with pytest.raises(ValueError):discard_uncommitted_window(0,[1],r)


def test_preflight_failure_before_append_does_not_write_signed_event(tmp_path):
    # Even a 100-MiB event can be refused without modifying the journal.
    from patchlib.disk_health_v86 import require_space
    import patchlib.disk_health_v86 as health
    class Disk:
        free=300*1024**2
    original=health.shutil.disk_usage
    health.shutil.disk_usage=lambda p:SimpleNamespace(free=Disk.free)
    event=tmp_path/'events.sqlite3';event.write_bytes(b'keep-signed-events')
    try:
        with pytest.raises(DiskPressureError) as caught:
            require_space(event,additional=98*1024**2,reserve_mib=512,action='pending signed local seal')
        assert caught.value.additional_bytes==98*1024**2
        assert caught.value.required_free_bytes==610*1024**2
        assert event.read_bytes()==b'keep-signed-events'
        Disk.free=700*1024**2
        require_space(event,additional=98*1024**2,reserve_mib=512,action='pending signed local seal')
    finally:health.shutil.disk_usage=original


def test_signed_event_space_wait_recovers_without_busy_spin():
    from patchlib.signed_append_wait_v15049 import wait_for_signed_append_capacity
    state={'free':120,'loops':0,'reported':[]}
    async def no_wait(seconds):
        assert seconds==5.
        state['loops']+=1
        state['free']+=250
    def check(path, *, additional, reserve_mib, action):
        assert additional==98 and reserve_mib==512
        if state['free']<610:
            exc=DiskPressureError('low space')
            exc.additional_bytes=98
            raise exc
    result=asyncio.run(wait_for_signed_append_capacity('journal.sqlite3',
        reserve_mib=512,additional_bytes=98,
        shutdown=SimpleNamespace(is_set=lambda:False),
        on_hold=lambda err:state['reported'].append(str(err)),
        sleep=no_wait,space_check=check))
    assert result and state['loops']==2 and len(state['reported'])==2


def test_signed_event_space_wait_shutdown_does_not_publish():
    from patchlib.signed_append_wait_v15049 import wait_for_signed_append_capacity
    state={'stop':False,'attempts':0}
    async def stop_after_sleep(_):state['stop']=True
    def fail(*args,**kw):
        state['attempts']+=1
        raise DiskPressureError('still full')
    result=asyncio.run(wait_for_signed_append_capacity('journal.sqlite3',
        reserve_mib=512,additional_bytes=100,
        shutdown=SimpleNamespace(is_set=lambda:state['stop']),
        on_hold=lambda _:None,sleep=stop_after_sleep,space_check=fail))
    assert result is False and state['attempts']==1
