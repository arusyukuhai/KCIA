"""Regression: a Qwen3.5 min-context gradient NaN must not crash WAN training.

Only gradient windows which are proven uncommitted may be discarded. Signed
updates and optimizer moments are never modified by the hold controller.
"""
import asyncio
import threading
import time
from types import SimpleNamespace

import pytest
import torch

from patchlib.model_contract_v64 import ModelContractError
from patchlib.mps_memory_v15031 import MpsPTGradientReplay
from patchlib.mps_capacity_hold_v15049 import (
    MpsOOMExhausted, MpsNumericExhausted, MpsNumericsHold, MpsCapacityHold,
    handle_uncommitted_mps_failure,rewind_discarded_telemetry_steps,
)
from patchlib.live_telemetry import _TELEMETRY_STATES,LocalTelemetry,recent_samples
from patchlib.training_health_v15041 import classify_training


class DummyOptimizer:
    def __init__(self):
        self.gradient=0
        self.steps=0
        self.moments=[4,5]
    def zero_grad(self,**kwargs):
        self.gradient=0
    def step(self):
        self.steps+=1


def _runner(*,initial=16):
    args=SimpleNamespace(hf_task='causal-lm',grad_accum=4,max_length=initial,
        pt_weight=1.,sft_jsonl=None,ppo_jsonl=None,sft_hf_repo='',ppo_hf_repo='')
    model=SimpleNamespace(config=SimpleNamespace(model_type='qwen3_5_text'))
    adapter=SimpleNamespace(lock=threading.RLock())
    optimizer=DummyOptimizer()
    return MpsPTGradientReplay(args,device='mps'),model,adapter,optimizer,args


@pytest.mark.parametrize('initial', [16,64])
def test_persistent_nonfinite_yields_typed_recoverable_error_and_keeps_moments(monkeypatch,initial):
    import patchlib.mps_runtime_v91 as rt
    async def fake_task(fn,*a,**kw):return fn(*a)
    monkeypatch.setattr(rt,'model_task',fake_task)
    monkeypatch.setattr(torch.mps,'empty_cache',lambda:None)
    replay,model,adapter,opt,args=_runner(initial=initial)
    bat={'input_ids':torch.ones(1,initial,dtype=torch.long),
         'labels':torch.ones(1,initial,dtype=torch.long)}
    def run_step(*unused):
        opt.gradient+=1
        raise ModelContractError('nonfinite Qwen3.5 PT adapter gradients; no optimizer update')
    async def first(record):
        record(bat)
        return run_step()
    with pytest.raises(MpsNumericExhausted,match='nonfinite') as result:
        asyncio.run(replay.step(first,model=model,adapter=adapter,optimizer=opt,run_step=run_step))
    assert opt.gradient==0
    assert opt.steps==0 and opt.moments==[4,5]
    assert len(replay.history)==1
    assert args.max_length==16
    pending=[1]
    num=MpsNumericsHold(cooldown=30.)
    gpu=MpsCapacityHold()
    local_steps,dropped,state=handle_uncommitted_mps_failure(
        result.value,1,pending,replay,gpu,num)
    assert (local_steps,dropped,state)==(0,1,'numeric-pressure')
    assert pending==[0] and replay.history==[]
    assert not gpu.active and num.active


def test_oom_still_uses_mps_capacity_hold_not_numeric():
    replay,model,adapter,opt,args=_runner(initial=16)
    replay.history.append({'input_ids':torch.ones(1,16)})
    pending=[2]
    numeric=MpsNumericsHold();gpu=MpsCapacityHold()
    steps,dropped,state=handle_uncommitted_mps_failure(
        MpsOOMExhausted('mock'), 7,pending,replay,gpu,numeric)
    assert (steps,dropped,state)==(5,2,'mps-pressure')
    assert gpu.active and not numeric.active


def test_numeric_backoff_is_time_not_false_mps_headroom():
    numeric=MpsNumericsHold(cooldown=30,maximum=120)
    for n,when,interval in [(1,100,30),(2,200,60),(3,300,120),(4,500,120)]:
        numeric.enter(now=when)
        assert numeric.failures==n and numeric.active
        assert not numeric.ready(now=when+interval-1)
        assert numeric.ready(now=when+interval+1)
    numeric.reset_on_committed_optimizer_step()
    assert numeric.failures==0 and not numeric.active
    numeric.enter(now=900)
    assert numeric.next_check==930


def test_numeric_hold_never_coerces_arbitrary_runtime_failures():
    replay,model,adapter,opt,args=_runner()
    with pytest.raises(TypeError,match='unexpected'):
        handle_uncommitted_mps_failure(RuntimeError('schema error'),0,[0],replay,
             MpsCapacityHold(),MpsNumericsHold())


def test_numeric_pressure_is_durable_telemetry_and_user_visible(tmp_path):
    assert 'numeric-pressure' in _TELEMETRY_STATES
    filename=tmp_path/'samples.jsonl'
    tel=LocalTelemetry(filename,sample_seconds=0)
    tel.record(steps=10,loss=4.,emitted=7,inbound_applied=1,inbox=0,channels=1,
               state='numeric-pressure',force=True)
    tel.close()
    sample=recent_samples(filename)[-1]
    assert sample['state']=='numeric-pressure'
    health=classify_training(running=True,samples=[sample],
        logs='KCIA QWEN NUMERIC HOLD: context=16 consecutive_failures=3 optimizer_state=unchanged',now=time.time())
    assert health['state']=='numeric-pressure' and health['alert']
    assert '連続失敗 3回' in health['reason']
    assert '学習中' not in health['label']
    log='KCIA QWEN NUMERIC HOLD: context=16 consecutive_failures=3\nKCIA QWEN NUMERIC RETRY'
    now=time.time()
    health=classify_training(running=True,samples=[{'steps':11,'state':'training','wall_time_epoch':now}],logs=log,now=now)
    assert health['state']=='training'


def test_discarded_uncommitted_microbatches_do_not_inflate_gui_step_count():
    assert rewind_discarded_telemetry_steps(24,3)==21
    assert rewind_discarded_telemetry_steps(10,0)==10
    for total,dropped in [(0,1),(-1,0),(1,-1),(2,3),(2,2.0)]:
        with pytest.raises(ValueError):
            rewind_discarded_telemetry_steps(total,dropped)
