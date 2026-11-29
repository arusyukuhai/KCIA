"""v150.31: scripted MPS failures without Apple hardware or HF downloads."""
import asyncio
import threading
from types import SimpleNamespace
import torch
import pytest

from patchlib.mps_memory_v15031 import (
    MpsPTGradientReplay, cap_text_batch, is_mps_oom)
from patchlib.memory_runtime_v15026 import memory_snapshot, soft_pressure


def test_detect_only_mps_oom():
    assert is_mps_oom(RuntimeError('MPS backend out of memory (allocated 4.1GiB)'))
    assert not is_mps_oom(RuntimeError('CUDA out of memory'))
    assert not is_mps_oom(RuntimeError('MPS timeout'))


def test_token_cap_keeps_alignment_and_classification_labels():
    b={'input_ids':torch.ones(2,64,dtype=torch.long),
       'attention_mask':torch.ones(2,64,dtype=torch.long),
       'labels':torch.ones(2,64,dtype=torch.long), 'scalar':torch.tensor([7,9])}
    res=cap_text_batch(b,24,'causal-lm')
    assert all(res[k].shape == (2,24) for k in ('input_ids','attention_mask','labels'))
    assert b['input_ids'].shape == (2,64)
    classify={**b,'labels':torch.tensor([0,1])}
    assert cap_text_batch(classify,24,'sequence-classification')['labels'].shape == (2,)


def test_oom_replays_entire_uncommitted_window_without_double_grad(monkeypatch):
    import patchlib.mps_runtime_v91 as mps
    from patchlib.local_training_v110 import torch as localtorch
    async def fake_model_task(fn,*args,**kwargs):
        return fn(*args)
    monkeypatch.setattr(mps,'model_task',fake_model_task)
    monkeypatch.setattr(localtorch.mps,'empty_cache',lambda:None)

    args=SimpleNamespace(max_length=64,grad_accum=4,hf_task='causal-lm',
                         sft_weight=0.,ppo_weight=0.)
    replay=MpsPTGradientReplay(args,device='mps')
    class Opt:
        grad=0
        def zero_grad(self,**kw): self.grad=0
    opt=Opt()
    adapter=SimpleNamespace(lock=threading.RLock())
    model=object()
    failed=[False]
    calls=[]
    def train_step(_model,_adapter,_opt,batch,_args):
        n=int(batch['input_ids'].shape[-1])
        calls.append(n)
        # Exercise recovery after partial gradient modification.
        opt.grad+=1
        if failed[0] and n > 32:
            raise RuntimeError('MPS backend out of memory (simulated)')
        return float(n)
    async def one_step():
        async def run(record):
            batch={'input_ids':torch.ones(1,64,dtype=torch.long),
                   'attention_mask':torch.ones(1,64,dtype=torch.long),
                   'labels':torch.ones(1,64,dtype=torch.long)}
            batch=cap_text_batch(batch,args.max_length,args.hf_task)
            if record: record(batch)
            return train_step(model,adapter,opt,batch,args)
        return await replay.step(run,model=model,adapter=adapter,
                                 optimizer=opt,run_step=train_step)
    async def check():
        assert await one_step()==64
        assert await one_step()==64
        assert opt.grad==2
        failed[0]=True
        result=await one_step()
        assert result<=32
        assert args.max_length<=32
        assert replay.recoveries == 1
        assert opt.grad==3, 'failed backward must not double-count optimizer gradients'
        assert len(replay.history)==3
        replay.reset()  # normal optimizer step clears the replay window
        assert len(replay.history)==0
    asyncio.run(check())
    assert 64 in calls and 48 in calls and 36 in calls and 27 in calls


def test_memory_pressure_detects_mps_cache_even_with_low_cpu_rss():
    m=1024*1024
    guard=SimpleNamespace(_process=SimpleNamespace(memory_info=lambda:SimpleNamespace(rss=90*m)),
                          _memory=object(),max_rss_bytes=1500*m,
                          _available_bytes=lambda:3200*m,
                          policy=SimpleNamespace(gpu_memory_fraction=.8))
    fake_mps=SimpleNamespace(current_allocated_memory=lambda:600*m,
                             driver_allocated_memory=lambda:3200*m,
                             recommended_max_memory=lambda:5400*m)
    fake_torch=SimpleNamespace(mps=fake_mps)
    snap=memory_snapshot(guard,torch_module=fake_torch,device='mps')
    assert snap['device_budget_bytes']==int(5400*m*.8)
    assert soft_pressure(snap)
    fake_mps.driver_allocated_memory=lambda:1100*m
    assert not soft_pressure(memory_snapshot(guard,torch_module=fake_torch,device='mps'))


def test_mixed_ppo_disables_unsafe_replay():
    args=SimpleNamespace(grad_accum=4,sft_weight=1.,ppo_weight=.2)
    # Weight defaults alone do NOT imply mixed mode.
    assert MpsPTGradientReplay(args,device='mps').enabled
    args.ppo_jsonl='samples.jsonl'
    assert not MpsPTGradientReplay(args,device='mps').enabled
