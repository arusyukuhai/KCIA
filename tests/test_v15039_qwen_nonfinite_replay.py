"""Regression tests for Qwen3.5 NaN/Inf detection, safe PT replay and data isolation."""
import asyncio
import copy
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from patchlib.chunked_causal_v15038 import qwen35_chunked_pt_loss
from patchlib.model_contract_v64 import ModelContractError
from patchlib.mps_memory_v15031 import MpsPTGradientReplay, is_qwen35_nonfinite


class NumericBase(nn.Module):
    def __init__(self, nan_at=65):
        super().__init__()
        self.embed=nn.Embedding(100,8)
        self.nan_at=nan_at

    def forward(self,input_ids,attention_mask=None,use_cache=False,return_dict=True):
        out=self.embed(input_ids)
        if input_ids.shape[1] >= self.nan_at:
            out=out * torch.tensor(float('nan'))
        return SimpleNamespace(last_hidden_state=out)


class NumericQwen(nn.Module):
    def __init__(self,nan_at=65):
        super().__init__()
        self.config=SimpleNamespace(model_type='qwen3_5_text')
        self.model=NumericBase(nan_at)
        self.lm_head=nn.Linear(8,100)


class NumericReplayTests(unittest.IsolatedAsyncioTestCase):
    def make(self, nan_at=65, initial=96):
        model=NumericQwen(nan_at)
        optimizer=torch.optim.AdamW(model.parameters(),lr=0.005)
        args=SimpleNamespace(hf_task='causal-lm',max_length=initial,grad_accum=4,
                             pt_weight=1.,sft_jsonl=None,ppo_jsonl=None,
                             sft_hf_repo='',ppo_hf_repo='')
        adapter=SimpleNamespace(lock=threading.RLock())
        runner=MpsPTGradientReplay(args,device='mps')
        batch={'input_ids':torch.randint(0,100,(1,initial))}
        batch['labels']=batch['input_ids'].clone()
        return model, optimizer, args, adapter, runner, batch

    async def test_nonfinite_hidden_replays_at_short_context(self):
        model,opt,args,adapter,runner,batch=self.make(nan_at=80)
        def run_step(model,adapter,optimizer,batch,args):
            with adapter.lock:
                output=qwen35_chunked_pt_loss(model,batch)
                loss=output['loss']
                (loss/args.grad_accum).backward()
                return float(loss.detach())
        async def make_step(record):
            record(batch)
            return run_step(model,adapter,opt,batch,args)
        async def fake_model_task(func,*a,**kw):
            return func(*a)
        before={k:v.detach().clone() for k,v in model.state_dict().items()}
        with patch('patchlib.mps_runtime_v91.model_task',fake_model_task), patch('torch.mps.empty_cache',return_value=None):
            result=await runner.step(make_step,model=model,adapter=adapter,
                                     optimizer=opt,run_step=run_step)
        self.assertTrue(result>0)
        self.assertEqual(args.max_length,72)
        self.assertEqual(runner.recoveries,1)
        self.assertEqual(len(runner.history),1)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertTrue(all(torch.equal(v,model.state_dict()[k]) for k,v in before.items()))

    async def test_replay_rebuilds_prior_gradient_window_without_double_count(self):
        model,opt,args,adapter,runner,batch1=self.make(nan_at=120,initial=96)
        batch2={'input_ids':torch.randint(0,100,(1,96))}
        batch2['labels']=batch2['input_ids'].clone()
        reference=copy.deepcopy(model)

        def run_step(model,adapter,optimizer,batch,args):
            loss=qwen35_chunked_pt_loss(model,batch)['loss']
            (loss/args.grad_accum).backward()
            return float(loss.detach())

        async def fake_task(func,*a,**kw):return func(*a)
        async def first(recorder):
            recorder(batch1)
            return run_step(model,adapter,opt,batch1,args)
        async def second(recorder):
            recorder(batch2)
            return run_step(model,adapter,opt,batch2,args)
        with patch('patchlib.mps_runtime_v91.model_task',fake_task), patch('torch.mps.empty_cache',return_value=None):
            await runner.step(first,model=model,adapter=adapter,optimizer=opt,run_step=run_step)
            model.model.nan_at=80
            await runner.step(second,model=model,adapter=adapter,optimizer=opt,run_step=run_step)
        self.assertEqual(args.max_length,72)
        self.assertEqual(len(runner.history),2)
        reference.model.nan_at=80
        for batch in (batch1,batch2):
            short={k:v[:,:72] for k,v in batch.items()}
            (qwen35_chunked_pt_loss(reference,short)['loss']/4).backward()
        for a,b in zip(model.parameters(),reference.parameters()):
            self.assertTrue(torch.allclose(a.grad,b.grad,rtol=1e-5,atol=1e-6))

    async def test_persistent_nonfinite_clears_grads_not_optimizer_state(self):
        model,opt,args,adapter,runner,batch=self.make(nan_at=2)
        def step(model,adapter,optimizer,batch,args):
            loss=qwen35_chunked_pt_loss(model,batch)['loss']
            loss.backward()
        async def make_step(recorder):
            recorder(batch)
            return step(model,adapter,opt,batch,args)
        async def fake_task(func,*a,**kw):
            return func(*a)
        with patch('patchlib.mps_runtime_v91.model_task',fake_task), patch('torch.mps.empty_cache',return_value=None):
            with self.assertRaisesRegex(RuntimeError,'nonfinite Qwen3.5 PT'):
                await runner.step(make_step,model=model,adapter=adapter,optimizer=opt,run_step=step)
        self.assertEqual(len(opt.state),0)
        self.assertTrue(all(p.grad is None for p in model.parameters()))

    def test_gradient_check_is_non_mutating_and_fails_closed(self):
        from patchlib.local_training_v110 import _check_qwen_mps_gradients
        p=nn.Parameter(torch.ones(4))
        p.grad=torch.tensor([0.1,0.2,0.3,0.4])
        adapter=SimpleNamespace(trainable_parameters=lambda: [p])
        saved=p.grad.clone()
        _check_qwen_mps_gradients(adapter)
        self.assertTrue(torch.equal(saved,p.grad))
        p.grad[2]=float('nan')
        with self.assertRaisesRegex(ModelContractError,'nonfinite Qwen3.5 PT adapter'):
            _check_qwen_mps_gradients(adapter)
        self.assertTrue(torch.isnan(p.grad[2]))

    def test_non_qwen_not_swallowed(self):
        model,_,args,_,_,_=self.make()
        failure=ModelContractError('nonfinite loss')
        self.assertTrue(is_qwen35_nonfinite(failure,model,args))
        model.config.model_type='gpt_neo'
        self.assertFalse(is_qwen35_nonfinite(failure,model,args))
        self.assertFalse(is_qwen35_nonfinite(ValueError('nonfinite loss'),model,args))

if __name__=='__main__':unittest.main()
