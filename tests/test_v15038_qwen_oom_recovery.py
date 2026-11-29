"""v150.38 memory-safety regressions. No Qwen weights or MPS required."""
import asyncio
import gc
import threading
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from patchlib.chunked_causal_v15038 import eligible, qwen35_chunked_pt_loss
from patchlib.mps_memory_v15031 import MpsPTGradientReplay


class TinyBase(nn.Module):
    def __init__(self,vocab=73,dim=16):
        super().__init__()
        self.embedding=nn.Embedding(vocab,dim)
        self.net=nn.Sequential(nn.Linear(dim,dim), nn.Tanh())

    def forward(self, input_ids, attention_mask=None, use_cache=False, return_dict=True):
        return SimpleNamespace(last_hidden_state=self.net(self.embedding(input_ids)))


class TinyQwen(nn.Module):
    def __init__(self,vocab=73,dim=16):
        super().__init__()
        self.config=SimpleNamespace(model_type='qwen3_5_text')
        self.model=TinyBase(vocab,dim)
        self.lm_head=nn.Linear(dim,vocab,bias=False)
        self.lm_head.out_features=100000  # only affects gate, not tensor shape

    def forward(self, input_ids, labels, attention_mask=None):
        state=self.model(input_ids).last_hidden_state
        return {'loss':F.cross_entropy(self.lm_head(state[:,:-1]).float().reshape(-1,73),
                labels[:,1:].reshape(-1),ignore_index=-100)}


class ChunkedTest(unittest.TestCase):
    def test_matches_normal_forward_loss_gradients(self):
        torch.manual_seed(401)
        model=TinyQwen()
        model.train()
        ids=torch.randint(0,73,(2,39))
        labels=ids.clone()
        labels[0,3]= -100
        labels[1,20:25]=-100
        batch={'input_ids':ids,'labels':labels,'attention_mask':torch.ones_like(ids)}
        args=SimpleNamespace(hf_task='causal-lm',loss_policy='auto',input_map=None)
        self.assertTrue(eligible(model,args,batch))
        reference=model(**batch)['loss']
        reference.backward()
        gradients={n:p.grad.clone() for n,p in model.named_parameters()}
        model.zero_grad(set_to_none=True)
        with patch.dict('os.environ',{'KCIA_CLM_HEAD_CHUNK_TOKENS':'5'}):
            output=qwen35_chunked_pt_loss(model,batch,compute_accuracy=True)
            loss=output['loss']
            loss.backward()
        self.assertTrue(torch.allclose(loss.detach(),reference.detach(),rtol=1e-5,atol=1e-6))
        for name,p in model.named_parameters():
            self.assertTrue(torch.allclose(p.grad,gradients[name],rtol=1e-4,atol=3e-6),name)
        self.assertIsNone(output['logits'])
        with torch.no_grad():
            logits=model.lm_head(model.model(ids).last_hidden_state[:,:-1])
            predicted=logits.argmax(-1)
            expected=((predicted==labels[:,1:]) & (labels[:,1:]!=-100)).sum().item()/(labels[:,1:]!=-100).sum().item()
        self.assertAlmostEqual(output['kcia_token_accuracy'],expected,places=6)

    def test_real_pt_run_step_uses_bounded_path_and_backprop(self):
        from patchlib.local_training_v110 import run_step
        torch.manual_seed(54)
        model=TinyQwen()
        optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
        adapter=SimpleNamespace(lock=threading.RLock())
        args=SimpleNamespace(device='cpu',hf_task='causal-lm',loss_policy='auto',
                             input_map=None,grad_accum=1,telemetry_file='telemetry',
                             _metric_step=0,pt_weight=1.0)
        ids=torch.randint(0,73,(1,26))
        mask=torch.ones_like(ids)
        result=run_step(model,adapter,optimizer,{'input_ids':ids,'labels':ids.clone(),
                       'attention_mask':mask},args)
        self.assertGreater(result,0)
        self.assertTrue(getattr(args,'_kcia_chunked_head_announced',False))
        self.assertIsNotNone(getattr(args,'_latest_accuracy',None))
        self.assertGreater(sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None),0)
        optimizer.step()

    def test_no_untrusted_tasks_or_mixed_objectives(self):
        model=TinyQwen()
        args=SimpleNamespace(hf_task='causal-lm',loss_policy='auto',input_map=None)
        batch={'input_ids':torch.ones((1,8),dtype=torch.long),'labels':torch.ones((1,8),dtype=torch.long)}
        self.assertFalse(eligible(model,args,batch,mixed=True))
        model.config.model_type='llama'
        self.assertFalse(eligible(model,args,batch))
        model.config.model_type='qwen3_5_text'
        batch['random_arg']=torch.tensor([5])
        self.assertFalse(eligible(model,args,batch))

    def test_ignore_only_validates_before_forward(self):
        model=TinyQwen()
        ids=torch.ones(1,8,dtype=torch.long)
        with self.assertRaisesRegex(ValueError,'no next-token labels'):
            qwen35_chunked_pt_loss(model,{'input_ids':ids,'labels':torch.full_like(ids,-100)})


class OOMTracebackTest(unittest.IsolatedAsyncioTestCase):
    async def test_failed_forward_traceback_not_retained_during_replay(self):
        # A stand-in for an MPS tensor kept in a failed torch forward frame.
        # Weak reference must die BEFORE the recovery worker begins.
        class Resource: pass
        state={'resource':None,'replayed':0}
        class FakeOptimizer:
            def zero_grad(self, **kwargs): pass
        class FakeLock:
            def __enter__(self): return self
            def __exit__(self,*a): return False
        adapter=SimpleNamespace(lock=FakeLock())
        optimizer=FakeOptimizer()
        args=SimpleNamespace(grad_accum=4,max_length=64,hf_task='causal-lm')
        runner=MpsPTGradientReplay(args,device='mps')

        async def fail_with_frame(_):
            survivor=Resource()
            state['resource']=weakref.ref(survivor)
            runner.record({'input_ids':torch.ones((1,64),dtype=torch.long)})
            raise RuntimeError('MPS backend out of memory')

        def mock_model_task(func,*a,**kw):
            async def run():
                gc.collect()
                if func.__name__ == 'clean_failed_step':
                    self.assertIsNone(state['resource'](), 'failed traceback retains GPU frame')
                return func(*a)
            return run()

        async def faux_step():
            return None
        # route the replay operation through a fake compute worker; do not
        # require torch.mps or an actual Apple machine in this test.
        async def fake_task(func,*a,**kw):
            gc.collect()
            if func.__name__ == 'clean_failed_step':
                self.assertIsNone(state['resource'](), 'failed traceback retains GPU frame')
                return None
            if func is faux_step:
                state['replayed']+=1
                return 0.5
            return func(*a)

        with patch('patchlib.mps_runtime_v91.model_task',fake_task), patch('torch.mps.empty_cache',return_value=None):
            result=await runner.step(fail_with_frame,model=None,adapter=adapter,
                                     optimizer=optimizer,run_step=faux_step)
        self.assertEqual(result,0.5)
        self.assertEqual(state['replayed'],1)

if __name__=='__main__': unittest.main()
