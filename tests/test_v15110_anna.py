import os
import unittest
from unittest.mock import patch
from types import SimpleNamespace
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from patchlib.anna import capture, nearest_loss

class Stack(nn.Module):
    def __init__(self, ckpt=False):
        super().__init__()
        self.embed=nn.Embedding(30,12)
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(12,12),nn.Tanh()) for _ in range(4)])
        self.ckpt=ckpt
    def forward(self, ids):
        x=self.embed(ids)
        for layer in self.layers:
            x=checkpoint(layer,x,use_reentrant=False) if self.ckpt else layer(x)
        return x

class AnnaTest(unittest.TestCase):
    def test_reference_math_and_grad(self):
        torch.manual_seed(2)
        x=torch.randn(12,8,requires_grad=True)
        c=x-x.mean(0)
        z=c*(c.square().mean(0)+1e-5).rsqrt()
        z=z/z.square().sum(-1,keepdim=True).clamp_min(1e-12).sqrt()
        d=(z[:,None]-z[None,:]).square().sum(-1)
        idx=d.detach().masked_fill(torch.eye(12,dtype=torch.bool),float('inf')).topk(3,largest=False).indices
        ref=d.gather(1,idx).mean()
        actual=nearest_loss(x,3)
        torch.testing.assert_close(actual,ref)
        torch.testing.assert_close(torch.autograd.grad(actual,x)[0],torch.autograd.grad(ref,x)[0],atol=1e-6,rtol=1e-5)
    def test_capture_checkpoint_and_default_gradient(self):
        for ckpt in (False,True):
            model=Stack(ckpt)
            ids=torch.arange(20).view(2,10)
            with patch.dict(os.environ,{'KCIA_ANNA':'1'}):
                with capture(model,SimpleNamespace(),{'input_ids':ids}) as a:
                    out=model(ids)
                self.assertEqual(len(a.losses),1)
                loss=a.add_to(out.sum()*0)
                loss.backward()
            self.assertGreater(float(model.layers[-1][0].weight.grad.abs().sum()),0)
            self.assertTrue(all(not m._forward_hooks for m in model.layers))
    def test_disabled_padding_and_exception(self):
        model=Stack();ids=torch.arange(8).view(1,8)
        for args,mask in [(SimpleNamespace(no_anna=True),None),(SimpleNamespace(_metric_step=1),None),(SimpleNamespace(),torch.tensor([[1,1,0,0,0,0,0,0]]))]:
            with capture(model,args,{'input_ids':ids,'attention_mask':mask}) as a:
                out=model(ids)
            task=out.sum();self.assertIs(a.add_to(task),task)
        with self.assertRaisesRegex(RuntimeError,'test'):
            with capture(model,SimpleNamespace(),{'input_ids':ids}):
                model(ids)
                raise RuntimeError('test')
        self.assertTrue(all(not m._forward_hooks for m in model.layers))
    def test_constant_and_zero_rows(self):
        x=torch.ones(8,4,requires_grad=True)
        value=nearest_loss(x,4);value.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertEqual(float(value.detach()),0.)

if __name__=='__main__': unittest.main()

# Actual KCIA run_step with a LoHA-equipped causal model, not just loss math.
def test_kcia_pt_default_changes_loha_gradient(tmp_path, monkeypatch):
    from patchlib.core import UniversalAdapter
    from patchlib.local_training_v110 import run_step
    from test_mixed_learning_v65 import make_args
    class LM(Stack):
        def __init__(self):
            super().__init__(True)
            self.head=nn.Linear(12,30)
        def forward(self,input_ids,attention_mask=None):
            return {'logits': self.head(super().forward(input_ids))}
    monkeypatch.setenv('KCIA_ANNA','1')
    ids=torch.arange(20).view(2,10)
    grads=[]; losses=[]
    for disabled in (False,True):
        torch.manual_seed(2026)
        m=LM()
        a=UniversalAdapter(m,'toy','revision',kind='loha',rank=2,target_scope='linear')
        o=torch.optim.AdamW(list(a.trainable_parameters()),lr=.001)
        args=make_args(tmp_path,no_anna=disabled)
        loss=run_step(m,a,o,{'input_ids':ids,'attention_mask':torch.ones_like(ids),'labels':ids},args)
        assert getattr(args,'_anna_announced',False) == (not disabled)
        losses.append(loss)
        grads.append(torch.cat([p.grad.detach().flatten() for p in a.trainable_parameters() if p.grad is not None]))
        assert all(not layer._forward_hooks for layer in m.layers)
    assert losses[0]>losses[1]
    assert not torch.allclose(grads[0],grads[1])
