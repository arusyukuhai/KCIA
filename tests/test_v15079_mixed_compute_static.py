"""Regression cases for the consolidated run; not executed in the static audit."""
import weakref
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from patchlib import core, local_training_v110 as local
from patchlib.mixed_kernels_v110 import _features


@pytest.mark.parametrize('telemetry', [None, 'enabled'])
def test_pt_logits_not_retained_during_sft(telemetry):
    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(8, 4)
            self.head=nn.Linear(4, 8)
        def forward(self, input_ids, attention_mask=None):
            out=self.head(self.emb(input_ids))
            self.last=weakref.ref(out)
            return {'logits': out}
    model=LM()
    adapter=core.UniversalAdapter(model,'toy','rev',kind='lora',rank=2,target_scope='linear')
    opt=torch.optim.AdamW(list(adapter.trainable_parameters()))
    def sft_loss(model, target):
        assert model.last() is None
        return next(iter(adapter.trainable_parameters())).square().mean()
    mixer=SimpleNamespace(sft=object(),ppo=None,sft_loss=sft_loss,counts={'pt':0})
    args=SimpleNamespace(sft_jsonl='unused',ppo_jsonl=None,pt_weight=1.,sft_weight=1.,
                         grad_accum=1,device='cpu',hf_task='causal-lm',loss_policy='auto',
                         telemetry_file=telemetry,_v65_mixer=mixer,_v65_mixer_adapter=adapter)
    ids=torch.tensor([[1,2,3]])
    local.run_step(model,adapter,opt,{'input_ids':ids,'labels':ids},args)
    assert mixer.counts['pt']==1
    if telemetry:
        assert 0<=args._v107_pt_accuracy<=1


def test_shared_critic_features_match_original_and_detach():
    logits=torch.randn(2,5,17,requires_grad=True)
    lp=F.log_softmax(logits,dim=-1)
    entropy=-(lp.exp()*lp).sum(-1)
    result=_features(logits,offset=3,logp=lp,entropy=entropy)
    torch.testing.assert_close(result,_features(logits,offset=3),rtol=0,atol=0)
    assert not result.requires_grad


def test_read_only_actor_norm_and_nonfinite_rejection():
    p=nn.Parameter(torch.zeros(2));p.grad=torch.tensor([3.,4.])
    q=nn.Parameter(torch.zeros(1));q.grad=torch.tensor([12.])
    assert local._actor_grad_norm([p,q])==pytest.approx(13.)
    assert torch.equal(p.grad,torch.tensor([3.,4.]))
    assert local._actor_grad_norm([])==0.
    q.grad.fill_(float('nan'))
    with pytest.raises(ValueError,match='nonfinite'):
        local._actor_grad_norm([p,q])


def test_combined_factor_size_selects_hybrid(monkeypatch):
    rank=32
    parts=[torch.empty(5000,rank) for _ in range(4)]
    marker=object()
    monkeypatch.setattr(core,'_loha_hybrid_factor_product',lambda *a,**k:marker)
    assert core._linear_factor_product(torch.empty(1,5000),parts,'loha',rank,rank) is marker


@pytest.mark.parametrize('kind', ['lora','loha'])
def test_unit_scale_factor_forward_backward(kind):
    spec=core.FactorDelta((8,6),kind,2,2)
    for p in spec.parts:
        with torch.no_grad():p.normal_()
    x=torch.randn(3,6,requires_grad=True)
    overlay=core.Overlay(spec)
    fast=overlay.apply_linear(x)
    dense=F.linear(x,spec.delta())
    torch.testing.assert_close(fast,dense,rtol=1e-5,atol=1e-5)
    params=[x,*spec.parts]
    fast_grads=torch.autograd.grad(fast.sum(),params)
    dense_grads=torch.autograd.grad(dense.sum(),params)
    for a,b in zip(fast_grads,dense_grads):
        torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-5)
