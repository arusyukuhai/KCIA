"""Regression coverage for differentiable RL logit selection and mode preservation."""
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from patchlib.mixed_kernels_v110 import _logits
from patchlib.mixed_errors_v110 import MixedLearningError


class SuffixActor(nn.Module):
    def __init__(self, ignore=False):
        super().__init__()
        self.emb=nn.Embedding(32,8)
        self.head=nn.Linear(8,32)
        self.calls=[]
        self.ignore=ignore
    def forward(self,input_ids,attention_mask,logits_to_keep=0,use_cache=True):
        self.calls.append((input_ids.shape[1],logits_to_keep,use_cache))
        hidden=self.emb(input_ids).cumsum(1)
        if logits_to_keep and not self.ignore:
            hidden=hidden[:,-logits_to_keep:]
        return {'logits':self.head(hidden)}


@pytest.mark.parametrize('ignore',[False,True])
@pytest.mark.parametrize('start,length',[(0,2),(3,2),(5,1)])
def test_suffix_matches_dense_logits_and_gradients(ignore,start,length):
    torch.manual_seed(1)
    model=SuffixActor(ignore)
    ids=torch.tensor([[1,2,3,4,5,6]])
    args=SimpleNamespace(input_map='')
    actual=_logits(model,ids,args,start=start,length=length)
    actual.square().mean().backward()
    gradients=[p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    expected=model(ids,torch.ones_like(ids))['logits'][:,start:start+length]
    expected.square().mean().backward()
    assert model.calls[0]==(6,6-start,False)
    torch.testing.assert_close(actual,expected)
    for actual_grad,p in zip(gradients,model.parameters()):
        torch.testing.assert_close(actual_grad,p.grad)


def test_custom_mapping_retains_dense_contract():
    model=SuffixActor()
    ids=torch.tensor([[1,2,3]])
    result=_logits(model,ids,SimpleNamespace(input_map={'input_ids':'input_ids'}),start=1,length=1)
    assert model.calls[0]==(3,0,True)
    assert result.shape==(1,1,32)


def test_invalid_slice_rejected_before_forward():
    model=SuffixActor()
    with pytest.raises(MixedLearningError,match='selection'):
        _logits(model,torch.tensor([[1,2]]),SimpleNamespace(),start=1,length=2)
    assert not model.calls


def test_ppo_reuse_restores_heterogeneous_modes(tmp_path):
    from test_mixed_learning_v65 import make_args,write,setup_model,ToyTokenizer
    from patchlib.mixed_learning_v65 import MixedObjectiveTrainer
    path=write(tmp_path,'rl.jsonl',[{'prompt':'question','reference':'a'}])
    model,adapter,optimizer,batch=setup_model()
    mixer=MixedObjectiveTrainer(make_args(tmp_path,ppo_jsonl=path),ToyTokenizer())
    model.train(); model.emb.eval()
    before=[m.training for m in model.modules()]
    try:
        for _ in range(2):
            actor,critic,metrics=mixer.ppo_loss(model,torch.device('cpu'))
            assert [m.training for m in model.modules()]==before
            assert actor.requires_grad and critic.requires_grad
        # Exercise finally on a failing cached rollout too.
        mixer.cached['old_lp'].fill_(float('nan')); mixer.reuses=0
        with pytest.raises(MixedLearningError):
            mixer.ppo_loss(model,torch.device('cpu'))
        assert [m.training for m in model.modules()]==before
    finally:
        mixer.close()


def test_rl_non_dynamic_cache_never_allocated(monkeypatch):
    from test_v15066_runtime_audit import CacheActor
    from patchlib.mixed_kernels_v110 import _cached_step_logits
    from patchlib import live_eval_cache
    monkeypatch.setattr(live_eval_cache,'available_memory_bytes',lambda _:2**31)
    model=CacheActor()
    model.generation_config=SimpleNamespace(cache_implementation='offloaded')
    state={'active':None,'past':None}
    _cached_step_logits(model,torch.tensor([[1,2]]),SimpleNamespace(),state)
    assert state['active'] is False and model.calls==[(2,False,1)]


def test_no_implicit_training_kv_cache_without_suffix_abi():
    class PlainActor(nn.Module):
        def forward(self,input_ids,attention_mask,use_cache=True):
            assert not use_cache
            return {'logits':torch.nn.functional.one_hot(input_ids,8).float()}
    result=_logits(PlainActor(),torch.tensor([[1,2,3]]),SimpleNamespace(),start=1,length=1)
    assert result.argmax(-1).item()==2
