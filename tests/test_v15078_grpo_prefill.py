from types import SimpleNamespace
import torch
import pytest
from patchlib import grpo_prefill as gp
from patchlib.grpo import reference_reward


def _mock_prefill(monkeypatch, *, supported=True, headroom=2**31):
    key = torch.ones(1, 2, 3, 4)
    past = ((key, key.clone()),) if supported else {'custom': key}
    calls = []
    def run(model, ids, args, state):
        calls.append(ids.shape[1])
        state.update(active=True, past=past, last_len=ids.shape[1])
        return torch.arange(8, dtype=torch.float32).reshape(1, 1, 8)
    monkeypatch.setattr(gp, '_cached_step_logits', run)
    monkeypatch.setattr(gp, 'estimate_cache_bytes', lambda *a: 1024)
    monkeypatch.setattr(gp, 'available_memory_bytes', lambda _: headroom)
    shared = gp.SharedPrefill(SimpleNamespace(config=object()), torch.tensor([[1,2,3]]), SimpleNamespace(), 4)
    return shared, past, calls


def test_independent_branches_and_ownership(monkeypatch):
    shared, past, calls = _mock_prefill(monkeypatch)
    a = shared.branch()
    a['past'][0][0].add_(2)
    b = shared.branch()
    assert torch.equal(b['past'][0][0], torch.ones_like(b['past'][0][0]))
    assert b['past'][0][0].data_ptr() != past[0][0].data_ptr()
    assert b['last_len'] == 3 and calls == [3]
    final = shared.branch(last=True)
    assert final['past'] is past and not shared.state


@pytest.mark.parametrize('supported,headroom', [(False, 2**31), (True, 1024)])
def test_unsupported_or_low_memory_transfers_only_once(monkeypatch,supported,headroom):
    shared,past,_ = _mock_prefill(monkeypatch,supported=supported,headroom=headroom)
    assert shared.branch()['past'] is past
    assert shared.branch() == {'active': None, 'past': None}


def test_copy_oom_falls_back_without_sharing(monkeypatch):
    shared,past,_ = _mock_prefill(monkeypatch)
    def fail(*args):
        raise torch.OutOfMemoryError('cache allocation')
    monkeypatch.setattr(gp,'_clone_past',fail)
    monkeypatch.setattr(gp,'release_allocator_cache',lambda _:None)
    assert shared.branch()['past'] is past
    assert shared.branch()['past'] is None


def test_single_token_never_allocates_cache(monkeypatch):
    def fail(*a): raise AssertionError('cache should not be requested')
    monkeypatch.setattr(gp,'_cached_step_logits',fail)
    monkeypatch.setattr(gp,'_rollout_logits',lambda *a:torch.zeros(1,1,8))
    shared=gp.SharedPrefill(object(),torch.tensor([[1,2,3]]),SimpleNamespace(),1)
    assert not shared.state and not shared.branch()['active']


def test_reference_tokenization_reused():
    class Tok:
        def __init__(self):self.calls=[]
        def decode(self, tokens, **kw):return 'a'
        def encode(self, text, **kw):self.calls.append(text);return [ord(c) for c in text]
    tok=Tok(); cache=[]
    for _ in range(3):
        assert reference_reward(tok,[1],'ab','token_match',reference_cache=cache)==.5
    assert tok.calls.count('ab')==1


def test_opt_out(monkeypatch):
    monkeypatch.setenv('KCIA_GRPO_SHARED_PREFILL','off')
    assert not gp.enabled()


def test_group_prefill_call_count_and_independent_sampling(monkeypatch):
    from patchlib import grpo
    from patchlib import eval_chat
    from patchlib import mps_acceleration_v108
    class Tok:
        def encode(self, text, **kw): return [1,2,3]
        def decode(self, tokens, **kw): return 'answer'
    class Actor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config=SimpleNamespace()
    args=SimpleNamespace(ppo_max_tokens=2, grpo_group_size=4, ppo_reward='exact', ppo_clip=.2)
    mixer=SimpleNamespace(args=args,tok=Tok(),ppo=SimpleNamespace(next=lambda:{'prompt':'q','reference':'answer'}),counts={'ppo':0})
    model=Actor(); calls=[]
    def forward(model,ids,args,state):
        calls.append(ids.shape[1])
        if state['active'] is None:
            assert ids.shape[1]==3
            k=torch.zeros(1,1,3,1)
            state.update(active=True,past=((k,k.clone()),),last_len=3)
        else:
            assert state['last_len']==3
            assert not state['past'][0][0].any()
            state['past'][0][0].add_(1)
        return torch.zeros(1,1,8)
    monkeypatch.setenv('KCIA_GRPO_SHARED_PREFILL','auto')
    monkeypatch.setattr(gp,'_cached_step_logits',forward)
    monkeypatch.setattr(grpo,'_cached_step_logits',forward)
    monkeypatch.setattr(gp,'estimate_cache_bytes',lambda *a:1024)
    monkeypatch.setattr(gp,'available_memory_bytes',lambda *a:2**31)
    monkeypatch.setattr(eval_chat,'eos_ids',lambda *a,**kw:[])
    sampled=iter([1,2,3,4,5,6,7,1]); chosen=[]
    def sample(*a,**kw):
        token=next(sampled);chosen.append(token)
        return torch.tensor([[token]]),'mock'
    monkeypatch.setattr(mps_acceleration_v108,'sample_next',sample)
    loss,metrics=grpo.backward_group(mixer,model,'cpu',1.)
    assert calls==[3,4,4,4,4] and chosen==[1,2,3,4,5,6,7,1]
    assert loss==0 and metrics['group_size']==4 and model.training
