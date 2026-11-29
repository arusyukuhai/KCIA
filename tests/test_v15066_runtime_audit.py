from types import SimpleNamespace
import pytest
import torch
from torch import nn
from patchlib.mixed_kernels_v110 import _cached_step_logits
from patchlib.eval_chat import validate_chat_messages
from patchlib import live_eval_cache

class CacheActor(nn.Module):
    def __init__(self, fail=None):
        super().__init__()
        self.config=SimpleNamespace(num_hidden_layers=2,num_attention_heads=2,hidden_size=8)
        self.calls=[]; self.fail=fail
    def forward(self,input_ids,attention_mask,past_key_values=None,use_cache=True,logits_to_keep=0):
        self.calls.append((input_ids.shape[1],use_cache,logits_to_keep))
        if past_key_values is not None and self.fail:
            raise self.fail
        ids=input_ids if past_key_values is None else torch.cat([past_key_values,input_ids],dim=1)
        assert ids.shape==attention_mask.shape
        logits=torch.nn.functional.one_hot(ids.cumsum(1)%16,16).float()
        return {'logits':logits[:,-logits_to_keep:] if logits_to_keep else logits,'past_key_values':ids if use_cache else None}

@pytest.mark.parametrize('failure',[torch.OutOfMemoryError('cache OOM'),TypeError('past_key_values unsupported'),None])
def test_cache_fallback_preserves_prefix_and_last_logit(monkeypatch,failure):
    monkeypatch.setattr(live_eval_cache,'available_memory_bytes',lambda _:2**31)
    model=CacheActor(failure); args=SimpleNamespace(ppo_kv_cache='auto',ppo_max_tokens=5)
    state={'active':None,'past':None}; ids=torch.tensor([[1,2,3]])
    with torch.no_grad():
        first=_cached_step_logits(model,ids,args,state)
        assert first.shape==(1,1,16) and state['active']
        ids=torch.tensor([[1,2,3,4]])
        second=_cached_step_logits(model,ids,args,state)
        assert second.argmax(-1).item()==10
        assert model.calls[:2]==[(3,True,1),(1,True,1)]
        if failure:
            assert state=={'active':False,'past':None}
            assert model.calls[-1]==(4,False,1)
        else:
            assert state['active']


def test_cache_memory_admission_and_no_hidden_default_cache(monkeypatch):
    monkeypatch.setattr(live_eval_cache,'available_memory_bytes',lambda _:1024)
    model=CacheActor();state={'active':None,'past':None}
    with torch.no_grad():
        _cached_step_logits(model,torch.tensor([[1,2]]),SimpleNamespace(),state)
    assert model.calls==[(2,False,1)] and not state['active']


def test_unrelated_error_is_not_swallowed(monkeypatch):
    monkeypatch.setattr(live_eval_cache,'available_memory_bytes',lambda _:2**31)
    model=CacheActor(RuntimeError('bad model weights'));state={'active':None,'past':None}
    with torch.no_grad():
        _cached_step_logits(model,torch.tensor([[1]]),SimpleNamespace(),state)
        with pytest.raises(RuntimeError,match='bad model weights'):
            _cached_step_logits(model,torch.tensor([[1,2]]),SimpleNamespace(),state)

@pytest.mark.parametrize('system',[[],[{'role':'system','content':'policy'}]])
def test_chat_rejects_orphan_assistant(system):
    with pytest.raises(ValueError,match='start with a user'):
        validate_chat_messages(system+[{'role':'assistant','content':'a'},{'role':'user','content':'b'}])


def test_grpo_zero_reward_telemetry(tmp_path,monkeypatch):
    from test_mixed_learning_v65 import make_args,write,setup_model
    from test_v15064_grpo_chat import RLTokenizer
    from patchlib.grpo import backward_group
    from patchlib.mixed_learning_v65 import MixedObjectiveTrainer
    path=write(tmp_path,'rl.jsonl',[{'prompt':'question','reference':'a'}])
    args=make_args(tmp_path,ppo_jsonl=path,pt_weight=0.,sft_weight=0.,ppo_weight=1.,rl_algorithm='grpo',grpo_group_size=2,ppo_reward='exact',ppo_max_tokens=1,ppo_reuse=1,ppo_kl_coef=0.)
    model,adapter,opt,batch=setup_model(); mixer=MixedObjectiveTrainer(args,RLTokenizer())
    monkeypatch.setattr('patchlib.mps_acceleration_v108.sample_next',lambda lp,backend:(torch.tensor([[4]]),'test'))
    try:
        for i in range(1,3):
            loss,metrics=backward_group(mixer,model,'cpu',1.)
            assert loss==0 and metrics['zero_reward_streak']==i and metrics['flat_reward_streak']==i
        assert all(p.grad is None for p in adapter.trainable_parameters())
    finally:mixer.close()


def test_offline_eval_status_is_room_scoped(tmp_path,monkeypatch):
    from test_v15033_eval_oom_isolation import _controller
    ctl,room=_controller(tmp_path)
    monkeypatch.setattr('patchlib.webview_controller.subprocess.Popen',lambda *a,**kw:SimpleNamespace(pid=99,poll=lambda:None))
    ctl.evaluate({'room':room,'scope':'base','prompt':'hi','max_tokens':8})
    assert ctl.eval_status()['room']==room and ctl.eval_status()['running']


def test_runtime_provenance():
    from patchlib.release_provenance_v15109 import runtime_source_status
    assert runtime_source_status()['integrity']=='matched'
