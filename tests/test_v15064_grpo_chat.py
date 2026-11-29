import sys, threading
from types import SimpleNamespace
import pytest, torch
from patchlib.grpo import group_advantages, clipped_loss
from patchlib.mixed_learning_v65 import MixedObjectiveTrainer, spec
from patchlib.mix_gui_v66 import normalize, DEFAULT, command_options
from patchlib.eval_chat import eos_ids, stop_sequences, matched_suffix, trim_completion
from test_mixed_learning_v65 import make_args, write, setup_model, ToyTokenizer
from test_live_eval import Toy, Tokenizer, manifest
from patchlib.live_eval import evaluate_resident, Request

class RLTokenizer(ToyTokenizer):
    def decode(self,ids,skip_special_tokens=True):
        return ''.join('a' if x==3 else 'b' for x in ids if x!=2)

def test_advantage_and_ratio():
    a=group_advantages([0.,1.,2.,1.]);assert abs(a.mean())<1e-6
    assert torch.all(group_advantages([1.,1.])==0)
    lp=torch.tensor([0.5,-0.5],requires_grad=True)
    clipped_loss(lp,torch.zeros(2),1.,.2).backward()
    assert lp.grad[0]==0 and lp.grad[1]<0

def test_real_grpo_actor_update_no_critic(tmp_path,monkeypatch):
    path=write(tmp_path,'rl.jsonl',[{'prompt':'question','reference':'a'}])
    args=make_args(tmp_path,ppo_jsonl=path,pt_weight=0.,sft_weight=0.,ppo_weight=1.,rl_algorithm='grpo',grpo_group_size=4,ppo_reward='exact',ppo_max_tokens=1,ppo_reuse=1,ppo_kl_coef=0.)
    model,adapter,opt,batch=setup_model()
    mixer=MixedObjectiveTrainer(args,RLTokenizer());args._v65_mixer=mixer
    assert mixer.critic is None and mixer.critic_optim is None
    assert 'grpo_v15064' not in spec(make_args(tmp_path,ppo_jsonl=path))
    assert spec(args)['grpo_v15064']['group_size']==4
    samples=iter([3,4,3,4])
    monkeypatch.setattr('patchlib.mps_acceleration_v108.sample_next',lambda lp,backend:(torch.tensor([[next(samples)]]),'test'))
    from patchlib.local_training_v110 import run_step
    before=[p.detach().clone() for p in adapter.trainable_parameters()]
    result=run_step(model,adapter,opt,batch,args);assert torch.isfinite(torch.tensor(result))
    assert args._v65_ppo_metrics['reward']==.5
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in adapter.trainable_parameters())
    opt.step();assert any(not torch.equal(a,b) for a,b in zip(before,adapter.trainable_parameters()))
    assert model.training
    mixer.close()

def test_gui_grpo_flags_and_reject_critic(tmp_path):
    path=write(tmp_path,'rl.jsonl',[{'prompt':'q','reference':'a'}])
    data={**DEFAULT,'enabled':True,'ppo_jsonl':str(path),'sft_weight':0.,'rl_algorithm':'grpo','ppo_kl_coef':0.,'ppo_reuse':1}
    flags=command_options(normalize(data,task='causal-lm'),state_dir=tmp_path)
    assert flags[flags.index('--rl-algorithm')+1]=='grpo'
    with pytest.raises(ValueError,match='GRPO'):normalize({**data,'distributed_critic':True},task='causal-lm')
    with pytest.raises(ValueError,match='group size'):normalize({**data,'grpo_group_size':1},task='causal-lm')

class ChatTok(Tokenizer):
    chat_template='{{ messages }}<|im_end|><|im_start|>'
    all_special_tokens=['<|im_end|>','<|im_start|>','<think>','</think>']
    unk_token_id=15
    def convert_tokens_to_ids(self,marker):return {'<|im_end|>':7,'<|im_start|>':8}.get(marker,15)
    def encode(self,marker,add_special_tokens=False):return [self.convert_tokens_to_ids(marker)]
    def apply_chat_template(self,messages,**kw):return 'native prompt'
    def __call__(self,prompt,**kw):
        assert kw.pop('add_special_tokens') is False
        return super().__call__(prompt,**kw)

def test_chat_boundaries_and_stop_no_reasoning_stop():
    tok=ChatTok();model=Toy();model.generation_config=SimpleNamespace(eos_token_id=[2,9])
    ids=eos_ids(tok,model,chat=True);assert set(ids)=={2,7,8,9}
    assert trim_completion(torch.tensor([3,4,7,5]),[],ids).tolist()==[3,4]
    assert matched_suffix([3,4,5],[[4,5]])==2
    assert stop_sequences(tok,True)==[[7],[8]]

def test_live_chat_stops_on_native_turn_marker(monkeypatch):
    monkeypatch.setitem(sys.modules,'transformers',SimpleNamespace(StoppingCriteria=object,StoppingCriteriaList=list))
    class ChatToy(Toy):
        def generate(self,input_ids,max_new_tokens,stopping_criteria,**kw):
            assert 7 in kw['eos_token_id']
            for token in (3,4,7,5):
                input_ids=torch.cat((input_ids,torch.tensor([[token]])),dim=1)
                if stopping_criteria[0](input_ids,None):break
            return input_ids
    result=evaluate_resident(ChatToy(),SimpleNamespace(lock=threading.RLock()),ChatTok(),manifest('causal-lm'),Request({'messages':[{'role':'user','content':'hi'}]}),device='cpu',context=32,metadata={})
    assert result['text']=='3 4' and result['chat_format']=='native'
