"""Regression for plural answers on local SFT/PPO/GRPO Hub sources."""
from types import SimpleNamespace
import pytest
from patchlib.hf_mixed_datasets_v68 import HFRowCycle,HFMixedDatasetError
from test_mixed_learning_v65 import make_args,ToyTokenizer
from patchlib.mixed_learning_v65 import MixedObjectiveTrainer

REV='a'*40

def cycle(role,answers,**overrides):
    other='response' if role=='sft' else 'reference'
    spec=dict(repo='org/qa',revision=REV,config=None,split='train',
              prompt_column='prompt',require_reference=True,**{other+'_column':other})
    spec.update(overrides)
    row={'question':'Q','answers':answers,'date':'today','metadata':{},'qid':'1'}
    return HFRowCycle(spec,role,dataset_factory=lambda *a,**k:[row])

@pytest.mark.parametrize('role',['sft','ppo'])
@pytest.mark.parametrize('answers',['A',['A','B'],{'text':['A','B'],'answer_start':[0,4]},[{'answer':'A','id':1},{'answer':'B'}],['','A']])
def test_plural_answers(role,answers):
    s=cycle(role,answers)
    expected={'prompt':'Q',('response' if role=='sft' else 'reference'):'A'}
    assert s.peek()==expected
    assert s.next()==expected
    assert s.next()==expected
    assert s._resolved_mapping==('columns',('question','answers'))
    s.close()

@pytest.mark.parametrize('answers',[[],{'score':1},[{'answer':'A','text':'B'}],[' '],42])
def test_invalid_target_fails_closed(answers):
    s=cycle('ppo',answers)
    with pytest.raises(HFMixedDatasetError):s.peek()
    s.close()

def test_explicit_answers_and_nested_text():
    for field in ('answers','answers.text'):
        s=cycle('ppo',{'text':['A','B']},prompt_column='question',reference_column=field)
        assert s.next()=={'prompt':'Q','reference':'A'}
        s.close()

def test_explicit_missing_not_overridden():
    s=cycle('ppo',['A'],prompt_column='missing',reference_column='answers')
    with pytest.raises(HFMixedDatasetError,match='Missing Hub column'):s.peek()
    s.close()

@pytest.mark.parametrize('algorithm',['ppo','grpo'])
def test_trainer_preflight(monkeypatch,tmp_path,algorithm):
    import patchlib.mixed_learning_v65 as mixed
    real=HFRowCycle
    monkeypatch.setattr(mixed,'HFRowCycle',lambda spec,role:real(spec,role,dataset_factory=lambda *a,**k:[{'question':'Q','answers':['A','B'],'date':'now','metadata':{},'qid':'1'}]))
    args=make_args(tmp_path,ppo_hf_repo='org/qa',ppo_hf_revision=REV,ppo_hf_split='train',
                   ppo_reward='token_match',sft_weight=0.,pt_weight=0.,rl_algorithm=algorithm,ppo_kl_coef=0.,ppo_reuse=1)
    trainer=MixedObjectiveTrainer(args,ToyTokenizer())
    try:
        assert trainer.ppo.next()=={'prompt':'Q','reference':'A'}
    finally:trainer.close()

def test_gui_probe_plural_answers(monkeypatch):
    import patchlib.hf_mixed_datasets_v68 as hf
    from patchlib.webview_controller import WebviewController
    monkeypatch.setattr(hf,'HFRowCycle',lambda spec,role:HFRowCycle(spec,role,dataset_factory=lambda *a,**k:[{'question':'PRIVATE QUESTION','answers':['PRIVATE ANSWER'],'qid':'1'}]))
    result=WebviewController.probe_mixed_dataset(object(),dict(role='ppo',repo='org/qa',revision=REV,config='',split='train',prompt_column='prompt',reference_column='reference'))
    assert result['ready'] and result['prompt_column']=='question' and result['reference_column']=='answers'
    assert 'PRIVATE' not in str(result)
