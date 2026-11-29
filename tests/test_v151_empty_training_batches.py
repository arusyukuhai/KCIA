"""v151: streamed empty records must not kill a long-running WAN trainer."""
from __future__ import annotations

import itertools
import sys
import types
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from patchlib.core import PatchError
from patchlib.hf_datasets import batches_from_room
from patchlib.model_contract_v64 import ModelContractError, invoke_model
from patchlib.room_manifest import make_hf_manifest
from scripts.wan_preflight import local_report


class FakeTokenizer:
    pad_token = '<pad>'
    eos_token = '<eos>'
    pad_token_id = 0

    def __call__(self, texts, *, return_token_type_ids=True, **kwargs):
        assert return_token_type_ids is False
        toks = [t.split() for t in texts]
        width = max(map(len, toks))  # empty-only batch intentionally has shape [B, 0]
        ids = torch.zeros(len(texts), width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(toks):
            ids[i, :len(row)] = torch.arange(1,len(row)+1)
            mask[i, :len(row)] = 1
        return {'input_ids': ids, 'attention_mask': mask}


def setup_room(monkeypatch):
    from patchlib import hf_load_v85
    monkeypatch.setattr(hf_load_v85, 'load_hf_tokenizer', lambda *a, **kw: FakeTokenizer())
    monkeypatch.setitem(sys.modules, 'transformers', types.SimpleNamespace(
        DataCollatorForLanguageModeling=lambda *a, **kw: None))
    m = make_hf_manifest('org/model', 'main', [
        {'repo':'org/corpus','revision':'main','config':None,'split':'train',
         'columns':{'text':'text'},'weight':1}])
    args = SimpleNamespace(hf_task='causal-lm',batch_size=1,max_length=64,peer_id='p')
    return args, m


def test_skips_empty_streamed_text_and_one_token_batches(monkeypatch):
    args, m = setup_room(monkeypatch)
    samples=iter([{'text':''}, {'text':'  \n'}, {'text':'only'},
                  {'text':'good training data'}, {'text':'another valid example'}])
    itr=batches_from_room(args,m,rows=samples)
    batch=next(itr)
    assert tuple(batch['input_ids'].shape)==(1,3)
    assert batch['labels'].tolist()==[[1,2,3]]
    assert next(itr)['attention_mask'].sum().item()==3


def test_blank_source_fails_loudly_and_bounded(monkeypatch):
    args, m = setup_room(monkeypatch)
    count = [0]
    def forever():
        while True:
            count[0]+=1
            yield {'text':' \t'}
    with pytest.raises(PatchError,match='too many blank rows'):
        next(batches_from_room(args,m,rows=forever()))
    assert count[0]==64


def test_short_nonblank_source_fails_loudly_and_bounded(monkeypatch):
    args,m=setup_room(monkeypatch)
    with pytest.raises(PatchError,match='16 consecutive batches'):
        next(batches_from_room(args,m,rows=itertools.repeat({'text':'word'})))


def test_invalid_direct_batches_fail_before_forward():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.forward_count=0
        def forward(self,input_ids):
            self.forward_count+=1
            return input_ids.float()
    model=Model()
    with pytest.raises(ModelContractError,match='empty batch/sequence'):
        invoke_model(model, {'input_ids':torch.empty(1,0,dtype=torch.long)})
    assert model.forward_count==0
    out=invoke_model(model, {'input_ids':torch.ones(1,2,dtype=torch.long)})
    assert out.shape==(1,2) and model.forward_count==1


def test_all_ignored_causal_labels_fail_before_model_forward():
    from threading import RLock
    from patchlib.local_training_v110 import run_step
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb=nn.Embedding(8,4)
            self.forward_count=0
        def forward(self,**kwargs):
            self.forward_count+=1
            raise AssertionError('an invalid batch must never reach forward()')
    model=Model()
    args=SimpleNamespace(device='cpu',hf_task='causal-lm',pt_weight=1.)
    batch={'input_ids':torch.tensor([[1,2]]),
           'labels':torch.tensor([[-100,-100]])}
    with pytest.raises(ModelContractError,match='no valid next-token targets'):
        run_step(model,SimpleNamespace(lock=RLock()),None,batch,args)
    assert model.forward_count==0


def test_mac_preflight_detects_missing_psutil(monkeypatch):
    from scripts import wan_preflight
    original=wan_preflight.importlib.util.find_spec
    monkeypatch.setattr(wan_preflight.importlib.util,'find_spec',
                        lambda name: None if name=='psutil' else original(name))
    r=local_report('mac')
    assert 'psutil' in r['missing']
