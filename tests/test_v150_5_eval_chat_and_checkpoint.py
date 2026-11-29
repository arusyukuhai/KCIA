"""Offline regression tests for Eval checkpoint recovery and chat inference."""
from __future__ import annotations
import json
import os
import sys
import types
from pathlib import Path

import pytest
from patchlib.eval_chat import validate_chat_messages, render_chat_prompt
from patchlib.roomid import create_room_id
from patchlib.webview_controller import WebviewController


def room_payload():
    return dict(room=create_room_id(),model='example/tiny',revision='main',task='causal-lm',
        seed=42,sources=[{'repo':'example/data','revision':'main','config':None,
                          'split':'train','columns':{'text':'text'},'weight':1.0}])


def test_chat_messages_are_validated():
    messages=[{'role':'system','content':'Answer briefly.'},
              {'role':'user','content':'Hello'},
              {'role':'assistant','content':'Hi'},
              {'role':'user','content':'How are you?'}]
    assert validate_chat_messages(messages)==messages
    for invalid in ([{'role':'user','content':'hi'},{'role':'user','content':'again'}],
                    [{'role':'assistant','content':'hi'}],
                    [{'role':'system','content':'hi'}],
                    [{'role':'user','content':''}],
                    [{'role':'tool','content':'x'}]):
        with pytest.raises(ValueError):validate_chat_messages(invalid)


def test_chat_tokenizer_template_and_plain_completion():
    messages=[{'role':'user','content':'Hello'},{'role':'assistant','content':'Hi'},
              {'role':'user','content':'Again'}]
    class Native:
        chat_template='custom'
        def apply_chat_template(self,entries,**kwargs):
            assert kwargs['add_generation_prompt'] is True
            assert entries==messages
            return '<user>Hello</user><assistant>Hi</assistant><user>Again</user><assistant>'
    assert render_chat_prompt(Native(),messages)[1] is True
    fallback,present=render_chat_prompt(types.SimpleNamespace(chat_template=None),messages)
    assert not present and fallback.endswith('User: Again\nAssistant:')
    assert 'Assistant: Hi' in fallback


def test_latest_damaged_snapshot_does_not_hide_older_valid_one(tmp_path):
    import torch
    from patchlib.shards import export_state_sharded
    ctl=WebviewController(tmp_path)
    data=room_payload();ctl.save(data)
    root=ctl._room_path(data['room']).parent
    folder=root/'checkpoints'/'p';folder.mkdir(parents=True)
    good=folder/'old.shards.json';store=root/'models'/'p'
    export_state_sharded(torch.nn.Linear(2,2),store,good,
                         model_id=data['model'],revision=data['revision'],peer_id='alice',shard_bytes=65536)
    bad=folder/'new.shards.json';bad.write_text('{"broken": true}')
    now=bad.stat().st_mtime
    os.utime(good,(now-10,now-10));os.utime(bad,(now,now))
    found=ctl.available_checkpoints({'room':data['room']})
    assert len(found['checkpoints'])==1
    assert Path(found['checkpoints'][0]['file'])==good
    assert found['invalid'] and found['invalid'][0]['file']==bad.name


def test_missing_weight_shard_is_rejected_without_erasing_manifest(tmp_path):
    import torch
    from patchlib.shards import export_state_sharded, shard_map, read_manifest, _blob_path
    ctl=WebviewController(tmp_path);data=room_payload();ctl.save(data)
    root=ctl._room_path(data['room']).parent
    folder=root/'checkpoints'/'p';folder.mkdir(parents=True)
    store=root/'models'/'p';file=folder/'test.shards.json'
    export_state_sharded(torch.nn.Linear(2,2),store,file,model_id=data['model'],
                         revision=data['revision'],peer_id='alice',shard_bytes=65536)
    key=next(iter(shard_map(read_manifest(file))))
    _blob_path(store,key).unlink()
    result=ctl.available_checkpoints({'room':data['room']})
    assert result['checkpoints']==[] and 'missing' in result['invalid'][0]['reason']
    assert file.is_file()  # forensic evidence is retained


def test_controller_requires_generation_model_and_limits_chat(tmp_path,monkeypatch):
    ctl=WebviewController(tmp_path);data=room_payload();ctl.save(data)
    with pytest.raises(ValueError,match='Chat'):
        ctl.evaluate({'room':data['room'],'scope':'base','messages':
                     [{'role':'user','content':'Hello'}, {'role':'user','content':'Oops'}]})
    fake=types.SimpleNamespace(pid=123,poll=lambda:None,terminate=lambda:None)
    monkeypatch.setattr('patchlib.webview_controller.subprocess.Popen',lambda *a,**kw:fake)
    response=ctl.evaluate({'room':data['room'],'scope':'base','messages':
                           [{'role':'user','content':'Hello'}],'max_tokens':5})
    assert response['scope']=='Explicit HF base'
    out=json.loads(ctl._eval_result.with_name(ctl._eval_result.name.replace('.output.json','.input.json')).read_text())
    assert out['messages']==[{'role':'user','content':'Hello'}]


def test_gui_chat_controls_exist_and_script_parses():
    root=Path(__file__).resolve().parent.parent
    html=(root/'web'/'desktop_webview.html').read_text()
    js=(root/'web'/'desktop_webview.js').read_text()
    for name in ('evalMode','evalChatTranscript','evalChatSystem','clearEvalChat'):
        assert 'id="'+name+'"' in html
        assert name in js


def test_trained_chat_uses_actual_snapshot_weights_and_previous_turns(tmp_path,monkeypatch):
    """Run trained chat inference using real sharded weights, no HF download."""
    import torch
    from torch import nn
    from patchlib.shards import export_state_sharded
    from patchlib.kcia_eval_worker import run
    from patchlib.room_manifest import make_hf_manifest
    import patchlib.hf_config_v83 as hf
    import patchlib.hf_load_v85 as hfl
    import patchlib.kcia_eval_worker as eval_worker

    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(16,4)
            self.config=types.SimpleNamespace(n_positions=64,pad_token_id=0)
        def tie_weights(self):pass
        def get_input_embeddings(self):return self.embedding
        @classmethod
        def from_config(cls,cfg,**kwargs):return cls()
        def generate(self,input_ids,**kwargs):
            # Generation depends on learned weights, not merely base IDs.
            digit=7 if self.embedding.weight[0,0].item()>.5 else 8
            return torch.cat((input_ids,torch.tensor([[digit]])),dim=-1)

    seen=[]
    class Tok:
        chat_template='native'
        model_max_length=64
        pad_token_id=0;eos_token_id=1;bos_token_id=1
        truncation_side='right'
        def apply_chat_template(self,history,**kwargs):
            assert kwargs['add_generation_prompt']
            seen.append([m['content'] for m in history])
            return '|'.join(f"<{m['role']}>{m['content']}" for m in history)+'|<assistant>'
        def __call__(self,prompt,**kwargs):
            assert '<user>hello' in prompt and '<assistant>first answer' in prompt
            assert '<user>next' in prompt
            assert self.truncation_side=='left'
            return {'input_ids':torch.tensor([[2,3]]),'attention_mask':torch.ones(1,2,dtype=torch.long)}
        def decode(self,ids,**kwargs):return 'learned' if ids.tolist()==[7] else 'base'
    monkeypatch.setattr(hf,'load_hf_config',lambda *a,**kw:types.SimpleNamespace())
    monkeypatch.setattr(hfl,'load_hf_tokenizer',lambda *a,**kw:Tok())
    monkeypatch.setattr(eval_worker,'_model_class',lambda manifest:ToyLM)
    original=ToyLM()
    with torch.no_grad():original.embedding.weight.fill_(1.)
    saved=tmp_path/'effective.shards.json';store=tmp_path/'store'
    export_state_sharded(original,store,saved,model_id='example/tiny',revision='main',peer_id='alice',shard_bytes=65536)
    manifest=make_hf_manifest('example/tiny','main',[{'repo':'example/data','revision':'main',
                          'config':None,'split':'train','columns':{'text':'text'},'weight':1.0}])
    result=run({'manifest':manifest,'scope':'trained','checkpoint':str(saved),
                'checkpoint_revision':'main','store':str(store),'temp_dir':str(tmp_path),
                'precision':'auto','prompt':'','max_tokens':2,
                'messages':[{'role':'user','content':'hello'},
                            {'role':'assistant','content':'first answer'},
                            {'role':'user','content':'next'}]})
    assert result['text']=='learned'
    assert result['scope']=='KCIA learned effective checkpoint'
    assert result['chat_format']=='native'
    assert seen==[['hello','first answer','next']]
