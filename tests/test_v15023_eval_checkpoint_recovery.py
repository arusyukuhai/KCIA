"""v150.23: recover GUI exports and only infer from SHA256-verified weights."""
import json
import os
from pathlib import Path

import pytest
import torch

from patchlib.shards import export_state_sharded, read_manifest, shard_map, _blob_path
from patchlib.roomid import create_room_id
from patchlib.webview_controller import WebviewController
from patchlib.eval_checkpoint_recovery_v15023 import (
    select_verified_checkpoint, validate_saved_checkpoint,
)


def _room(tmp_path):
    ctl=WebviewController(tmp_path)
    room=create_room_id()
    ctl.save({'room':room,'model':'test/model','revision':'main',
              'task':'causal-lm','seed':42,'sources':[{
                  'repo':'test/dataset','revision':'main','config':None,
                  'split':'train','columns':{'text':'text'},'weight':1.}]})
    root=ctl._room_path(room).parent
    return ctl,room,root,{'id':'test/model','revision':'main'}


def _export(root, profile, label, value):
    cp=root/'checkpoints'/profile/(label+'.shards.json')
    store=root/'models'/profile
    model=torch.nn.Linear(4,4)
    with torch.no_grad():model.weight.fill_(value)
    export_state_sharded(model,store,cp,model_id='test/model',revision='main',
                         peer_id='alice',seq=int(value),shard_bytes=65536)
    return cp,store


def test_corrupt_same_length_latest_falls_back_to_older_verified_checkpoint(tmp_path):
    ctl,room,root,desc=_room(tmp_path)
    old,store=_export(root,'peer','old',1.)
    latest,_=_export(root,'peer','latest',2.)
    os.utime(old,(1,1));os.utime(latest,(2,2))
    digest=next(iter(shard_map(read_manifest(latest))))
    bad=_blob_path(store,digest)
    data=bytearray(bad.read_bytes());data[0]^=0x40;bad.write_bytes(data)
    # Indexing intentionally probes only size, so latest still LOOKS valid.
    listed=ctl.available_checkpoints({'room':room})['checkpoints']
    assert listed[0]['file']==str(latest)
    selected,rejected=select_verified_checkpoint({
        'checkpoint':str(latest),'store':str(store),'checkpoint_revision':'main',
        'checkpoint_candidates':[
            {'checkpoint':str(latest),'store':str(store),'checkpoint_revision':'main'},
            {'checkpoint':str(old),'store':str(store),'checkpoint_revision':'main'},
        ]},desc)
    assert selected['checkpoint']==str(old.resolve())
    assert selected['checkpoint_revision']=='main'
    assert rejected and 'corrupt' in rejected[0]
    assert bad.is_file()  # forensic data not erased


def test_all_corrupt_snapshots_fail_closed_never_use_hf_base(tmp_path):
    _,_,root,desc=_room(tmp_path)
    latest,store=_export(root,'p','latest',1.)
    digest=next(iter(shard_map(read_manifest(latest))))
    _blob_path(store,digest).unlink()
    with pytest.raises(ValueError,match='No SHA256-valid learned checkpoint'):
        select_verified_checkpoint({'checkpoint':str(latest),'store':str(store),
                                    'checkpoint_revision':'main'},desc)


def test_completed_save_uses_worker_reported_manifest_not_transient_gui_path(tmp_path):
    ctl,room,root,_=_room(tmp_path)
    cp,store=_export(root,'peer','actual',1.)
    ctl._current_room=room
    ctl._checkpoint_path=root/'checkpoints'/'peer'/'never-created.shards.json'
    ctl._snapshot_request_file=root/'eval-snapshot-peer.request'
    ctl._snapshot_request_file.with_suffix('.status.json').write_text(json.dumps({
        'state':'complete','timestamp':123.0,'checkpoint':str(cp)}))
    info=ctl.eval_snapshot_status({'room':room})
    assert info['state']=='complete'
    assert info['checkpoint']==str(cp.resolve())


def test_save_status_cannot_read_checkpoint_outside_room(tmp_path):
    ctl,room,root,desc=_room(tmp_path)
    elsewhere=tmp_path/'elsewhere'
    elsewhere.mkdir()
    file=elsewhere/'saved.shards.json'
    file.write_text('{}')
    with pytest.raises(ValueError,match='outside selected room'):
        validate_saved_checkpoint(root,str(file),desc)


def test_completed_status_for_wrong_revision_fails(tmp_path):
    ctl,room,root,desc=_room(tmp_path)
    cp,store=_export(root,'p','saved',1.)
    with pytest.raises(ValueError,match='revision'):
        validate_saved_checkpoint(root,str(cp),{'id':'test/model','revision':'another'})


def test_explicit_save_retry_can_be_queued_during_stale_saving_status(tmp_path,monkeypatch):
    ctl,room,root,_=_room(tmp_path)
    ctl._current_room=room
    ctl._checkpoint_path=root/'checkpoints'/'peer'/'save.shards.json'
    ctl._snapshot_request_file=root/'eval-snapshot-peer.request'
    st=ctl._snapshot_request_file.with_suffix('.status.json')
    old=json.dumps({'state':'saving','timestamp':2.0,'checkpoint':'old-path'})
    st.write_text(old)
    monkeypatch.setattr(ctl.train,'status',lambda:True)
    result=ctl.request_eval_snapshot({'room':room})
    assert result['requested'] and result['pending']
    assert ctl._snapshot_request_file.read_text()=='eval\n'
    assert st.read_text()==old # do not clobber an active export's status
    assert ctl._queue_eval_snapshot()['pending'] # idempotent while marker exists


def test_normal_save_success_and_discovery_still_work(tmp_path):
    ctl,room,root,desc=_room(tmp_path)
    cp,store=_export(root,'p','save',1.)
    assert validate_saved_checkpoint(root,str(cp),desc,verify_hashes=True)['seq']==1
    selected,rejected=select_verified_checkpoint({'checkpoint':str(cp),'store':str(store),
                                                   'checkpoint_revision':'main'},desc)
    assert not rejected
    assert Path(selected['checkpoint'])==cp.resolve()


def test_evaluation_generates_from_verified_older_weights_when_newer_corrupt(tmp_path,monkeypatch):
    """Actually run generation through the EVAL worker, never factory base."""
    import types
    from torch import nn
    import patchlib.kcia_eval_worker as worker
    import patchlib.hf_config_v83 as hf
    import patchlib.hf_load_v85 as hfl
    from patchlib.room_manifest import make_hf_manifest

    class ToyLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(8,4)
            self.config=types.SimpleNamespace(n_positions=32,pad_token_id=0)
        @classmethod
        def from_config(cls,*a,**kw):return cls()
        def tie_weights(self):pass
        def get_input_embeddings(self):return self.embedding
        def generate(self,input_ids,**kwargs):
            token=7 if self.embedding.weight[0,0].item()>.5 else 6
            return torch.cat((input_ids,torch.tensor([[token]])),dim=-1)

    class Tok:
        chat_template=None
        model_max_length=32
        pad_token_id=0
        eos_token_id=1
        bos_token_id=1
        def __call__(self,prompt,**kwargs):
            return {'input_ids':torch.tensor([[2]]),
                    'attention_mask':torch.ones(1,1,dtype=torch.long)}
        def decode(self,ids,**kwargs):
            return 'OLDER VERIFIED' if ids.tolist()==[7] else 'WRONG WEIGHTS'

    monkeypatch.setattr(worker,'_model_class',lambda *a,**kw:ToyLM)
    monkeypatch.setattr(hf,'load_hf_config',lambda *a,**kw:types.SimpleNamespace())
    monkeypatch.setattr(hfl,'load_hf_tokenizer',lambda *a,**kw:Tok())
    old=tmp_path/'old.shards.json';latest=tmp_path/'latest.shards.json'
    store=tmp_path/'store'
    model=ToyLM()
    with torch.no_grad():model.embedding.weight.fill_(1.0)
    export_state_sharded(model,store,old,model_id='test/model',revision='main',
                         peer_id='alice',shard_bytes=65536)
    with torch.no_grad():model.embedding.weight.fill_(0.0)
    export_state_sharded(model,store,latest,model_id='test/model',revision='main',
                         peer_id='alice',shard_bytes=65536)
    digest=next(iter(shard_map(read_manifest(latest))))
    shard=_blob_path(store,digest)
    damaged=bytearray(shard.read_bytes());damaged[1]^=0x12;shard.write_bytes(damaged)
    manifest=make_hf_manifest('test/model','main',[{'repo':'test/dataset','revision':'main',
        'config':None,'split':'train','columns':{'text':'text'},'weight':1.0}])
    result=worker.run({'manifest':manifest,'scope':'trained','checkpoint':str(latest),
        'store':str(store),'checkpoint_revision':'main',
        'checkpoint_candidates':[{'checkpoint':str(old),'store':str(store),
                                  'checkpoint_revision':'main'}],
        'precision':'auto','prompt':'Hi','max_tokens':1,'temp_dir':str(tmp_path)})
    assert result['text']=='OLDER VERIFIED'
    assert result['checkpoint_seq']==0
    assert result['checkpoint_fallback'] is True
    assert result['scope']=='KCIA learned effective checkpoint'
