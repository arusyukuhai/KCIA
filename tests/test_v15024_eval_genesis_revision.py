"""Regression: real KCIA genesis fingerprint is NOT the Hub config revision."""
from pathlib import Path
import json

import pytest
import torch

from patchlib.state import export_state, semantic_state_sha256
from patchlib.shards import export_state_sharded
from patchlib.webview_controller import WebviewController
from patchlib.roomid import create_room_id
from patchlib.eval_identity_v15024 import allowed_eval_revisions
from patchlib.eval_checkpoint_recovery_v15023 import (validate_saved_checkpoint,
                                                      select_verified_checkpoint)


def _setup(tmp_path):
    ctl=WebviewController(tmp_path)
    room=create_room_id()
    ctl.save({'room':room,'model':'test/model','revision':'main',
              'task':'causal-lm','seed':42,'sources':[{
                  'repo':'test/dataset','revision':'main','config':None,
                  'split':'train','columns':{'text':'text'},'weight':1.}]})
    root=ctl._room_path(room).parent
    desc={'id':'test/model','revision':'main'}
    model=torch.nn.Linear(4,4)
    genesis=root/'genesis.fstate'
    export_state(model,genesis,model_id='test/model',revision='main',peer_id='genesis')
    derived='fstate-sha256:'+semantic_state_sha256(genesis)
    cp=root/'checkpoints'/'peer-a'/'learned.shards.json'
    store=root/'models'/'peer-a'
    with torch.no_grad():model.weight.add_(3)
    export_state_sharded(model,store,cp,model_id='test/model',revision=derived,
                         peer_id='alice',seq=12,shard_bytes=65536)
    return ctl,room,root,desc,derived,cp,store


def test_historical_genesis_revision_survives_ui_save_and_evaluation(tmp_path):
    ctl,room,root,desc,rev,cp,store=_setup(tmp_path)
    assert rev in allowed_eval_revisions(root,desc,profile='peer-a')
    assert validate_saved_checkpoint(root,str(cp),desc,verify_hashes=True)['seq']==12
    candidates=ctl.available_checkpoints({'room':room})
    assert candidates['checkpoints'][0]['revision']==rev
    ctl._current_room=room
    ctl._snapshot_request_file=root/'eval-snapshot-peer-a.request'
    ctl._snapshot_request_file.with_suffix('.status.json').write_text(json.dumps({
        'state':'complete','timestamp':1.0,'checkpoint':str(cp)}))
    assert ctl.eval_snapshot_status({'room':room})['state']=='complete'
    chosen, rejected=select_verified_checkpoint({
        'checkpoint':str(cp),'store':str(store),
        'checkpoint_revision':rev,'checkpoint_room_root':str(root)},desc)
    assert not rejected and chosen['checkpoint_revision']==rev


def test_unknown_fingerprint_is_not_accepted_even_with_valid_shard_hashes(tmp_path):
    ctl,room,root,desc,rev,cp,store=_setup(tmp_path)
    model=torch.nn.Linear(4,4)
    bad=root/'checkpoints'/'peer-a'/'forged.shards.json'
    export_state_sharded(model,store,bad,model_id='test/model',
                         revision='fstate-sha256:'+'a'*64,peer_id='alice',shard_bytes=65536)
    with pytest.raises(ValueError,match='pinned genesis'):
        validate_saved_checkpoint(root,str(bad),desc,verify_hashes=True)
    result=ctl.available_checkpoints({'room':room})
    assert len(result['checkpoints'])==1
    assert any('pinned genesis' in item['reason'] for item in result['invalid'])


def test_cross_room_snapshot_denied_even_with_same_model(tmp_path):
    _,_,root,desc,rev,cp,store=_setup(tmp_path)
    other=tmp_path/'different-room'
    other.mkdir()
    # Never let a GUI-provided path mix stores/rooms after a model switch.
    with pytest.raises(ValueError,match='outside selected room'):
        select_verified_checkpoint({'checkpoint':str(cp),'store':str(store),
            'checkpoint_revision':rev,'checkpoint_room_root':str(other)},desc)


def test_corrupted_genesis_prevents_worker_revision_acceptance(tmp_path):
    _,_,root,desc,rev,cp,store=_setup(tmp_path)
    archive=root/'genesis.fstate'
    data=bytearray(archive.read_bytes())
    # Corrupt the original source ZIP without altering the checkpoint manifest.
    data[len(data)//2]^=1
    archive.write_bytes(data)
    with pytest.raises(ValueError,match='No SHA256-valid learned checkpoint'):
        select_verified_checkpoint({'checkpoint':str(cp),'store':str(store),
          'checkpoint_revision':rev,'checkpoint_room_root':str(root)},desc)


def test_missing_genesis_never_unconditionally_allows_derived_revision(tmp_path):
    _,_,root,desc,rev,cp,store=_setup(tmp_path)
    (root/'genesis.fstate').rename(root/'genesis.absent.backup')
    with pytest.raises(ValueError,match='pinned genesis'):
        validate_saved_checkpoint(root,str(cp),desc)


def test_real_inference_from_original_genesis_revision(tmp_path, monkeypatch):
    """End-to-end: a saved fstate fingerprint (not Hub revision) generates."""
    import types
    from torch import nn
    from patchlib.room_manifest import make_hf_manifest
    import patchlib.kcia_eval_worker as worker
    import patchlib.hf_config_v83 as hf
    import patchlib.hf_load_v85 as hfl

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding=nn.Embedding(8,4)
            self.config=types.SimpleNamespace(n_positions=32,pad_token_id=0)
        @classmethod
        def from_config(cls,*a,**kw):return cls()
        def tie_weights(self):pass
        def get_input_embeddings(self):return self.embedding
        def generate(self,input_ids,**kwargs):
            value=7 if self.embedding.weight[0,0].item()>.5 else 6
            return torch.cat((input_ids,torch.tensor([[value]],device=input_ids.device)),dim=-1)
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
            return 'LEARNED WEIGHTS' if ids.tolist()==[7] else 'BASE NOT LEARNED'

    ctl,room,root,desc,_,_,_=_setup(tmp_path)
    cp=root/'checkpoints'/'peer-a'/'learned-llm.shards.json'
    store=root/'models'/'peer-a'
    model=Model()
    archive=root/'genesis.fstate'
    export_state(model,archive,model_id='test/model',revision='main',peer_id='genesis')
    fingerprint='fstate-sha256:'+semantic_state_sha256(archive)
    with torch.no_grad():model.embedding.weight.fill_(1)
    export_state_sharded(model,store,cp,model_id='test/model',revision=fingerprint,
                         peer_id='alice',seq=9,shard_bytes=65536)
    monkeypatch.setattr(worker,'_model_class',lambda *a,**kw:Model)
    monkeypatch.setattr(hf,'load_hf_config',lambda *a,**kw:types.SimpleNamespace())
    monkeypatch.setattr(hfl,'load_hf_tokenizer',lambda *a,**kw:Tok())
    manifest=make_hf_manifest('test/model','main',[{'repo':'test/dataset',
        'revision':'main','config':None,'split':'train',
        'columns':{'text':'text'},'weight':1.0}])
    result=worker.run({'manifest':manifest,'scope':'trained',
        'checkpoint':str(cp),'store':str(store),
        'checkpoint_revision':fingerprint,'checkpoint_room_root':str(root),
        'precision':'auto','prompt':'Hello','max_tokens':1,'temp_dir':str(tmp_path)})
    assert result['text']=='LEARNED WEIGHTS'
    assert result['scope']=='KCIA learned effective checkpoint'
    assert result['checkpoint_seq']==9
