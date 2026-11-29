"""The snapshot UI must not certify missing shards as a saved EVAL checkpoint."""
import json
from pathlib import Path
import torch
from patchlib.webview_controller import WebviewController
from patchlib.shards import export_state_sharded,read_manifest,shard_map,_blob_path
from patchlib.roomid import create_room_id


def _make(tmp_path):
    ctl=WebviewController(tmp_path)
    room=create_room_id()
    ctl.save({'room':room,'model':'example/tiny','revision':'main',
              'task':'causal-lm','seed':42,'sources':[{
              'repo':'example/data','revision':'main','config':None,'split':'train',
              'columns':{'text':'text'},'weight':1.}]})
    root=ctl._room_path(room).parent
    cp=root/'checkpoints'/'peer'/'saved.shards.json'
    store=root/'models'/'peer'
    export_state_sharded(torch.nn.Linear(2,2),store,cp,model_id='example/tiny',
                         revision='main',peer_id='alice',shard_bytes=65536)
    ctl._current_room=room
    ctl._checkpoint_path=cp
    ctl._snapshot_request_file=root/'eval-snapshot-peer.request'
    st=ctl._snapshot_request_file.with_suffix('.status.json')
    st.write_text(json.dumps({'state':'complete','timestamp':1,'checkpoint':str(cp)}))
    return ctl,room,cp,store


def test_complete_snapshot_is_usable(tmp_path):
    ctl,room,cp,store=_make(tmp_path)
    status=ctl.eval_snapshot_status({'room':room})
    assert status['state']=='complete'
    assert ctl.available_checkpoints({'room':room})['checkpoints']


def test_snapshot_not_complete_when_shard_missing(tmp_path):
    ctl,room,cp,store=_make(tmp_path)
    digest=next(iter(shard_map(read_manifest(cp))))
    _blob_path(store,digest).unlink()
    status=ctl.eval_snapshot_status({'room':room})
    assert status['state']=='error'
    assert 'shards' in status['error']
    assert cp.is_file()


def test_save_request_with_dead_worker_reports_error(tmp_path):
    ctl,room,cp,store=_make(tmp_path)
    ctl._snapshot_request_file.with_suffix('.status.json').unlink()
    ctl._snapshot_request_file.write_text('eval')
    result=ctl.eval_snapshot_status({'room':room})
    assert result['state']=='error'
    assert 'trainer has stopped' in result['error']
