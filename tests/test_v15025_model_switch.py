"""v150.25: explicit signed-worker handoff and room-isolated GUI graphs."""
import pytest

from patchlib.roomid import create_room_id
from patchlib.webview_controller import WebviewController
from patchlib.live_telemetry import LocalTelemetry


def setup_rooms(ctrl):
    rooms=[create_room_id(), create_room_id()]
    for index,room in enumerate(rooms):
        ctrl.save({'room':room,'model':f'org/model-{index}', 'revision':'main',
            'task':'causal-lm','seed':42, 'sources':[{'repo':'org/data',
                'revision':'main','config':None,'split':'train',
                'columns':{'text':'text'},'weight':1.0}]})
    return rooms


def test_switch_stops_old_worker_before_starting_new_room(tmp_path, monkeypatch):
    ctrl=WebviewController(tmp_path)
    original, target=setup_rooms(ctrl)
    ctrl._current_room=original
    events=[]
    state={'running':True}
    monkeypatch.setattr(ctrl.train,'status',lambda:state['running'])
    def stop(wait=False):
        events.append(('stop',wait,ctrl._current_room))
        assert wait is True
        state['running']=False
    monkeypatch.setattr(ctrl.train,'stop',stop)
    import patchlib.webview_lifecycle_v110 as lc
    def fake_start(controller,payload,*,profile_allocator):
        events.append(('start',payload['room'],state['running']))
        assert not state['running']
        controller._current_room=payload['room']
        state['running']=True
        return {'pid':9001,'room':payload['room']}
    monkeypatch.setattr(lc,'start_training',fake_start)
    result=ctrl.switch_training({'room':target, 'expected_active_room':original})
    assert result['pid']==9001
    assert events==[('stop',True,original),('start',target,False)]
    assert ctrl._current_room==target


def test_switch_refuses_changed_owner_or_same_worker(tmp_path, monkeypatch):
    ctrl=WebviewController(tmp_path)
    original, target=setup_rooms(ctrl)
    ctrl._current_room=original
    monkeypatch.setattr(ctrl.train,'status',lambda:True)
    monkeypatch.setattr(ctrl.train,'stop',lambda **kwargs:pytest.fail('must not stop'))
    with pytest.raises(RuntimeError,match='changed'):
        ctrl.switch_training({'room':target,'expected_active_room':target})
    with pytest.raises(RuntimeError,match='already training'):
        ctrl.switch_training({'room':original,'expected_active_room':original})
    assert ctrl._current_room==original


def test_switch_timeout_does_not_start_any_other_worker(tmp_path,monkeypatch):
    ctrl=WebviewController(tmp_path)
    original,target=setup_rooms(ctrl)
    ctrl._current_room=original
    monkeypatch.setattr(ctrl.train,'status',lambda:True)
    def stop(wait=False):
        assert wait
        raise RuntimeError('training has not stopped after 30s')
    monkeypatch.setattr(ctrl.train,'stop',stop)
    import patchlib.webview_lifecycle_v110 as lc
    monkeypatch.setattr(lc,'start_training',lambda *a,**kw:pytest.fail('new trainer must not launch'))
    with pytest.raises(RuntimeError,match='not stopped'):
        ctrl.switch_training({'room':target,'expected_active_room':original})
    assert ctrl._current_room==original


def test_selecting_another_room_preserves_running_worker_but_retargets_history(tmp_path,monkeypatch):
    ctrl=WebviewController(tmp_path)
    original,target=setup_rooms(ctrl)
    telemetry_dir=tmp_path/'.kcia-gui'/'telemetry'
    telemetry_dir.mkdir(parents=True,exist_ok=True)
    paths={}
    for room,loss in ((original,5.1),(target,1.3)):
        p=telemetry_dir / f'history-{room}-peer-test.jsonl'
        writer=LocalTelemetry(p,sample_seconds=0,append=True)
        writer.record(steps=50,loss=loss,emitted=1,inbound_applied=1,inbox=0,channels=1,force=True)
        writer.close()
        paths[room]=p
    ctrl._current_room=original
    ctrl._telemetry_path=paths[original]
    monkeypatch.setattr(ctrl.train,'status',lambda:True)
    selected=ctrl.select_model({'room':target})
    assert selected['local']
    assert ctrl._current_room==original
    assert ctrl._telemetry_path==paths[original]
    data=ctrl.training_history({'room':target,'window_seconds':0})
    assert data['model_id']==target
    assert data['telemetry'][-1]['loss']==1.3
    assert ctrl.training_history({'room':original,'window_seconds':0})['telemetry'][-1]['loss']==5.1
    with pytest.raises(FileNotFoundError):
        ctrl.training_history({'room':create_room_id()})
