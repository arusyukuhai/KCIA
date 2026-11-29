"""Latest training selection remains stable across GUI browsing/restarts."""
from pathlib import Path

from patchlib.roomid import create_room_id
from patchlib.webview_controller import WebviewController


def _room_payload(room):
    return {'room':room, 'model':'org/model', 'revision':'main',
            'task':'causal-lm',
            'sources':[{'repo':'org/dataset','revision':'main','config':None,
                        'split':'train','columns':{'text':'text'},'weight':1.0}]}


def test_last_training_room_survives_later_selections_and_restart(tmp_path, monkeypatch):
    first=WebviewController(tmp_path)
    trained, browsed = create_room_id(),create_room_id()
    first.save(_room_payload(trained))
    first.save(_room_payload(browsed))
    monkeypatch.setattr(first.train,'start',lambda cmd,log: 998877)
    first.start({'room':trained,'ws':'ws://127.0.0.1:8080/ws',
                 'base':'','streaming_base':True,'optimizer':'adamw',
                 'reinit_every':20})
    assert first.settings()['last_training_room']==trained
    first.select_model({'room':browsed})
    assert first.settings()['last_room']==browsed
    assert first.settings()['last_training_room']==trained
    first.close()
    restarted=WebviewController(tmp_path)
    try:
        assert restarted.settings()['last_training_room']==trained
        assert restarted.settings()['last_room']==browsed
    finally:
        restarted.close()


def test_legacy_gui_uses_latest_actual_telemetry_not_last_browsed(tmp_path):
    ctl=WebviewController(tmp_path)
    older,newer,untrained = (create_room_id() for _ in range(3))
    for room in (older,newer,untrained):
        ctl.save(_room_payload(room))
    history=tmp_path/'.kcia-gui'/'telemetry'
    history.mkdir(parents=True)
    a=history/f'history-{older}-peer-1.jsonl'
    b=history/f'history-{newer}-peer-2.jsonl'
    a.write_text('{"loss":1.0}\n')
    b.write_text('{"loss":0.7}\n')
    import os
    os.utime(a,(1000,1000));os.utime(b,(2000,2000))
    ctl.select_model({'room':untrained})
    assert ctl.settings()['last_training_room']==newer
    ctl.close()


def test_missing_trained_room_falls_back_without_creating_model(tmp_path):
    ctl=WebviewController(tmp_path)
    old=create_room_id()
    ctl.save(_room_payload(old))
    ctl._remember_training_room(old)
    manifest=ctl._room_path(old)
    manifest.unlink()
    assert ctl.settings()['last_training_room'] is None
    assert ctl.local_models()['models']==[]
    ctl.close()


def test_preferred_training_room_is_discovered_before_directory_limit(tmp_path):
    ctl=WebviewController(tmp_path)
    trained=create_room_id()
    ctl.save(_room_payload(trained))
    ctl._remember_training_room(trained)
    # Set up many rooms to test preferential inclusion beyond the cap.
    base=tmp_path/'.kcia-gui'/'rooms'
    for n in range(225):
        folder=base/f'room{n:04d}'
        folder.mkdir(parents=True)
        (folder/'manifest.json').write_bytes(ctl._room_path(trained).read_bytes())
    rooms=ctl.local_models()['models']
    assert rooms[0]['room_id']==trained
    assert sum(x['room_id']==trained for x in rooms)==1
    assert len(rooms)<=201
    ctl.close()
