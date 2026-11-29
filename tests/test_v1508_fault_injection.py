"""Non-happy-path regression: cross-process creation, old status races, large directories.

No WAN or Hub access is required; checks never alter an existing user profile.
"""
import concurrent.futures
import json
import os
import shutil
import time
from pathlib import Path

import pytest

from patchlib.roomid import create_room_id
from patchlib.webview_controller import WebviewController
from patchlib.room_manifest import room_creation_identity, load_manifest, manifest_digest


def payload(room, *, reinit=20, scope='auto'):
    return {'room': room, 'model':'example/TinyModel','revision':'main',
        'task':'causal-lm', 'seed':42,'initialization':'pretrained',
        'creation_mode':'weights', 'sources':[{'repo':'example/Dataset','revision':'main',
           'config':None,'split':'train','columns':{'text':'text'},'weight':1.0}],
        'adapter_kind':'loha','adapter_scope':scope,'reinit_every':reinit,
        'prevent_duplicate':True}


def test_policy_drift_cannot_silently_clone_the_same_model(tmp_path):
    ctl=WebviewController(tmp_path)
    a,b=create_room_id(),create_room_id()
    first=ctl.save(payload(a))
    with pytest.raises(ValueError,match=a):
        ctl.save(payload(b,reinit=40,scope='architecture'))
    assert not ctl._room_path(b).exists()
    assert ctl._room_path(a).is_file()
    independently=payload(b,reinit=40,scope='architecture')
    independently['allow_duplicate']=True
    saved=ctl.save(independently)
    assert saved['room']==b
    assert room_creation_identity(load_manifest(ctl._room_path(a)))==room_creation_identity(load_manifest(ctl._room_path(b)))
    # Actual cryptographic room manifests must remain distinct: independent
    # runs have different owner identities and optimizer/adapter parameters.
    assert manifest_digest(load_manifest(ctl._room_path(a)))!=manifest_digest(load_manifest(ctl._room_path(b)))
    assert first['sha256']==manifest_digest(load_manifest(ctl._room_path(a)))


def test_distinct_data_sources_are_not_rejected_as_duplicates(tmp_path):
    ctl=WebviewController(tmp_path)
    a,b=create_room_id(),create_room_id()
    ctl.save(payload(a))
    changed=payload(b)
    changed['sources'][0]['split']='validation'
    assert ctl.save(changed)['room']==b


def test_cross_gui_16_writes_cannot_fork_even_with_different_cadence(tmp_path):
    ids=[create_room_id() for _ in range(16)]
    def attempt(x):
        controller=WebviewController(tmp_path)
        data=payload(x[1],reinit=20+x[0],scope='auto' if x[0]%2 else 'architecture')
        try:
            controller.save(data)
            return ('created',x[1])
        except ValueError as exc:
            assert 'Identical model already saved' in str(exc)
            return ('blocked',x[1])
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        status=list(pool.map(attempt,enumerate(ids)))
    assert sum(kind=='created' for kind,_ in status)==1
    assert len(WebviewController(tmp_path).local_models()['models'])==1


def test_create_without_room_id_rejected_for_gui_safety(tmp_path):
    ctl=WebviewController(tmp_path)
    d=payload(create_room_id())
    d.pop('room')
    with pytest.raises(ValueError,match='explicit room ID'):
        ctl.save(d)
    assert ctl.local_models()['models']==[]


def test_missing_snapshot_completion_status_is_not_raced_away(tmp_path,monkeypatch):
    ctl=WebviewController(tmp_path)
    path=tmp_path/'eval.request'
    ctl._snapshot_request_file=path
    status=path.with_suffix('.status.json')
    status.write_text(json.dumps({'state':'complete','old':True}))
    real_open=os.open
    called=[]
    def concurrent_worker_open(file,flags,*args,**kwargs):
        fd=real_open(file,flags,*args,**kwargs)
        if Path(file)==path:
            # Simulate an extremely fast worker writing completion right after
            # the request file became visible, before GUI code resumes.
            status.write_text(json.dumps({'state':'complete','new':True}))
            called.append(True)
        return fd
    monkeypatch.setattr('patchlib.webview_controller.os.open', concurrent_worker_open)
    result=ctl._queue_eval_snapshot()
    assert result['requested']
    assert called
    assert path.read_bytes()==b'eval\n'
    assert json.loads(status.read_text())=={'state':'complete','new':True}


def test_large_catalog_surfaces_newest_and_last_training(tmp_path):
    ctl=WebviewController(tmp_path)
    room=create_room_id()
    ctl.save(payload(room))
    original=ctl._room_path(room)
    base=original.parent.parent
    for n in range(220):
        copy=base/create_room_id()/'manifest.json'
        copy.parent.mkdir(parents=True)
        shutil.copyfile(original,copy)
        os.utime(copy,ns=(1_700_000_000_000_000_000+n*1000,1_700_000_000_000_000_000+n*1000))
    newroom=create_room_id()
    newpath=base/newroom/'manifest.json'
    newpath.parent.mkdir(parents=True)
    shutil.copyfile(original,newpath)
    os.utime(newpath,None)
    listed=ctl.local_models()['models']
    assert any(item['room_id']==newroom for item in listed)
    assert len(listed)<=201


def test_duplicate_report_only_reads_and_includes_owner_variation(tmp_path):
    from scripts.report_duplicate_model_rooms import duplicate_groups
    ctl=WebviewController(tmp_path)
    a,b=create_room_id(),create_room_id()
    ctl.save(payload(a))
    d=payload(b,reinit=100)
    d['allow_duplicate']=True
    ctl.save(d)
    before_a=ctl._room_path(a).read_bytes()
    before_b=ctl._room_path(b).read_bytes()
    groups=duplicate_groups(tmp_path)
    assert len(groups)==1
    assert {x['room_id'] for x in groups[0]['rooms']}=={a,b}
    assert ctl._room_path(a).read_bytes()==before_a
    assert ctl._room_path(b).read_bytes()==before_b
