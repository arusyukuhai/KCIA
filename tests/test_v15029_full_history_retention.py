"""All-time chart must not roll back when the bounded raw log rotates."""
from __future__ import annotations

import json
from pathlib import Path

from patchlib.live_telemetry import LocalTelemetry, history_samples, recent_samples, _archive_path
from patchlib.roomid import create_room_id
from patchlib.webview_controller import WebviewController


def writer(path: Path, start: int, stop: int, limit: int = 2200):
    t = LocalTelemetry(path, sample_seconds=0, append=True)
    t.MAX_LOG_BYTES = limit
    t.KEEP_LOG_BYTES = limit // 2
    for i in range(start, stop):
        assert t.record(steps=i-start, loss=8.0 if i == 3 else 3.0 - i/4000,
                        accuracy=0.95 if i == 17 else .55,
                        emitted=i//4, inbound_applied=0, inbox=0, channels=1,
                        force=True)
    t.close()


def test_full_range_survives_many_tail_rotations_and_restart(tmp_path):
    p=tmp_path/'history-room-peer-a.jsonl'
    writer(p,0,140)
    assert _archive_path(p).is_file()
    earlier=history_samples(p,window_seconds=0,max_points=1600)
    assert earlier[0]['steps']==0
    assert earlier[-1]['steps']==139
    assert max(x['loss'] for x in earlier if x.get('loss') is not None)==8.0
    writer(p,140,310)
    rows=history_samples(p,window_seconds=0,max_points=1600)
    assert rows[0]['steps']==0, 'oldest run must remain after subsequent rotations'
    assert rows[-1]['steps']==309
    assert any(x.get('loss')==8.0 for x in rows)
    assert any(x.get('accuracy')==.95 for x in rows)
    assert len(rows)==len({(x['elapsed_s'],x['steps']) for x in rows})
    assert p.stat().st_size <= 2200
    assert len(recent_samples(p,max_samples=30))>0


def test_archive_is_bounded_over_many_rotations(tmp_path):
    p=tmp_path/'train.jsonl'
    writer(p,0,850,limit=1600)
    rows=history_samples(p,window_seconds=0,max_points=300)
    assert rows[0]['steps']==0 and rows[-1]['steps']==849
    assert len(rows)<=300
    assert len(_archive_path(p).read_text().splitlines())<=4096
    # The identity of the unmodified signed journal is irrelevant to telemetry.
    assert not list(tmp_path.glob('*.sqlite3'))


def test_corrupt_archive_line_does_not_hide_live_chart(tmp_path):
    p=tmp_path/'train.jsonl'
    writer(p,0,40,limit=1600)
    with _archive_path(p).open('ab') as f:
        f.write(b'{bad data}\n')
    rows=history_samples(p,window_seconds=0,max_points=100)
    assert rows[-1]['steps']==39
    assert rows[0]['steps']==0


def test_room_history_combines_profiles_without_erasing_older(tmp_path):
    c=WebviewController(tmp_path)
    room=create_room_id()
    c.save({'room':room,'model':'example/tiny','revision':'main','task':'causal-lm',
            'seed':1,'sources':[{'repo':'example/dataset','revision':'main',
                                 'split':'train','config':None,
                                 'columns':{'text':'text'},'weight':1.0}]})
    root=tmp_path/'.kcia-gui'/'telemetry'
    root.mkdir(parents=True,exist_ok=True)
    a=root/f'history-{room}-peer-old.jsonl'
    b=root/f'history-{room}-peer-new.jsonl'
    writer(a,0,70,limit=1700)
    writer(b,0,50,limit=1700)
    # Simulate separate sessions several hours apart, without touching files
    # which are managed by a running writer.
    def restamp(path, seconds):
        for file in (path, _archive_path(path)):
            rows=[json.loads(x) for x in file.read_text().splitlines()]
            for row in rows:
                row['wall_time_epoch']+=seconds
            file.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    restamp(b,3600)
    data=c.training_history({'room':room,'window_seconds':0,'max_points':1600})
    assert data['history_sources']==2
    assert data['history_axis']=='elapsed'
    assert data['telemetry'][0]['loss'] in (8.,3.)
    assert data['telemetry'][-1]['elapsed_s']>3500
    assert data['telemetry'][-1]['steps']>3500
    assert all(a['steps']<=b['steps'] for a,b in zip(data['telemetry'],data['telemetry'][1:]))
    recent=c.training_history({'room':room,'window_seconds':300,'max_points':800})
    assert recent['telemetry']
    assert all(row['elapsed_s']<=300 for row in recent['telemetry'])


def test_single_profile_preserves_original_step_axis(tmp_path):
    c=WebviewController(tmp_path)
    room=create_room_id()
    c.save({'room':room,'model':'example/tiny','revision':'main','task':'causal-lm',
            'seed':1,'sources':[{'repo':'example/dataset','revision':'main',
                                 'split':'train','config':None,
                                 'columns':{'text':'text'},'weight':1.0}]})
    root=tmp_path/'.kcia-gui'/'telemetry';root.mkdir(parents=True)
    writer(root/f'history-{room}-peer-a.jsonl',0,50,limit=2000)
    data=c.training_history({'room':room,'window_seconds':0,'max_points':1600})
    assert data['history_sources']==1
    assert 'history_axis' not in data
    assert data['telemetry'][0]['steps']==0
    assert data['telemetry'][-1]['steps']==49
