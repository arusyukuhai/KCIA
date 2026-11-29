"""Disk reserve and zero-event cache safety, plus honest slow-step status."""
import time

from patchlib.disk_budget_v15043 import GUI_MIN_FREE_MIB, can_skip_empty_founder_resume
from patchlib.training_health_v15041 import classify_training
from patchlib.gui import DesktopController
from patchlib.roomid import create_room_id


def _samples(now, duration=65):
    return [{'steps':2,'state':'training','wall_time_epoch':now-i}
            for i in reversed(range(0,duration+1,5))]


def test_large_model_step_does_not_report_a_false_stall():
    now=time.time()
    result=classify_training(running=True,now=now,samples=_samples(now),
                            logs='DATA WAIT stage=model-step seconds=60 network_stream=False')
    assert result['state']=='computing'
    assert not result['alert']
    assert 'モデル' in result['label']


def test_hub_wait_is_not_a_dead_worker():
    now=time.time()
    result=classify_training(running=True,now=now,samples=_samples(now),
                            logs='DATA WAIT stage=data-fetch seconds=65 network_stream=True')
    assert result['state']=='data-fetch'
    assert not result['alert']


def test_no_progress_is_flagged_after_three_minutes():
    now=time.time()
    result=classify_training(running=True,now=now,samples=_samples(now,185))
    assert result['state']=='no-progress'
    assert result['alert']


def test_disk_hold_tells_user_free_and_required_mib():
    now=time.time()
    result=classify_training(running=True,now=now,
        samples=[{'steps':0,'state':'disk-pressure','wall_time_epoch':now}],
        logs='KCIA DISK PRESSURE HOLD: reserve free=480 MiB, required=512 MiB')
    assert result['state']=='disk-pressure'
    assert '480 MiB' in result['reason']
    assert '512 MiB' in result['reason']


def test_zero_event_fast_resume_skipped_only_for_verified_local_founder():
    cursor={'count':0,'rowid':0,'used':0}
    assert can_skip_empty_founder_resume(cursor,None,True)
    assert not can_skip_empty_founder_resume(cursor,None,False)
    assert not can_skip_empty_founder_resume(cursor,{'count':0},True)
    for data in ({'count':1,'rowid':1,'used':100},
                 {'count':0,'rowid':0,'used':10},
                 {'count':0,'rowid':1,'used':0},None):
        assert not can_skip_empty_founder_resume(data,None,True)


def test_gui_signed_write_reserve_matches_start_preflight(tmp_path):
    model='org/model'
    manager=DesktopController()
    manifest=manager.create_manifest(model,'main','causal-lm',[
        {'repo':'org/data','revision':'main','config':None,'split':'train',
         'columns':{'text':'text'},'weight':1.0}])
    path=manager.save_manifest(tmp_path/'manifest.json',manifest)
    base=tmp_path/'base.fstate';base.touch()
    argv=manager.build_command(room=create_room_id(),model=model,revision='main',
        base=base,manifest=path,ws='wss://localhost/ws',task='causal-lm',
        kind='loha',rank=32,journal=tmp_path/'journal.sqlite3')
    assert argv[argv.index('--min-free-disk-mib')+1]==str(GUI_MIN_FREE_MIB)
    from patchlib.hf_preflight_v15034 import check_free_disk
    class Usage:
        free=700*1024**2
    result=check_free_disk(tmp_path,min_free_gib=GUI_MIN_FREE_MIB/1024,
                           recommended_gib=4,usage=Usage())
    assert result['ok'] and result['warnings']
