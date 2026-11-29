"""v150.2 long-running default and old preference migration regressions."""
import json
from pathlib import Path
from types import SimpleNamespace

from patchlib.participant_resources import ResourceGuard, ResourcePolicy
from patchlib.webview_controller import WebviewController


class FakeProc:
    def memory_info(self):
        return SimpleNamespace(rss=1024)


class FakeTorch:
    def set_num_threads(self, n):
        self.threads=n


def test_training_hours_never_auto_stop_even_with_old_cap():
    for legacy_minutes in (0, 180, 90, .5):
        guard=ResourceGuard(ResourcePolicy(max_training_minutes=legacy_minutes),
                            process=FakeProc(),
                            memory=lambda:SimpleNamespace(total=10**9,available=10**9))
        guard.configure(device='cpu',torch_module=FakeTorch())
        guard.observe_step(48*3600)  # >2 days of actual local compute
        guard.check()
        assert guard.training_seconds==48*3600


def test_previous_gui_saved_time_limit_is_migrated_in_memory(tmp_path):
    ctrl=WebviewController(tmp_path)
    previous={'publish_mode':'wan','local_steps':32,'snapshot_priority':'training',
              'turn_transport':'auto','relay_only':False,
              'resource_train_minutes':180}
    path=tmp_path/'.kcia-gui'/'training-preferences.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'version':1,'preferences':previous}),encoding='utf-8')
    assert ctrl.training_preferences()['resource_train_minutes']==0
    assert ctrl.settings()['resource_train_minutes']==0
    assert json.loads(path.read_text())['preferences']['resource_train_minutes']==180 # no mutation
    updated=ctrl.configure_training_preferences(previous)
    assert updated['resource_train_minutes']==0
    assert json.loads(path.read_text())['preferences']['resource_train_minutes']==0


def test_frontend_cannot_reenable_time_cutoff():
    root=Path(__file__).resolve().parents[1]
    js=(root/'web/desktop_webview.js').read_text()
    html=(root/'web/desktop_webview.html').read_text()
    assert 'resource_train_minutes:Number(get(' not in js
    assert 'resource_train_minutes:0' in js
    assert 'Training duration · unlimited' in html
    assert 'id="trainResourceTrainMinutes" min="0" max="0" step="1" value="0" disabled' in html
