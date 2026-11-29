"""Regression: new KCIA GUI workers train during snapshot transfer by default."""
from __future__ import annotations

from pathlib import Path

from patchlib.webview_controller import WebviewController
from patchlib.webview_gui import compose_html
from patchlib.roomid import create_room_id
from patchlib.network_defaults import WAN_SIGNALING_URL
from patchlib.gui import DesktopController

ROOT = Path(__file__).resolve().parents[1]


def test_fresh_gui_default_keeps_training_during_snapshot(tmp_path):
    controller = WebviewController(tmp_path)
    assert controller.training_preferences()['snapshot_priority'] == 'training'
    assert controller.settings()['snapshot_priority'] == 'training'
    html = compose_html()
    assert '<option value="training" selected data-t="continueTraining">' in html
    js = (ROOT / 'web/desktop_webview.js').read_text(encoding='utf8')
    assert "$('trainSnapshotPriority').value=settings.snapshot_priority||'training'" in js
    assert "snapshot_priority:get('trainSnapshotPriority')" in js


def test_corrupt_preferences_fall_back_to_continue_training(tmp_path):
    file = tmp_path / '.kcia-gui' / 'training-preferences.json'
    file.parent.mkdir(parents=True)
    file.write_text('invalid json', encoding='utf8')
    assert WebviewController(tmp_path).settings()['snapshot_priority'] == 'training'


def test_explicit_saved_pause_remains_available(tmp_path):
    controller = WebviewController(tmp_path)
    preferences = {
        'publish_mode': 'wan', 'local_steps': 32,
        'snapshot_priority': 'snapshot', 'turn_transport': 'auto',
        'relay_only': False,
    }
    controller.configure_training_preferences(preferences)
    assert WebviewController(tmp_path).settings()['snapshot_priority'] == 'snapshot'


def test_new_gui_default_reaches_worker_argument(tmp_path, monkeypatch):
    controller = WebviewController(tmp_path)
    room = create_room_id()
    controller.save({
        'room': room, 'model': 'sshleifer/tiny-gpt2',
        'revision': 'main', 'task': 'causal-lm', 'seed': 42,
        'initialization': 'pretrained',
        'sources': [{'repo': 'roneneldan/TinyStories', 'revision': 'main',
                     'config': None, 'split': 'train',
                     'columns': {'text': 'text'}, 'weight': 1.0}],
    })
    captures = []
    monkeypatch.setattr(controller.train, 'start',
                        lambda cmd, logfile: captures.append(list(cmd)) or 9876)
    settings = controller.settings()
    opts = {'room': room, 'ws': WAN_SIGNALING_URL, 'kind': 'loha',
            'rank': 16, 'local_steps': 32, 'shard_mb': 1,
            'snapshot_priority': settings['snapshot_priority']}
    result = controller.start(opts)
    assert result['pid'] == 9876
    argv = captures[0]
    assert argv[argv.index('--snapshot-priority') + 1] == 'training'


def test_snapshot_freeze_is_explicit_opt_in():
    text = (ROOT / 'patchlib/elasticnet.py').read_text(encoding='utf8')
    assert "os.environ.get('KCIA_SNAPSHOT_PRIORITY','0') == '1'" in text
