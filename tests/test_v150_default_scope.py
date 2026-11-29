"""v150 Architecture default: new GUI/CLI only; immutable old room layouts."""
from pathlib import Path

import pytest

from patchlib.architecture_targets import resolve_live_target_scope
from patchlib.core import PatchError
from patchlib.roomid import create_room_id
from patchlib.webview_controller import WebviewController


def test_default_new_cli_room_architecture():
    assert resolve_live_target_scope(None, {}, existing=False) == 'architecture'
    assert resolve_live_target_scope('auto', {}, existing=False) == 'auto'
    assert resolve_live_target_scope(None, room_only=False) == 'auto'


def test_join_old_manifest_keeps_legacy_auto():
    assert resolve_live_target_scope(None, {}, existing=True) == 'auto'
    assert resolve_live_target_scope(None, {'adapter': {'kind':'loha','rank':32,'wide_lora_rank':4}}, existing=True) == 'auto'
    assert resolve_live_target_scope(None, {'adapter': {'target_scope':'auto'}}, existing=True) == 'auto'
    with pytest.raises(PatchError, match='immutable room manifest'):
        resolve_live_target_scope('architecture', {'adapter': {'target_scope':'auto'}}, existing=True)


def test_join_new_manifest_keeps_architecture():
    manifest={'adapter': {'target_scope':'architecture'}}
    assert resolve_live_target_scope(None, manifest, existing=True) == 'architecture'
    with pytest.raises(PatchError, match='immutable room manifest'):
        resolve_live_target_scope('auto', manifest, existing=True)


def test_gui_backend_default_without_scope(tmp_path):
    controller=WebviewController(tmp_path)
    preset=controller.settings()
    payload={'room':create_room_id(), 'model':'sample/tiny-gpt', 'revision':'e'*40,
             'task':'causal-lm', 'initialization':'pretrained',
             'creation_mode':'weights', 'sources':preset['sources'], 'seed':42,
             'adapter_kind':'loha'}
    saved=controller.save(payload)
    assert saved['manifest']['adapter']['target_scope']=='architecture'


def test_legacy_room_and_new_draft_js_state():
    source=(Path(__file__).resolve().parents[1]/'web/desktop_webview.js').read_text()
    html=(Path(__file__).resolve().parents[1]/'web/desktop_webview.html').read_text()
    assert "$('adapterScope').value=v.adapter?.target_scope||'auto'" in source
    assert "$('adapterScope').value='architecture';" in source
    assert '<option value="architecture" selected>' in html
