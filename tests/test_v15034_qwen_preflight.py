"""Regression: Qwen's data must fail before any expensive model bootstrap."""
from types import SimpleNamespace
import pytest

from patchlib.hf_preflight_v15034 import check_pt_sources, check_free_disk
from patchlib.room_manifest import make_hf_manifest
from patchlib.roomid import create_room_id
from patchlib.webview_controller import WebviewController


def src(split='train', config=None):
    return {'repo': 'org/qwen-data', 'revision': 'main', 'config': config,
            'split': split, 'columns': {'text': 'text'}, 'weight': 1.0}


class Hub:
    def __init__(self, variants):
        self.variants = variants
        self.calls = []

    def list_dataset_parquet_files(self, repo, revision):
        self.calls.append((repo, revision))
        return [SimpleNamespace(config=c, split=s) for c, s in self.variants]


def test_bad_train_split_is_caught_with_available_splits():
    hub = Hub([('default', f'train_{i:02d}') for i in range(1, 11)])
    result = check_pt_sources([src()], api=hub)
    assert not result['ok']
    assert 'train_01' in str(result['errors'])
    assert "'train'" in str(result['errors'])
    assert check_pt_sources([src('train_01')], api=hub)['ok']


def test_config_ambiguity_is_not_silently_guessed():
    hub = Hub([('a', 'train'), ('b', 'train')])
    assert 'Config' in str(check_pt_sources([src()], api=hub)['errors'])
    assert check_pt_sources([src(config='a')], api=hub)['ok']
    assert 'b' in str(check_pt_sources([src(config='missing')], api=hub)['errors'])


def test_hub_failure_is_actionable_and_no_metadata_is_warning():
    class Failed:
        def list_dataset_parquet_files(self, repo, revision):
            raise ConnectionError('Hub unavailable')
    assert 'Hub unavailable' in str(check_pt_sources([src()], api=Failed())['errors'])
    result = check_pt_sources([src()], api=Hub([]))
    assert result['ok'] and result['warnings']


def test_disk_pressure_is_detected_before_loading_weights(tmp_path):
    low = check_free_disk(tmp_path, usage=SimpleNamespace(free=304*1024*1024))
    assert not low['ok'] and '304' not in str(low['errors'])  # GiB, not misleading MiB
    warn = check_free_disk(tmp_path, usage=SimpleNamespace(free=2*1024**3))
    assert warn['ok'] and warn['warnings']
    good = check_free_disk(tmp_path, usage=SimpleNamespace(free=8*1024**3))
    assert good['ok'] and not good['warnings']


def test_gui_preflight_rejects_invalid_split_without_starting_worker(tmp_path, monkeypatch):
    controller = WebviewController(tmp_path)
    room = create_room_id()
    controller.save({'room': room, 'model': 'Qwen/Qwen3.5-0.8B',
                     'revision': 'main', 'task': 'causal-lm', 'seed': 42,
                     'sources': [src()]})
    import patchlib.hf_preflight_v15034 as preflight
    monkeypatch.setattr(preflight, 'dataset_variants',
                        lambda *args, **kwargs: [{'config': 'default', 'split': 'train_01'}])
    monkeypatch.setattr(preflight, 'check_free_disk',
                        lambda *args, **kwargs: {'ok': True, 'errors': [],
                                                 'warnings': [], 'free_gib': 8.0})
    with pytest.raises(ValueError, match='train_01'):
        controller.preflight_training({'room': room})
    # No live model worker or mutable training sidecar was created.
    assert not controller.train.status()
    assert not list(tmp_path.rglob('*.gui.log'))
