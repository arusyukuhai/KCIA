"""Regression for v150.35: rank floor, WAN traffic, split picker, CSS reset."""
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
import torch
from torch import nn

from patchlib.local_rank_v116 import choose_physical_rank
from patchlib.wan_cadence_v138 import recommend_steps
from patchlib.webview_gui import compose_html

WEB = Path(__file__).resolve().parents[1] / 'web'


def args(tmp_path, *, rank=32, requested='auto'):
    return SimpleNamespace(rank=rank, kind='loha', model='org/model', model_id=None,
                           revision='fixed',target_scope='linear',wide_lora_rank=4,
                           local_loha_rank=requested, journal=tmp_path/'journal.db')


def test_auto_never_goes_below_eight_even_when_memory_estimate_is_low(tmp_path):
    m=nn.Sequential(nn.Linear(64, 64, bias=False))
    low=SimpleNamespace(usable_bytes=1,device='mps')
    a=args(tmp_path)
    decision=choose_physical_rank(m,a,budget=low)
    assert decision['physical_rank']==decision['wire_rank']==decision['optimizer_rank']==8
    assert 'WARNING' in decision['reason']
    assert json.loads(Path(str(a.journal)+'.physical-rank.json').read_text())['physical_rank']==8
    high=SimpleNamespace(usable_bytes=1<<35, device='cuda')
    assert choose_physical_rank(m,a,budget=high)['physical_rank']==8


def test_explicit_small_rank_and_small_room_refused(tmp_path):
    m=nn.Sequential(nn.Linear(8, 8))
    with pytest.raises(ValueError,match='at least 8'):
        choose_physical_rank(m,args(tmp_path, requested='4'),budget=SimpleNamespace(usable_bytes=10**9))
    with pytest.raises(ValueError,match='signed room maximum'):
        choose_physical_rank(m,args(tmp_path, rank=4),budget=SimpleNamespace(usable_bytes=10**9))


def test_old_pinned_subrank_refused_without_modification(tmp_path):
    m=nn.Sequential(nn.Linear(8, 8))
    a=args(tmp_path)
    pin=Path(str(a.journal)+'.physical-rank.json')
    pin.write_text(json.dumps({'version':1,'kind':'loha','max_rank':32,'model':'org/model',
       'revision':'fixed','scope':'linear','wide_lora_rank':4,'physical_rank':1}))
    before=pin.read_bytes()
    with pytest.raises(ValueError,match='do not resize'):
        choose_physical_rank(m,a,budget=SimpleNamespace(usable_bytes=10**9,device='mps'))
    assert pin.read_bytes()==before


def test_rank_and_transmission_cost_do_not_reduce_cadence():
    from patchlib.core import UniversalAdapter
    def patch_size(rank):
        a=UniversalAdapter(nn.Sequential(nn.Linear(128,128,bias=False)),
             'org/model','fixed',kind='loha',rank=32,local_rank=rank,target_scope='linear')
        return a.counts()['patch']*2
    assert patch_size(8)>patch_size(1)
    lo=recommend_steps(parameters=900_000_000,observed_patch_bytes=patch_size(1),baseline=32)
    hi=recommend_steps(parameters=900_000_000,observed_patch_bytes=patch_size(8),baseline=32)
    assert hi>=lo
    assert recommend_steps(parameters=900_000_000,observed_patch_bytes=256<<20,baseline=32)>=256


def test_webview_selects_and_cross_platform_reset_are_local():
    html=(WEB/'desktop_webview.html').read_text()
    assert '<select id="newPtSplit"' in html
    assert '<select id="split"' in html
    assert 'list="newPtSplits"' not in html
    reset=(WEB/'ui-reset.css').read_text()
    assert 'appearance: none' in reset and 'box-sizing: border-box' in reset
    bundled=compose_html()
    assert reset.splitlines()[0] in bundled
    assert bundled.index('cross-platform baseline') < bundled.index('KCIA UI: locally bundled layout')
    assert '<link rel="stylesheet"' not in bundled
