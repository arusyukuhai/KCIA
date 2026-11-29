"""v149: GPT-2 Conv1D factorized training and bounded immutable remote cache."""
from __future__ import annotations

import gc
from concurrent.futures import ThreadPoolExecutor
import os

import pytest
import torch
from torch import nn

from patchlib import core
from patchlib.core import FactorDelta, FrozenDelta, UniversalAdapter


# Mirrors the public HF transformers.pytorch_utils.Conv1D contract without
# downloading models or requiring an optional package during CI.
class Conv1D(nn.Module):
    def __init__(self, output_dim, input_dim):
        super().__init__()
        self.nf = output_dim
        self.weight = nn.Parameter(torch.randn(input_dim, output_dim)*.03)
        self.bias = nn.Parameter(torch.randn(output_dim)*.01)

    def forward(self, x):
        size_out = x.size()[:-1] + (self.nf,)
        return torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight).view(size_out)


Conv1D.__module__ = 'transformers.pytorch_utils'


@pytest.mark.parametrize('kind, rank', [('loha', 2), ('loha', 4), ('lora', 3)])
@pytest.mark.parametrize('tokens', [2, 6])
@pytest.mark.parametrize('remote_anchor', [False, True])
def test_conv1d_fast_path_matches_dense_forward_and_gradient(monkeypatch, kind, rank, tokens, remote_anchor):
    torch.manual_seed(100+rank)
    model = nn.Sequential(Conv1D(96, 128))
    adapter = UniversalAdapter(model, 'gpt2/tiny', 'fixed', kind=kind, rank=rank, target_scope='linear')
    overlay = adapter.groups[0].overlay
    assert model[0].forward.__func__ is core._fast_conv1d_forward
    with torch.no_grad():
        for p in overlay.local.parts:
            p.uniform_(-.05, .05)
    if remote_anchor:
        overlay.install('peer', [p.detach().clone()*.8 for p in overlay.local.parts])
        overlay.anchor = FrozenDelta(overlay.local, [p.detach().clone() for p in overlay.local.parts])
        with torch.no_grad():
            for p in overlay.local.parts:
                p.add_(.02)
    x = torch.randn(2, tokens, 128)

    def one(flag):
        monkeypatch.setenv('KCIA_FAST_FACTOR_LINEAR', flag)
        model.zero_grad(set_to_none=True)
        z = x.detach().clone().requires_grad_(True)
        out = model(z)
        loss = (out**2).mean()
        loss.backward()
        return out.detach(), z.grad.detach(), [p.grad.detach().clone() if p.grad is not None else None
                                               for p in overlay.local.parts]

    dense = one('0')
    quick = one('1')
    torch.testing.assert_close(quick[0], dense[0], rtol=5e-4, atol=3e-6)
    torch.testing.assert_close(quick[1], dense[1], rtol=7e-4, atol=3e-6)
    for fast, reference in zip(quick[2], dense[2]):
        if reference is not None:
            torch.testing.assert_close(fast, reference, rtol=.001, atol=3e-6)


def test_conv1d_fallback_half_and_merge(monkeypatch):
    model=nn.Sequential(Conv1D(48, 40))
    adapter=UniversalAdapter(model,'x','y',rank=2,target_scope='auto')
    assert model[0].forward.__func__ is core._fast_conv1d_forward
    # Large token count remains dense, and fp16 cannot be factorized.
    overlay = adapter.groups[0].overlay
    assert not overlay.fast_linear_eligible(torch.randn(900,40),
                                            model[0].parametrizations.weight.original,transposed=True)
    before=model(torch.randn(3,40))
    adapter.merge_into_base()
    assert 'forward' not in model[0].__dict__
    assert model(torch.randn(3,40)).shape == (3,48)


def test_frozen_factor_cache_reuses_immutable_materialization_and_does_not_serialize(monkeypatch):
    monkeypatch.setenv('KCIA_REMOTE_FACTOR_CACHE_MIB', '32')
    torch.manual_seed(85)
    spec=FactorDelta((256,192),'loha',4,4.)
    frozen=FrozenDelta(spec,[torch.randn_like(p)*.02 for p in spec.parts])
    x=torch.randn(5,192)
    original=core._loha_expanded
    calls=[]
    def measured(parts):
        calls.append(True)
        return original(parts)
    monkeypatch.setattr(core,'_loha_expanded',measured)
    target=nn.functional.linear(x,frozen.delta())
    outputs=[frozen.linear_update(x) for _ in range(5)]
    assert len(calls)==1
    for result in outputs:
        torch.testing.assert_close(result,target,rtol=2e-4,atol=1e-6)
    assert '_expanded_left' not in frozen.state_dict()
    assert '_expanded_right' not in frozen.state_dict()
    assert frozen._expanded_left is not None and frozen._expanded_right is not None


def test_frozen_factor_cache_can_be_disabled_and_global_budget_is_respected(monkeypatch):
    monkeypatch.setenv('KCIA_REMOTE_FACTOR_CACHE_MIB','0')
    spec=FactorDelta((128,128),'loha',4,4.)
    frozen=FrozenDelta(spec,[torch.randn_like(p) for p in spec.parts])
    for _ in range(3):
        result=frozen.linear_update(torch.randn(3,128))
        assert result.shape==(3,128)
    assert frozen._expanded_left is None
    # Restore a tiny global budget; a single module above this size is not cached.
    monkeypatch.setenv('KCIA_REMOTE_FACTOR_CACHE_MIB','0.001')
    frozen.linear_update(torch.randn(3,128))
    assert frozen._expanded_left is None


def test_frozen_factor_cache_concurrent_initialization(monkeypatch):
    monkeypatch.setenv('KCIA_REMOTE_FACTOR_CACHE_MIB', '32')
    spec=FactorDelta((128,128),'loha',4,4.)
    frozen=FrozenDelta(spec,[torch.randn_like(p)*.04 for p in spec.parts])
    x=torch.randn(4,128)
    with ThreadPoolExecutor(max_workers=4) as pool:
        outputs=list(pool.map(lambda _: frozen.linear_update(x),range(12)))
    for output in outputs[1:]:
        torch.testing.assert_close(output,outputs[0])
    assert frozen._expanded_left is not None


def test_remote_replacement_does_not_reuse_stale_factor_cache(monkeypatch):
    monkeypatch.setenv('KCIA_REMOTE_FACTOR_CACHE_MIB','32')
    torch.manual_seed(149)
    model=nn.Sequential(Conv1D(64,96))
    adapter=UniversalAdapter(model,'bench','fixed',kind='loha',rank=3,target_scope='linear')
    overlay=adapter.groups[0].overlay
    first=[p.detach().clone()*0.1 for p in overlay.local.parts]
    second=[torch.randn_like(p)*0.1 for p in overlay.local.parts]
    overlay.install('peer',first)
    x=torch.randn(2,96)
    fast_first=model(x)
    old=next(iter(overlay.remotes.values()))
    assert old._expanded_left is not None
    overlay.install('peer',second)
    new=next(iter(overlay.remotes.values()))
    assert new is not old and new._expanded_left is None
    with monkeypatch.context() as m:
        m.setenv('KCIA_FAST_FACTOR_LINEAR','0')
        expected=model(x)
    actual=model(x)
    torch.testing.assert_close(actual,expected,rtol=3e-4,atol=3e-6)
    assert not torch.allclose(actual,fast_first)


def test_cache_budget_released_when_frozen_module_is_deleted(monkeypatch):
    monkeypatch.setenv('KCIA_REMOTE_FACTOR_CACHE_MIB','32')
    gc.collect()
    before=core._FROZEN_CACHE_BYTES
    spec=FactorDelta((128,128),'loha',4,4.)
    frozen=FrozenDelta(spec,[torch.randn_like(p)*.01 for p in spec.parts])
    frozen.linear_update(torch.randn(2,128))
    assert core._FROZEN_CACHE_BYTES > before
    del frozen
    gc.collect()
    assert core._FROZEN_CACHE_BYTES == before
