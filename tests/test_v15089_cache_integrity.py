"""Static-audit regressions; run with the rest of the suite on validation day."""
import pytest
import torch
from torch import nn
from patchlib.core import FactorDelta, FrozenDelta, UniversalAdapter
from patchlib.state import export_state, apply_state, apply_effective_state
from patchlib.shards import (export_state_sharded, apply_sharded_state,
                            apply_sharded_effective_state)


def frozen_delta(monkeypatch):
    monkeypatch.setenv('KCIA_REMOTE_FACTOR_CACHE_MIB', '32')
    spec = FactorDelta((16, 24), 'loha', 4, 4.)
    return FrozenDelta(spec, [torch.ones_like(p) * .2 for p in spec.parts])


@pytest.mark.parametrize('replace', [False, True])
def test_anchor_refresh_invalidates_expansion(monkeypatch, replace):
    frozen = frozen_delta(monkeypatch)
    x = torch.ones(2, 24)
    before = frozen.linear_update(x)
    assert frozen._expanded_left is not None
    with torch.no_grad():
        if replace:
            frozen.part0 = torch.full_like(frozen.part0, .4)
        else:
            frozen.part0.fill_(.4)
    after = frozen.linear_update(x)
    torch.testing.assert_close(after, nn.functional.linear(x, frozen.delta()))
    assert not torch.allclose(before, after)


def test_eval_cache_is_safe_for_subsequent_backward(monkeypatch):
    frozen = frozen_delta(monkeypatch)
    with torch.inference_mode():
        frozen.linear_update(torch.ones(2, 24))
    assert not torch.is_inference(frozen._expanded_left)
    x = torch.ones(2, 24, requires_grad=True)
    frozen.linear_update(x).sum().backward()
    torch.testing.assert_close(x.grad, frozen.delta().sum(0).expand_as(x))


def test_dtype_conversion_discards_expansion(monkeypatch):
    frozen = frozen_delta(monkeypatch)
    frozen.linear_update(torch.ones(2, 24))
    frozen.double()
    assert frozen._expanded_left is None
    x = torch.ones(2, 24, dtype=torch.float64)
    torch.testing.assert_close(frozen.linear_update(x), nn.functional.linear(x, frozen.delta()))


def test_untracked_inference_factors_not_cached(monkeypatch):
    with torch.inference_mode():
        frozen = frozen_delta(monkeypatch)
        x = torch.ones(2, 24)
        frozen.linear_update(x)
        assert frozen._expanded_left is None
        frozen.part0.fill_(.4)
        torch.testing.assert_close(frozen.linear_update(x), nn.functional.linear(x, frozen.delta()))


@pytest.mark.parametrize('sharded', [False, True])
@pytest.mark.parametrize('adapted', [False, True])
def test_restore_invalidates_shared_cache_before_overwrite(tmp_path, sharded, adapted):
    source = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    target = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 8))
    with torch.no_grad():
        source[0].weight.fill_(1)
        target[0].weight.fill_(0)
    src_ad = dst_ad = None
    if adapted:
        src_ad = UniversalAdapter(source, 'm', 'r', kind='loha', rank=2)
        dst_ad = UniversalAdapter(target, 'm', 'r', kind='loha', rank=2)
    base = target[0].parametrizations.weight.original if adapted else target[0].weight
    class Cache:
        calls = 0
        def invalidate(self):
            assert not base.detach().count_nonzero().item()
            self.calls += 1
    cache = Cache()
    target[0]._kcia_disk_cache = target[1]._kcia_disk_cache = cache
    kw = dict(model_id='m', revision='r')
    if sharded:
        store, path = tmp_path/'store', tmp_path/'s.fmanifest'
        export_state_sharded(source, store, path, peer_id='peer', adapter=src_ad,
                             shard_bytes=64*1024, **kw)
        if adapted:
            apply_sharded_effective_state(target, dst_ad, path, store, **kw)
        else:
            apply_sharded_state(target, path, store, **kw)
    else:
        path = tmp_path/'s.fstate'
        export_state(source, path, peer_id='peer', adapter=src_ad, **kw)
        if adapted:
            apply_effective_state(target, dst_ad, path, **kw)
        else:
            apply_state(target, path, **kw)
    assert cache.calls == 1
    torch.testing.assert_close(base, torch.ones_like(base))
