"""Static audit regressions; execute during the consolidated validation pass."""
import pytest
import torch
from torch.nn import functional as F
from patchlib.core import FactorDelta, FrozenDelta
from patchlib.layer_offload import _embedding_residual, _factor_linear
from patchlib.factor_ledger_v62 import _factor_tile, FactorLedgerSource


@pytest.mark.parametrize('tokens', [3, 256])
@pytest.mark.parametrize('padding', [None, -1])
def test_embedding_factor_paths_match_dense(tokens, padding):
    torch.manual_seed(94)
    spec = FactorDelta((32, 64), 'loha', 8, 4)
    with torch.no_grad():
        for part in spec.parts:
            part.normal_(std=.1)
    ids = torch.arange(tokens) % 32
    ids[0] = 31
    expected = F.embedding(ids, spec.delta(), padding_idx=padding)
    actual = spec.embedding_update(ids, padding_idx=padding)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-4)
    grad = torch.randn_like(actual)
    a = torch.autograd.grad(actual, tuple(spec.parts), grad)
    b = torch.autograd.grad(expected, tuple(spec.parts), grad)
    for ga, gb in zip(a, b):
        torch.testing.assert_close(ga, gb, atol=1e-5, rtol=1e-4)


def test_disk_dense_frozen_embedding():
    spec = FactorDelta((3, 8), 'loha', 4, 4)
    frozen = FrozenDelta(spec, [torch.randn(3, 8)])
    ids = torch.tensor([2, 0, 2])
    torch.testing.assert_close(_embedding_residual(ids, frozen), frozen.part0[ids])
    with pytest.raises((IndexError, RuntimeError)):
        _embedding_residual(torch.tensor([-1]), frozen)


def test_disk_frozen_linear_reuses_and_invalidates_cache(monkeypatch):
    monkeypatch.setenv('KCIA_REMOTE_FACTOR_CACHE_MIB', '32')
    spec = FactorDelta((16, 24), 'loha', 4, 4)
    frozen = FrozenDelta(spec, [torch.randn_like(p) * .1 for p in spec.parts])
    x = torch.randn(2, 24)
    _factor_linear(x, frozen)
    cached = frozen._expanded_left
    assert cached is not None
    _factor_linear(x, frozen)
    assert frozen._expanded_left is cached
    frozen.part0.add_(.1)
    torch.testing.assert_close(_factor_linear(x, frozen), F.linear(x, frozen.delta()), atol=1e-6, rtol=1e-4)
    assert frozen._expanded_left is not cached


@pytest.mark.parametrize('kind', ['lora', 'loha'])
def test_tile_inplace_does_not_mutate_factors(kind):
    spec = FactorDelta((12, 16), kind, 4, 2)
    parts = [torch.randn_like(p) for p in spec.parts]
    saved = [p.clone() for p in parts]
    a, b = parts[:2]
    expected = a[2:7] @ b[3:9].T
    if kind == 'loha':
        expected = expected * (parts[2][2:7] @ parts[3][3:9].T)
    expected = expected * .5
    torch.testing.assert_close(_factor_tile(spec, parts, slice(2,7), slice(3,9)), expected, rtol=0, atol=0)
    for p, ref in zip(parts, saved):
        torch.testing.assert_close(p, ref, rtol=0, atol=0)


def test_empty_gather_checks_ledger_health():
    spec = FactorDelta((12, 16), 'loha', 4, 4)
    source = FactorLedgerSource(torch.zeros(12,16), spec)
    source.poisoned = True
    with pytest.raises(RuntimeError, match='poisoned'):
        source.gather_rows(torch.empty(0, dtype=torch.long))
