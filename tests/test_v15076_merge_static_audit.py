"""Regression cases prepared during static audit; no runtime assumptions."""
from types import SimpleNamespace
from threading import RLock

import pytest
import torch

from patchlib.continual import ContinualElasticEngine, PreparedContinualUpdate
from patchlib.core import PatchError
from patchlib.elastic import ElasticEngine, EventInfo
from patchlib.factor_ledger_v62 import FactorLedgerSource, _factor_tile, LazyWeightError
from patchlib.paged_mutable_v61 import PagedMutableWeights


def _engine(cls, dtype=torch.float16):
    engine=object.__new__(cls)
    model=torch.nn.Module()
    model.layer=torch.nn.Module()
    original=torch.nn.Parameter(torch.full((2,2),65000.,dtype=dtype),requires_grad=False)
    model.layer.parametrizations=SimpleNamespace(weight=SimpleNamespace(original=original))
    spec=SimpleNamespace(shape=(2,2),dense=True)
    group=SimpleNamespace(shape=(2,2),aliases=['layer.weight'],overlay=SimpleNamespace(local=spec))
    engine.adapter=SimpleNamespace(lock=RLock(),model=model,groups=[group])
    engine.self_id='local'
    engine.applied=set()
    engine.block_elements=2
    return engine,original


def _update(value):
    delta=torch.full((2,2),value)
    return PreparedContinualUpdate([[delta]],[[torch.zeros_like(delta)]],[delta])


def test_single_merge_rejects_fp16_overflow_before_write():
    engine,base=_engine(ContinualElasticEngine)
    prior=base.detach().clone()
    with pytest.raises(PatchError,match='nonfinite'):
        engine._apply_checked(EventInfo('remote',1,'a'*64,1),_update(1000.))
    assert torch.equal(base,prior)
    assert not engine.applied


def test_bundle_rejects_fp16_overflow_before_write():
    engine,base=_engine(ContinualElasticEngine)
    prior=base.detach().clone()
    with pytest.raises(PatchError,match='nonfinite'):
        engine._apply_checked_many([(EventInfo('a',1,'a'*64,1),_update(500.)),
                                    (EventInfo('b',1,'b'*64,1),_update(500.))])
    assert torch.equal(base,prior)
    assert not engine.applied


def test_legacy_merge_rejects_storage_overflow():
    engine,base=_engine(ElasticEngine)
    prior=base.detach().clone()
    with pytest.raises(PatchError,match='nonfinite'):
        engine._apply_checked(EventInfo('remote',1,'a'*64,1),[[torch.full((2,2),1000.)]])
    assert torch.equal(base,prior)
    assert not engine.applied


def test_bundle_does_not_mutate_cached_deltas():
    engine,base=_engine(ContinualElasticEngine,torch.float32)
    prior=base.detach().clone()
    a,b=_update(2.),_update(3.)
    engine._apply_checked_many([(EventInfo('a',1,'a'*64,1),a),
                                (EventInfo('b',1,'b'*64,1),b)])
    assert torch.equal(base,prior+5)
    assert torch.equal(a.deltas[0],torch.full((2,2),2.))
    assert torch.equal(b.deltas[0],torch.full((2,2),3.))


def test_factor_tile_uses_fp32_before_matmul():
    spec=SimpleNamespace(dense=False,kind='lora',alpha=1.)
    factors=[torch.full((2,1),300.,dtype=torch.float16) for _ in range(2)]
    result=_factor_tile(spec,factors,slice(None),slice(None))
    assert result.dtype==torch.float32
    assert torch.equal(result,torch.full((2,2),90000.))


def test_virtual_tile_rejects_storage_overflow():
    spec=SimpleNamespace(dense=False,kind='lora',alpha=1.)
    source=FactorLedgerSource(torch.full((2,2),65000.,dtype=torch.float16),spec)
    source.append([torch.full((2,1),100.) for _ in range(2)],
                  [torch.zeros((2,1)) for _ in range(2)])
    with pytest.raises(LazyWeightError,match='nonfinite'):
        source.tile(slice(None),slice(None))
    assert source.poisoned


def test_paged_fallback_accepts_scalar():
    manager=object.__new__(PagedMutableWeights)
    manager.stores={}
    manager._healthy=lambda:None
    original=torch.tensor(2.)
    group=SimpleNamespace(canonical='scalar',shape=())
    assert manager.destination(group,0,1,original) is original
