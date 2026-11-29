"""Static-audit regressions; intentionally not executed in release packaging."""
import hashlib
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from patchlib.continual import ContinualElasticEngine, PreparedContinualUpdate
from patchlib.core import UniversalAdapter, PatchError, _canonical_json
from patchlib.elastic import EventInfo, EventJournal
from patchlib.factor_ledger_v62 import FactorLedgerSource, _factor_tile
from patchlib.relora import reset_committed_factors
from patchlib.scalable_sync_v15020 import apply_training_mask
from patchlib.snapshot_live import snapshot_inventory
from test_continual_elastic import make_engine


def _engine(tmp_path, peer, model, rank=4, physical=None):
    a=UniversalAdapter(model,'numeric','base',rank=rank,local_rank=physical,target_scope='linear')
    genesis='a'*64
    j=EventJournal(tmp_path/(peer+'.db'),genesis,min_free_mib=0)
    return ContinualElasticEngine(a,peer,genesis,j,unsafe=True,reinit_every=0)


def test_aggregate_rounds_each_event_like_sequential_replay(tmp_path):
    m=nn.Sequential(nn.Linear(8,8,bias=False)).half()
    with torch.no_grad():m[0].weight.fill_(1024)
    a=_engine(tmp_path,'a',deepcopy(m)); b=_engine(tmp_path,'b',deepcopy(m))
    try:
        # 0.375 is smaller than half of one FP16 ULP at 1024, but two
        # additions combined would round up. The actual event boundary matters.
        parts=[torch.ones(1)]
        update=PreparedContinualUpdate([parts],[parts],[torch.full((8,8),.375)])
        events=[(EventInfo(p,1,'b'*64,1),update) for p in ('c','d')]
        a._apply_checked_many(events)
        for event in events:b._apply_checked(*event)
        torch.testing.assert_close(a.adapter.model[0].parametrizations.weight.original,
                                   b.adapter.model[0].parametrizations.weight.original,rtol=0,atol=0)
    finally:a.journal.close();b.journal.close()


def test_weighted_ledger_stores_original_factors(tmp_path):
    spec=SimpleNamespace(dense=False,kind='loha',alpha=4.,rank=4,shape=(8,8))
    gen=torch.Generator().manual_seed(123)
    now=[torch.randn(8,4,generator=gen) for _ in range(4)]
    old=[t+.001 for t in now]
    base=torch.zeros(8,8)
    src=FactorLedgerSource(base,spec)
    src.append(now,old,.37)
    rs=cs=slice(0,8)
    expected=(_factor_tile(spec,now,rs,cs)-_factor_tile(spec,old,rs,cs))*.37
    torch.testing.assert_close(src[rs,cs],expected,rtol=0,atol=0)
    torch.testing.assert_close(src.snapshot()[rs,cs],expected,rtol=0,atol=0)
    assert src.stats()['factor_bytes']==8*8*4*4


def test_own_rank_mismatch_rejected_before_journaling(tmp_path):
    m=nn.Sequential(nn.Linear(8,8,bias=False))
    sender=_engine(tmp_path,'sender',deepcopy(m),physical=2)
    receiver=_engine(tmp_path,'receiver',deepcopy(m),physical=4)
    try:
        wire=sender._make_wire(1,1)
        # A remote event may use rank 2, but it cannot restore this peer's rank-4 Parameters.
        receiver._check(wire)
        receiver.self_id='sender'
        with pytest.raises(PatchError,match='pinned physical rank'):receiver.ingest(wire)
        assert receiver.journal.count()==0
    finally:sender.journal.close();receiver.journal.close()


def test_wide_lora_rank_can_exceed_room_loha_rank():
    from patchlib.core import decode_patch
    model=nn.Sequential(nn.Embedding(32,8),nn.Linear(8,8,bias=False))
    adapter=UniversalAdapter(model,'numeric','base',rank=2,wide_lora_rank=4,target_scope='auto')
    assert any(g.overlay.local.kind=='lora' and g.overlay.local.rank==4 for g in adapter.groups)
    meta,weights=decode_patch(adapter.export('sender',1))
    adapter._validate(meta,weights)


def test_sparse_mask_clears_excluded_grad_and_seal_refuses_hidden_delta(tmp_path):
    e=make_engine(tmp_path,'sender')
    try:
        excluded=e.adapter.groups[1].overlay.local.parts[0]
        excluded.grad=torch.ones_like(excluded)
        apply_training_mask(e.adapter,(0,))
        assert excluded.grad is None
        with torch.no_grad():excluded.add_(1)
        with pytest.raises(PatchError,match='excludes uncommitted'):e._make_wire(1,1,selected_targets=(0,))
        assert e.journal.count()==0
    finally:e.journal.close()


def test_snapshot_digest_binds_nonunit_weights_and_preserves_unit_digest(tmp_path):
    a=EventJournal(tmp_path/'a.db','a'*64,min_free_mib=0)
    b=EventJournal(tmp_path/'b.db','a'*64,min_free_mib=0)
    try:
        peer='p'+'1'*32
        a.append(peer,1,b'event',1.0); b.append(peer,1,b'event',.5)
        h=hashlib.sha256(_canonical_json([peer,1,hashlib.sha256(b'event').hexdigest()])+b'\n').hexdigest()
        assert snapshot_inventory(a)[0]==h
        assert snapshot_inventory(b)[0]!=h
        b.append(peer,2,b'later',.25)
        assert snapshot_inventory(b,{peer:1})[0]!=h
    finally:a.close();b.close()


def test_relora_uses_cpu_rng_only(tmp_path,monkeypatch):
    e=make_engine(tmp_path,'sender')
    try:
        state=torch.get_rng_state().clone()
        def forbidden(*args,**kwargs):raise AssertionError('global RNG seed must not be changed')
        monkeypatch.setattr(torch,'manual_seed',forbidden)
        reset_committed_factors(e.adapter,seed=42)
        assert torch.equal(torch.get_rng_state(),state)
    finally:e.journal.close()
