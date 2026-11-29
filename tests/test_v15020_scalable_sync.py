"""Sparse continual LoHA, causal coefficients, durable deterministic replay."""
from __future__ import annotations
import asyncio
import hashlib
from copy import deepcopy

import pytest
import torch

from patchlib.core import UniversalAdapter, PatchError, decode_patch, encode_patch
from patchlib.continual import ContinualElasticEngine
from patchlib.elastic import EventJournal, pack_event, unpack_event
from patchlib.scalable_sync_v15020 import (partial_target_indices, apply_training_mask,
                                             staleness_weight)
from patchlib.large_event_budget_v15020 import event_limit_bytes
from test_livefed import Tiny


def make_engine(path, peer, model, half_life=0.0):
    adapter=UniversalAdapter(model,'stable-v20','sharded-base',kind='loha',rank=3)
    genesis=hashlib.sha256(b'v15020-test-genesis').hexdigest()
    j=EventJournal(path/f'{peer}.db',genesis,min_free_mib=0)
    return ContinualElasticEngine(adapter,peer,genesis,j,unsafe=True,reinit_every=0,
                                  staleness_half_life_events=half_life)


def base_weights(engine):
    with torch.no_grad():
        return [engine.adapter.model.get_submodule(g.aliases[0].rpartition('.')[0]).parametrizations[
                g.aliases[0].rpartition('.')[2]].original.detach().clone()
                for g in engine.adapter.groups]


def train_one(engine, *, lr=0.003):
    opt=torch.optim.AdamW(list(engine.adapter.trainable_parameters()),lr=lr)
    with engine.adapter.lock:
        loss=engine.adapter.model()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)


def test_selection_rotates_and_freezes_unused_factors(tmp_path):
    torch.manual_seed(133)
    engine=make_engine(tmp_path,'a',Tiny())
    n=len(engine.adapter.groups)
    assert n > 2
    selected=partial_target_indices(n,0.25,1)
    assert 1<=len(selected)<n
    apply_training_mask(engine.adapter,selected)
    for i,g in enumerate(engine.adapter.groups):
        for p in g.overlay.local.parts:
            assert p.requires_grad == (i in selected)
    assert partial_target_indices(n,0.25,2)!=selected
    train_one(engine)
    before=base_weights(engine)
    wire=engine.seal_local(1,selected_targets=selected)
    _,meta,weights,_=unpack_event(wire,{},unsafe=True)
    assert meta['sparse_targets']==list(selected)
    assert set(int(k.split('.')[0][1:]) for k in weights)==set(selected)
    after=base_weights(engine)
    assert all(torch.equal(b,a) for i,(b,a) in enumerate(zip(before,after)) if i not in selected)
    engine.journal.close()


def test_sparse_wire_inbound_and_replay(tmp_path):
    torch.manual_seed(27)
    init=Tiny()
    a=make_engine(tmp_path,'a',deepcopy(init))
    b=make_engine(tmp_path,'b',deepcopy(init))
    idx=partial_target_indices(len(a.adapter.groups),0.40,1)
    apply_training_mask(a.adapter,idx)
    train_one(a)
    wire=a.seal_local(1,selected_targets=idx)
    b_before=base_weights(b)
    assert b.ingest(wire)
    assert not b.ingest(wire)
    for i,(x,y) in enumerate(zip(base_weights(a),base_weights(b))):
        assert torch.allclose(x,y,atol=1e-5)
        if i not in idx: assert torch.equal(y,b_before[i])
    a.journal.close(); b.journal.close()
    # Restore a fresh model from the *same* journal and signed replay factors.
    re=make_engine(tmp_path,'b',deepcopy(init))
    re.replay()
    for x,y in zip(base_weights(a),base_weights(re)):
        assert torch.allclose(x,y,atol=1e-5)
    re.journal.close()


def test_sparse_wrong_tensor_and_checkpoint_rejected(tmp_path):
    torch.manual_seed(32)
    a=make_engine(tmp_path,'a',Tiny())
    idx=partial_target_indices(len(a.adapter.groups),0.3,1)
    data=a.adapter.export('a',seq=1,selected_targets=idx)
    meta,weights=decode_patch(data)
    assert meta['sparse_targets']==list(idx)
    with pytest.raises(PatchError): a.adapter.load_local(data)
    meta['sparse_targets']=[len(a.adapter.groups)]
    with pytest.raises(PatchError): a.adapter._validate(meta,weights)
    a.journal.close()


def test_staleness_per_receiver_coefficient_is_durable_and_replayable(tmp_path):
    torch.manual_seed(17)
    initial=Tiny()
    a=make_engine(tmp_path,'a',deepcopy(initial))
    b=make_engine(tmp_path,'b',deepcopy(initial),half_life=1.0)
    train_one(b)
    wb1=b.seal_local(1)
    assert a.ingest(wb1)
    train_one(b)
    b.seal_local(1)  # b is now one signed event ahead of a's causal view
    train_one(a)
    wa=a.seal_local(1)
    info, _=b._check(wa)
    assert ('b',1) in info.frontier
    assert b.mixing_weight(info)==pytest.approx(0.5)
    assert b.ingest(wa)
    weights=list(b.journal.events_with_weights())
    assert len(weights)==3 and weights[-1][1]==pytest.approx(0.5)
    expected=base_weights(b)
    a.journal.close();b.journal.close()
    restored=make_engine(tmp_path,'b',deepcopy(initial),half_life=1.0)
    restored.replay()
    for x,y in zip(expected,base_weights(restored)):
        assert torch.allclose(x,y,rtol=1e-5,atol=1e-5)
    restored.journal.close()


def test_signed_frontier_validation(tmp_path):
    torch.manual_seed(19)
    a=make_engine(tmp_path,'a',Tiny())
    wire=a.seal_local(1)
    _,meta,weights,_=unpack_event(wire,{},unsafe=True)
    meta['causal_frontier']=[['b',-1]]
    with pytest.raises(PatchError,match='causal frontier'):
        a._check(pack_event(encode_patch(meta,weights),'a'))
    a.journal.close()


def test_batch_weights_survive_restart_and_budget_is_resource_aware(tmp_path):
    j=EventJournal(tmp_path/'j.db','f'*64,min_free_mib=0)
    assert j.append_many([('a',1,b'hello',0.25),('b',1,b'world',0.75)]) == [True,True]
    assert [v for _,v in j.events_with_weights()] == [0.25,0.75]
    j.close()
    jj=EventJournal(tmp_path/'j.db','f'*64,min_free_mib=0)
    assert [v for _,v in jj.events_with_weights()] == [0.25,0.75]
    jj.close()
    assert event_limit_bytes(0,available_bytes=16*1024**3) == 4*1024**3
    assert event_limit_bytes(9000,available_bytes=16*1024**3) == 4*1024**3
    assert event_limit_bytes(100,available_bytes=16*1024**3) == 100*1024**2
    with pytest.raises(ValueError): event_limit_bytes(-1)
    assert staleness_weight(frontier=(('a',2),),own_peer='a',latest_local_seq=5,
                            half_life=3.0) == pytest.approx(.5)


def test_gui_can_launch_sparse_and_diloco_policy(tmp_path, monkeypatch):
    from patchlib.webview_controller import WebviewController
    from patchlib.roomid import create_room_id
    from patchlib.network_defaults import WAN_SIGNALING_URL
    ctrl=WebviewController(tmp_path)
    rid=create_room_id()
    ctrl.save({'room':rid,'model':'sshleifer/tiny-gpt2','revision':'main',
        'task':'causal-lm','seed':42,'initialization':'pretrained',
        'sources':[{'repo':'roneneldan/TinyStories','revision':'main',
                    'config':None,'split':'train',
                    'columns':{'text':'text'},'weight':1.0}]})
    launches=[]
    monkeypatch.setattr(ctrl.train,'start',lambda cmd, log: launches.append(list(cmd)) or 99)
    ctrl.start({'room':rid,'ws':WAN_SIGNALING_URL,'kind':'loha','rank':32,
        'local_steps':32,'partial_loha_fraction':0.25,
        'staleness_half_life_events':0.,'diloco_inner_steps':256})
    cmd=launches[0]
    for key, value in (('--partial-loha-fraction','0.25'),
                       ('--staleness-half-life-events','0.0'),
                       ('--diloco-inner-steps','256')):
        assert cmd[cmd.index(key)+1]==value
    prefs=ctrl.training_preferences()
    prefs.update({'partial_loha_fraction':0.25,'staleness_half_life_events':0.,
                  'diloco_inner_steps':256})
    ctrl.configure_training_preferences(prefs)
    assert WebviewController(tmp_path).training_preferences()['diloco_inner_steps']==256
    with pytest.raises(ValueError,match='staleness'):
        ctrl.configure_training_preferences({**prefs,'staleness_half_life_events':-1})
    html=(tmp_path.parent if False else __import__('pathlib').Path(__file__).resolve().parents[1]/'web/desktop_webview.html').read_text()
    for element in ('trainPartialLohaFraction','trainStalenessHalfLife','trainDilocoInnerSteps'):
        assert 'id="'+element+'"' in html


def test_memory_budget_above_legacy_limit_and_cgroup_probe(monkeypatch):
    from pathlib import Path
    from patchlib.large_event_budget_v15020 import _cgroup_available_bytes
    assert event_limit_bytes(0,available_bytes=16*1024**3) == 4*1024**3
    assert event_limit_bytes(0,available_bytes=16*1024**3) > 512*1024**2
    mapping={'/sys/fs/cgroup/memory.max':'8589934592',
             '/sys/fs/cgroup/memory.current':'2147483648'}
    original=Path.read_text
    def get(path,*a,**kw):
        if str(path) in mapping:return mapping[str(path)]
        return original(path,*a,**kw)
    monkeypatch.setattr(Path,'read_text',get)
    assert _cgroup_available_bytes()==6*1024**3
    with pytest.raises(MemoryError):event_limit_bytes(0,available_bytes=2*1024**2)


def test_sparse_staleness_weighted_factor_ledger_matches_materialized_model(tmp_path):
    """The large-model virtual ledger must agree with an ordinary dense replica."""
    from dataclasses import replace
    from safetensors.torch import load_file
    from test_factor_ledger_v62 import build, Toy
    source, model, virtual_adapter, ledger, reference, dense_adapter=build(tmp_path)
    orig=Toy()
    orig.load_state_dict(load_file(str(source/'model.safetensors')))
    sender_adapter=UniversalAdapter(orig,'test','v62',kind='loha',rank=3,target_scope='auto')
    signed='e'*64
    journals=[EventJournal(tmp_path/f'ledger-{i}.sqlite',signed,min_free_mib=0)
              for i in range(3)]
    sender=ContinualElasticEngine(sender_adapter,'sender',signed,journals[0],unsafe=True)
    target=ContinualElasticEngine(virtual_adapter,'target',signed,journals[1],unsafe=True)
    dense=ContinualElasticEngine(dense_adapter,'target',signed,journals[2],unsafe=True)
    x=torch.randn(2,10)
    opt=torch.optim.AdamW(list(sender_adapter.trainable_parameters()),lr=.02)
    orig(x).square().mean().backward();opt.step();opt.zero_grad(set_to_none=True)
    selected=(0,)
    wire=sender.seal_local(1,selected_targets=selected)
    ti,tp=target._check(wire)
    di,dp=dense._check(wire)
    target._apply_checked(replace(ti,mix_weight=.5),tp)
    dense._apply_checked(replace(di,mix_weight=.5),dp)
    assert torch.allclose(model(x),reference(x),atol=1e-5,rtol=1e-5)
    assert ledger.stats()['factor_bytes']>0
    for journal in journals:journal.close()
