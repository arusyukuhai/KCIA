"""v148: factorized linear, safe prefetch, single-hash fanout and GUI metrics."""
import asyncio
import hashlib
import os
import time

import pytest
import torch
from torch import nn

from patchlib.core import FrozenDelta, UniversalAdapter
from patchlib.batch_prefetch import OneAheadBatches
from patchlib.elasticnet import SharedWire
from patchlib.p2p import FrameReceiver, transmit
from patchlib.expert_memory import QuantizedLoHaLinear


@pytest.mark.parametrize('kind,rank', [('loha',2),('loha',4),('lora',3)])
@pytest.mark.parametrize('with_remote', [False, True])
def test_factorized_forward_and_backward_matches_dense(monkeypatch, kind, rank, with_remote):
    torch.manual_seed(41)
    model=nn.Sequential(nn.Linear(128,128,bias=True))
    adapter=UniversalAdapter(model,'test/model','fixed',kind=kind,rank=rank,target_scope='linear')
    overlay=adapter.groups[0].overlay
    assert model[0].forward.__func__.__name__=='_fast_linear_forward'
    with torch.no_grad():
        for factor in overlay.local.parts:
            factor.uniform_(-.08,.08)
    if with_remote:
        remote=[torch.rand_like(x)*.04 for x in overlay.local.parts]
        overlay.install('remote',remote)
        overlay.anchor=FrozenDelta(overlay.local,[x.detach().clone() for x in overlay.local.parts])
        with torch.no_grad():
            for factor in overlay.local.parts:
                factor.add_(.011)
    x=torch.randn(3,128)
    inp=x.clone().detach().requires_grad_()
    monkeypatch.setenv('KCIA_FAST_FACTOR_LINEAR','0')
    dense=model(inp)
    dense.square().mean().backward()
    expected=dense.detach()
    expected_x=inp.grad.detach().clone()
    expected_grad=[p.grad.detach().clone() if p.grad is not None else None
                   for p in overlay.local.parts]
    model.zero_grad(set_to_none=True)
    x2=x.clone().detach().requires_grad_()
    monkeypatch.setenv('KCIA_FAST_FACTOR_LINEAR','1')
    assert overlay.fast_linear_eligible(x2,model[0].parametrizations.weight.original)
    fast=model(x2)
    fast.square().mean().backward()
    torch.testing.assert_close(fast,expected,rtol=2e-4,atol=3e-6)
    torch.testing.assert_close(x2.grad,expected_x,rtol=3e-4,atol=3e-6)
    for factor, reference in zip(overlay.local.parts,expected_grad):
        if reference is not None:
            torch.testing.assert_close(factor.grad,reference,rtol=4e-4,atol=3e-6)
    assert torch.allclose(model[0].weight, overlay(model[0].parametrizations.weight.original))


def test_fast_linear_falls_back_for_many_tokens_and_half(monkeypatch):
    model=nn.Sequential(nn.Linear(80,80,bias=False))
    adapter=UniversalAdapter(model,'m','r',kind='loha',rank=4,target_scope='linear')
    overlay=adapter.groups[0].overlay
    assert not overlay.fast_linear_eligible(torch.randn(512,80),model[0].parametrizations.weight.original)
    assert not overlay.fast_linear_eligible(torch.randn(2,80,dtype=torch.float16),model[0].parametrizations.weight.original)
    monkeypatch.setenv('KCIA_FAST_FACTOR_LINEAR','0')
    assert not overlay.fast_linear_eligible(torch.randn(2,80),model[0].parametrizations.weight.original)


@pytest.mark.parametrize('kind',[ 'loha','lora'])
def test_quantized_linear_factorized_delta_matches_dense(monkeypatch,kind):
    torch.manual_seed(5)
    obj=QuantizedLoHaLinear(nn.Linear(128,128),rank=2,kind=kind)
    with torch.no_grad():
        for factor in obj.adapter.parts:
            factor.uniform_(-.07,.07)
    x=torch.randn(2,128)
    expected_base=obj.adapter.delta()
    from patchlib.expert_memory import unpack_int4
    base=unpack_int4(obj.packed_base,obj.scales,obj.shape,obj.group_size,x.device,x.dtype)
    expected=nn.functional.linear(x,base+expected_base,obj.bias)
    got=obj(x)
    torch.testing.assert_close(got,expected,rtol=3e-4,atol=3e-6)
    got.sum().backward()
    assert any(p.grad is not None for p in obj.adapter.parts)


def test_one_batch_lookahead_never_fetches_iterator_concurrently():
    async def run():
        from threading import Lock
        active=[0]; maximum=[0]
        def stream():
            for i in range(5):
                with Lock():
                    active[0]+=1; maximum[0]=max(maximum[0],active[0])
                time.sleep(.008)
                active[0]-=1
                yield i
        # next(generator) includes the entire sleep/side-effect in generator body
        queue=OneAheadBatches(iter(stream()))
        output=[]
        for _ in range(4):
            value=await queue.get()
            output.append(value)
            queue.start()
            await asyncio.sleep(.001)
        await queue.close()
        assert output==[0,1,2,3]
        assert maximum[0]==1
    asyncio.run(run())


def test_shared_wire_computes_hash_once_across_transfers(monkeypatch):
    import patchlib.elasticnet as el
    calls=[0]
    original=el._shared_wire_digest
    def traced(value):
        calls[0]+=1
        return original(value)
    monkeypatch.setattr(el,'_shared_wire_digest',traced)
    class Channel:
        readyState='open';bufferedAmount=0
        def __init__(self,receiver):self.receiver=receiver;self.received=[]
        def send(self,msg):
            value=self.receiver.feed(msg)
            if value is not None:self.received.append(value)
    async def run():
        payload=b'FPEL1\0'+os.urandom(300_000)
        shared=SharedWire(payload)
        d1,d2=await asyncio.gather(shared.digest(),shared.digest())
        assert d1==d2==hashlib.sha256(payload).hexdigest()
        a=Channel(FrameReceiver(max_bytes=len(payload)))
        b=Channel(FrameReceiver(max_bytes=len(payload)))
        await asyncio.gather(transmit(a,shared.data,known_digest=d1),
                             transmit(b,shared.data,known_digest=d2))
        assert a.received==[payload] and b.received==[payload]
        assert calls[0]==1
    asyncio.run(run())


def test_precomputed_digest_rejects_malformed_metadata():
    class Channel:
        readyState='open';bufferedAmount=0
        def send(self,msg):raise AssertionError('invalid header must not be sent')
    async def run():
        with pytest.raises(ValueError, match='digest'):
            await transmit(Channel(),b'good',known_digest='non-hex')
    asyncio.run(run())


def test_merge_removes_fast_forward_override():
    model=nn.Sequential(nn.Linear(128,128))
    adapter=UniversalAdapter(model,'m','r',kind='loha',rank=2,target_scope='linear')
    assert 'forward' in model[0].__dict__
    adapter.merge_into_base()
    assert 'forward' not in model[0].__dict__
    assert model(torch.randn(2,128)).shape==(2,128)
