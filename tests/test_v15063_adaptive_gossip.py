import asyncio
import time
from types import SimpleNamespace

import pytest

from patchlib.adaptive_gossip import GossipBudget, MIB, allow_speculative_push
from patchlib.elasticnet import ElasticNode, SharedWire
from patchlib.p2p import AdaptiveBulkPacer, BulkPacer, WINDOW


def node(**kwargs):
    return ElasticNode('ws://localhost/ws','a'*32,origin='p'+'a'*32,
                       remote='p'+'b'*32,genesis='0'*64,unsafe=True,**kwargs)


def test_shared_rate_and_fifo_fairness():
    async def run():
        budget=GossipBudget(2,max_links=2)
        a,b=(budget.link(BulkPacer(128)) for _ in range(2))
        completed=[]
        async def send(name,pacer):
            for _ in range(3):
                await pacer.pace(MIB//8)
                completed.append(name)
        start=time.monotonic()
        await asyncio.gather(send('a',a),send('b',b))
        assert time.monotonic()-start >= .35
        assert budget.charged_bytes==6*MIB//8
        assert set(completed[:2])=={'a','b'}
        assert budget.waiters==0
    asyncio.run(run())


def test_path_congestion_does_not_throttle_unrelated_link():
    budget=GossipBudget(32)
    a,b=[budget.link(AdaptiveBulkPacer(initial_mib=16,maximum_mib=64)) for _ in range(2)]
    a.feedback(buffered=4*MIB,waited=.1,window=2*MIB)
    a.feedback(buffered=4*MIB,waited=.1,window=2*MIB)
    assert a.bytes_per_second < 16*MIB
    assert b.bytes_per_second == 16*MIB
    assert budget.bytes_per_second==32*MIB


def test_byte_budget_and_repair_priority():
    n=node(); n.gossip_queue_bytes=16
    n.remote_supports_frontier=True
    n._channel=SimpleNamespace(bufferedAmount=0)
    assert allow_speculative_push(n,30)  # one oversized event allowed
    n.outgoing.put_nowait(SharedWire(b'x'*10))
    assert not allow_speculative_push(n,7)
    assert allow_speculative_push(n,6)
    assert not allow_speculative_push(n,1,shortcut=True)
    n.outgoing.get_nowait()
    n.queue_requested_events([(n.remote,1)])
    assert not allow_speculative_push(n,1,shortcut=True)
    assert allow_speculative_push(n,1)
    assert list(n.requested_events)==[(n.remote,1)]
    n.requested_events.clear()
    assert allow_speculative_push(n,1,shortcut=True)


def test_liveness_and_repair_reserve_but_inventory_legacy_threshold():
    n=node(); n.hello_sent=True; n.hello_received=True
    frames=[]
    n._channel=SimpleNamespace(readyState='open',bufferedAmount=WINDOW+1,send=frames.append)
    assert n.control('heartbeat')
    assert n.control('need',events=[[n.remote,1]])
    assert not n.control('inventory',events=[],done=False)
    n._channel.bufferedAmount=n.gossip_window+64*1024+1
    assert not n.control('heartbeat')
    assert len(frames)==2


def test_cancelled_budget_wait_releases_lock():
    async def run():
        budget=GossipBudget(.25)
        task=asyncio.create_task(budget.pace(MIB//16))
        await asyncio.sleep(.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError): await task
        await asyncio.wait_for(budget.pace(1),1)
        assert budget.waiters==0
    asyncio.run(run())


def test_invalid_rate_and_shared_budget():
    with pytest.raises(ValueError): GossipBudget(float('nan'))
    budget=GossipBudget(2)
    assert node(gossip_budget=budget).gossip_budget is budget
    assert node(gossip_budget=budget).gossip_budget is budget
    assert budget.link(BulkPacer(16)).conservative_rate == .25*MIB


def test_deferred_push_is_repairable_from_durable_journal(tmp_path, monkeypatch):
    from patchlib.elastic import EventJournal
    from patchlib import elasticnet
    async def run():
        n=node(); n.hello_received=True; n.remote_supports_frontier=True
        n._channel=SimpleNamespace(readyState='open',bufferedAmount=n.gossip_window)
        event=b'opaque-signed-event'
        journal=EventJournal(tmp_path/'events.db', n.genesis)
        try:
            journal.append(n.origin,1,event)
            assert not allow_speculative_push(n,len(event),shortcut=True)
            assert n.outgoing.empty()
            n.lookup_requested_event=journal.get
            n.queue_requested_events([(n.origin,1)])
            sent=[]
            async def transmit(channel, wire, **kwargs):
                sent.append(wire); return len(wire)
            monkeypatch.setattr(elasticnet,'transmit',transmit)
            task=asyncio.create_task(n._pump())
            try:
                for _ in range(100):
                    if sent: break
                    await asyncio.sleep(.002)
                assert sent==[event]
                assert n.request_responses_sent==1
                assert journal.get(n.origin,1)==event
            finally:
                task.cancel(); await asyncio.gather(task,return_exceptions=True)
        finally: journal.close()
    asyncio.run(run())


def test_actual_transmit_bursts_share_budget():
    from patchlib.p2p import transmit
    async def run():
        budget=GossipBudget(2,max_links=2)
        class Channel:
            readyState='open'; bufferedAmount=0
            def send(self,frame): pass
        payload=b'x'*(MIB//2)
        start=time.monotonic()
        await asyncio.gather(*(transmit(Channel(),payload,pacer=budget.link(BulkPacer(128))) for _ in range(2)))
        assert time.monotonic()-start >= .47
        assert budget.charged_bytes==MIB
    asyncio.run(run())
