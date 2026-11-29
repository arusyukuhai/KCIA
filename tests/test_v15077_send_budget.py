"""Static-audit regression cases; deliberately not executed for this release."""
import asyncio
from types import SimpleNamespace

import pytest

from patchlib.send_budget import SendBudget, BudgetedSendQueue
from patchlib.elasticnet import SharedWire
from test_v15063_adaptive_gossip import node


def test_fanout_identity_is_charged_once_until_last_owner_finishes():
    budget=SendBudget(12)
    a,b=[BudgetedSendQueue(budget) for _ in range(2)]
    data=bytes(bytearray(b'12345678'))
    a.put_nowait(SharedWire(data));b.put_nowait(data)
    assert budget.used==8
    active=a.take()
    b.discard()
    assert budget.used==8
    with pytest.raises(asyncio.QueueFull):b.put_nowait(b'12345')
    a.finish(active)
    assert budget.used==0
    assert a._unfinished_tasks==b._unfinished_tasks==0


def test_distinct_payloads_share_limit_and_retire_releases_only_queued():
    budget=SendBudget(10)
    a,b=[BudgetedSendQueue(budget) for _ in range(2)]
    a.put_nowait(b'a'*6);b.put_nowait(b'b'*4)
    with pytest.raises(asyncio.QueueFull):b.put_nowait(b'c')
    active=a.take();a.discard(retire=True);b.discard()
    assert budget.used==6
    with pytest.raises(asyncio.QueueFull):a.put_nowait(b'd')
    a.finish(active)
    assert budget.used==0


def test_repair_and_scratch_lanes_independent_of_full_fanout():
    budget=SendBudget(8,workspace_limit=16)
    q=BudgetedSendQueue(budget);q.put_nowait(b'x'*8)
    assert budget.reserve_repair(8)
    assert not budget.reserve_repair(1)
    assert budget.reserve_workspace(12)
    assert not budget.reserve_workspace(5)
    budget.release_workspace(12);budget.release_repair(8);q.discard()
    assert budget.used==budget.repair==budget.workspace==0


def test_global_rejection_is_retryable_for_all_producers():
    budget=SendBudget(16)
    a,b=[node(max_bytes=16,send_budget=budget) for _ in range(2)]
    assert a.try_enqueue(b'a'*16)
    assert not b.try_enqueue(b'b')
    assert b.backpressure_drops==1
    a.retire_receive()
    assert b.try_enqueue(b'b')
    b.retire_receive()
    assert budget.used==0


def test_repair_budget_reserved_before_read_and_cancel_drains(monkeypatch):
    async def run():
        budget=SendBudget(64)
        n=node(max_bytes=64,send_budget=budget)
        n.hello_received=True;n._channel=SimpleNamespace(readyState='open')
        n.lookup_requested_event=lambda *args:None
        n.lookup_requested_event_size=lambda *args:64
        started=asyncio.Event();release=asyncio.Event()
        async def read(*args):
            assert budget.repair==64
            started.set();await release.wait();return b'x'*64
        n.lookup_requested_event_async=read
        ident=(n.remote,1);n.queue_requested_events([ident])
        task=asyncio.create_task(n._pump())
        try:
            await asyncio.wait_for(started.wait(),2)
            assert not budget.reserve_repair(1)
            task.cancel();await asyncio.sleep(0)
            assert not task.done() and budget.repair==64
            release.set()
            with pytest.raises(asyncio.CancelledError):await task
            assert budget.repair==0 and list(n.requested_events)==[ident]
        finally:
            release.set()
            if not task.done():task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    asyncio.run(run())


def test_active_payload_released_on_send_cancel(monkeypatch):
    from patchlib import elasticnet
    async def run():
        budget=SendBudget(64)
        n=node(max_bytes=64,send_budget=budget)
        n.hello_received=True;n._channel=SimpleNamespace(readyState='open')
        n.outgoing.put_nowait(b'a'*64)
        entered=asyncio.Event()
        async def send(*args,**kwargs):
            assert budget.used==64
            entered.set();await asyncio.Event().wait()
        monkeypatch.setattr(elasticnet,'transmit',send)
        task=asyncio.create_task(n._pump())
        try:
            await asyncio.wait_for(entered.wait(),2)
            assert n.outgoing.empty() and budget.used==64
        finally:
            task.cancel();await asyncio.gather(task,return_exceptions=True)
        assert budget.used==0 and n.outgoing._unfinished_tasks==0
    asyncio.run(run())


def test_aggregate_without_workspace_sends_originals_in_fifo(monkeypatch):
    from patchlib import elasticnet
    async def run():
        budget=SendBudget(128,workspace_limit=0)
        n=node(max_bytes=128,send_budget=budget)
        n.hello_received=True;n.remote_supports_aggregate=True
        n._channel=SimpleNamespace(readyState='open')
        wires=[b'FPEL1\0'+bytes([i])*12 for i in range(3)]
        for w in wires:n.outgoing.put_nowait(w)
        sent=[];done=asyncio.Event()
        async def send(channel,wire,**kwargs):
            sent.append(wire)
            if len(sent)==3:done.set()
            return len(wire)
        def unexpected(*args,**kwargs):raise AssertionError('no packing budget')
        monkeypatch.setattr(elasticnet,'transmit',send)
        monkeypatch.setattr(elasticnet,'pack_aggregate',unexpected)
        task=asyncio.create_task(n._pump())
        try:
            await asyncio.wait_for(done.wait(),2)
        finally:
            task.cancel();await asyncio.gather(task,return_exceptions=True)
        assert sent==wires and budget.used==budget.workspace==0
    asyncio.run(run())
