"""Regression cases prepared for the later consolidated runtime test."""
import asyncio
import hashlib
import json

import pytest

from patchlib.p2p import FrameReceiver
from patchlib.receive_budget import ReceiveBudget, BudgetedReceiveQueue
from patchlib.elasticnet import ElasticNode
from patchlib.core import PatchError


def start(frame, data):
    return frame.feed(json.dumps(dict(v=1,type='start',id='a',size=len(data),
                                      sha256=hashlib.sha256(data).hexdigest())))


def finish(frame, data):
    frame.feed(data)
    return frame.feed(json.dumps(dict(v=1,type='end',id='a')))


def test_partial_and_queued_share_budget():
    budget=ReceiveBudget(100)
    a,b=FrameReceiver(100,receive_budget=budget),FrameReceiver(100,receive_budget=budget)
    queue=BudgetedReceiveQueue(budget)
    start(a,b'a'*70)
    assert budget.used==70
    start(b,b'b'*40)
    assert b._discard and budget.used==70
    assert finish(b,b'b'*40) is None
    queue.put_nowait(finish(a,b'a'*70))
    assert budget.used==70
    start(b,b'b'*40)
    assert finish(b,b'b'*40) is None
    assert queue.get_nowait()==b'a'*70
    queue.task_done()
    start(b,b'b'*40)
    assert finish(b,b'b'*40)==b'b'*40
    assert budget.used==0 and budget.peak<=100 and budget.rejected==2


def test_all_queues_share_budget_and_release():
    budget=ReceiveBudget(100)
    a,b=BudgetedReceiveQueue(budget),BudgetedReceiveQueue(budget)
    a.put_nowait(b'a'*80)
    with pytest.raises(asyncio.QueueFull): b.put_nowait(b'b'*21)
    b.put_nowait(b'b'*20)
    a.discard(); b.discard(); a.discard()
    assert budget.used==0 and budget.peak==100


def test_stalled_partial_releases_without_losing_frame_boundary():
    budget=ReceiveBudget(100)
    a=FrameReceiver(100,receive_budget=budget)
    start(a,b'a'*100)
    a.feed(b'a'*10)
    assert not a.expire_idle(a._last_progress+119)
    assert a.expire_idle(a._last_progress+121)
    assert not a.expire_idle(a._last_progress+122)
    assert budget.used==0 and budget.expired==1
    assert finish(a,b'a'*90) is None
    start(a,b'x'*100)
    assert finish(a,b'x'*100)==b'x'*100


def test_close_is_idempotent_after_invalid_chunk():
    budget=ReceiveBudget(100)
    a=FrameReceiver(100,receive_budget=budget)
    start(a,b'a'*50)
    with pytest.raises(PatchError): a.feed(b'a'*51)
    a.close(); a.close()
    assert budget.used==0


def test_verifier_rejects_before_reservation():
    budget=ReceiveBudget(100)
    def reject(_): raise PatchError('bad signature')
    a=FrameReceiver(100,verifier=reject,receive_budget=budget)
    with pytest.raises(PatchError): start(a,b'a'*50)
    assert budget.used==budget.peak==0


@pytest.mark.parametrize('preserve',[False,True])
def test_retirement_keeps_only_requested_completed_wires(preserve):
    budget=ReceiveBudget(100)
    a=ElasticNode('ws://localhost','a'*32,origin='p'+'a'*32,
                  remote='p'+'b'*32,genesis='c'*64,unsafe=True,max_bytes=100,
                  receive_budget=budget)
    assert a._admit_completed_event(b'a'*50)
    a._framer=FrameReceiver(100,receive_budget=budget)
    start(a._framer,b'b'*40)
    a.retire_receive(preserve_completed=preserve)
    assert budget.used==(50 if preserve else 0)
    a.retire_receive()
    assert budget.used==0
