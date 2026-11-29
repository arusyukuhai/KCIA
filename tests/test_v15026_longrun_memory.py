"""v150.26: repeated RTC churn and near-quota reclaim cannot pin old wire RAM."""
import asyncio
import hashlib
import json
from types import SimpleNamespace

from patchlib.p2p import FrameReceiver, CHUNK
from patchlib.memory_runtime_v15026 import (memory_snapshot, soft_pressure,
                                              SoftMemoryReclaimer)
from patchlib.elasticnet import ElasticNode


class Channel:
    readyState = 'open'
    bufferedAmount = 0
    def __init__(self):
        self.callbacks = {}
        self.closes = 0
    def on(self, name):
        def add(callback):
            self.callbacks[name] = callback
            return callback
        return add
    def send(self, _payload):
        pass
    def close(self):
        self.closes += 1
        self.readyState = 'closed'
        if 'close' in self.callbacks:
            self.callbacks['close']()


def _begin(receiver, size=200000):
    head = {'v': 1, 'type': 'start', 'size': size, 'id': 'fixed',
            'sha256': hashlib.sha256(b'A'*size).hexdigest()}
    receiver.feed(json.dumps(head))
    receiver.feed(b'A'*CHUNK)
    assert receiver.received == CHUNK


def test_repeated_incomplete_frame_disconnect_releases_payload():
    recv = FrameReceiver(max_bytes=1024*1024)
    for _ in range(50):
        _begin(recv)
        recv.close()
        assert recv.head is None
        assert recv.received == 0
        assert recv.data.getbuffer().nbytes == 0
    # Reusing a reset receiver must still verify a COMPLETE event.
    payload = b'A'*CHUNK
    h={'v':1,'type':'start','size':len(payload),'id':'id2',
       'sha256':hashlib.sha256(payload).hexdigest()}
    recv.feed(json.dumps(h))
    recv.feed(payload)
    assert recv.feed(json.dumps({'v':1,'type':'end','id':'id2'})) == payload


def test_elastic_channel_retirement_discards_partial_wire_and_bounds_queue():
    async def run():
        node = ElasticNode('wss://localhost:1234','a'*32,origin='p'+'a'*32,
                           remote='p'+'b'*32,genesis='c'*64,unsafe=True,max_bytes=2*1024**3)
        assert node.incoming_soft_bytes == 128*1024**2
        ch1=Channel()
        node._attach_channel(ch1)
        _begin(node._framer)
        old=node._framer
        ch2=Channel()
        node._attach_channel(ch2)
        assert old.head is None and old.received == 0
        assert old.data.getbuffer().nbytes == 0
        _begin(node._framer)
        ch2.close()
        assert node._framer.head is None
        # The receive queue keeps a single large event (over soft budget),
        # but no second large event in the eight-slot queue.
        assert node.incoming_soft_bytes == 128*1024**2
        node._send_task.cancel()
        await asyncio.gather(node._send_task,return_exceptions=True)
    asyncio.run(run())


def test_memory_soft_pressure_and_cooldown(monkeypatch):
    class Proc:
        def __init__(self): self.rss=850*1024*1024
        def memory_info(self): return SimpleNamespace(rss=self.rss)
    p=Proc()
    class Guard:
        _process=p
        _memory=object()
        max_rss_bytes=1024*1024*1024
        def _available_bytes(self): return 2*1024**3
    guard=Guard()
    assert soft_pressure(memory_snapshot(guard))
    class Mps:
        collections=0
        @staticmethod
        def current_allocated_memory(): return 50*1024**2
        @staticmethod
        def driver_allocated_memory(): return 75*1024**2
        @classmethod
        def empty_cache(cls): cls.collections+=1
    dummy=SimpleNamespace(mps=Mps)
    async def run():
        r=SoftMemoryReclaimer(interval_seconds=30)
        first=await r.maybe_reclaim(guard,torch_module=dummy,device='mps',now=100)
        assert first is not None and first[0]['rss_bytes']==p.rss
        assert first[1]['device_driver_bytes']==75*1024**2
        assert r.collections==1 and Mps.collections==1
        assert await r.maybe_reclaim(guard,torch_module=dummy,device='mps',now=110) is None
        assert r.collections==1
        assert await r.maybe_reclaim(guard,torch_module=dummy,device='mps',now=140)
        assert r.collections==2
        p.rss=200*1024**2
        assert await r.maybe_reclaim(guard,torch_module=dummy,device='mps',now=180) is None
    asyncio.run(run())


def test_small_contended_ram_trigger_reclaim_even_with_high_rss_ceiling():
    d={'rss_bytes':50,'rss_budget_bytes':10000000000,'available_bytes':256*1024**2}
    assert soft_pressure(d)


def test_completed_event_bytes_remain_bounded_across_many_gossip_deliveries():
    node = ElasticNode('wss://localhost:1234','a'*32,origin='p'+'a'*32,
                       remote='p'+'b'*32,genesis='c'*64,unsafe=True,max_bytes=2*1024**3)
    node.incoming_soft_bytes=1000  # tiny soft budget to test without large RAM
    assert node._admit_completed_event(b'a'*700)
    assert not node._admit_completed_event(b'b'*500)
    assert node.backpressure_drops==1
    assert node.incoming.qsize()==1
    assert node.incoming.get_nowait()==b'a'*700
    # Once the trainer consumes the first event, anti-entropy can retry the next.
    assert node._admit_completed_event(b'b'*500)
    assert node.incoming.get_nowait()==b'b'*500
    assert node._admit_completed_event(b'c'*2000)  # one giant event permitted
    assert not node._admit_completed_event(b'd'*50)


def test_auto_budget_is_frozen_after_model_load_not_ratchet_during_pressure():
    from patchlib.participant_resources import ResourceGuard, ResourcePolicy
    class Proc:
        rss=1*1024**3
        def memory_info(self):return SimpleNamespace(rss=self.rss)
    proc=Proc()
    mem=SimpleNamespace(available=8*1024**3,total=16*1024**3)
    class T:
        @staticmethod
        def set_num_threads(_):pass
    guard=ResourceGuard(ResourcePolicy(),process=proc,memory=lambda:mem)
    guard.configure(torch_module=T)
    proc.rss=8*1024**3
    assert guard.refresh_auto_budget()  # legitimate lazy model/AdamW load
    limit=guard.max_rss_bytes
    guard.freeze_auto_budget()
    proc.rss=limit+1024**3
    assert not guard.refresh_auto_budget()
    assert guard.max_rss_bytes==limit
    from patchlib.participant_resources import ResourceBudgetExceeded
    import pytest
    with pytest.raises(ResourceBudgetExceeded,match='RSS budget'):
        guard.check()
