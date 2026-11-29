"""v150.18: signed patch traffic is both faster and bounded under WAN churn."""
import asyncio
import hashlib
import json
import math
import os

import pytest

from patchlib.p2p import (CHUNK, PATCH_BURST, WINDOW, BulkPacer,
                          FrameReceiver, patch_window, transmit)
from patchlib.async_ingest import _wire_digest


class Loopback:
    readyState='open'
    bufferedAmount=0
    def __init__(self,receiver=None):
        self.receiver=receiver
        self.frames=[]
    def send(self,m):
        self.frames.append(m)
        if self.receiver is not None:
            self.receiver.feed(m)


class PaceCounter:
    def __init__(self):self.calls=[]
    async def pace(self,n):
        self.calls.append(n)
        await asyncio.sleep(0)


def test_patch_window_is_independent_of_snapshot(monkeypatch):
    monkeypatch.delenv('KCIA_PATCH_WINDOW_KIB',raising=False)
    assert patch_window()==2*1024*1024
    for value,expect in [('256',256*1024),('8192',8*1024*1024)]:
        monkeypatch.setenv('KCIA_PATCH_WINDOW_KIB',value)
        assert patch_window()==expect
    for bad in ('0','255','8193','abc','2.5','-1'):
        monkeypatch.setenv('KCIA_PATCH_WINDOW_KIB',bad)
        with pytest.raises(ValueError,match='KCIA_PATCH_WINDOW_KIB'):
            patch_window()


@pytest.mark.parametrize('compressed',[False,True])
def test_turbo_patch_roundtrip_same_signature_checksum_and_frames(compressed):
    async def run():
        payload=os.urandom(2*1024*1024+17)
        recv=FrameReceiver(max_bytes=len(payload),verifier=lambda msg: None)
        found=[]
        class Receiver:
            def feed(self,msg):
                result=recv.feed(msg)
                if result is not None:found.append(result)
        ch=Loopback(Receiver())
        pace=PaceCounter()
        signed=[]
        def signer(n,digest):
            signed.append((n,digest))
            return 'fixture-signed-control'
        size=await transmit(ch,payload,max_bytes=len(payload),signer=signer,
                            pacer=pace,compress=compressed,window=1024*1024)
        assert found==[payload]
        assert signed==[(len(payload),hashlib.sha256(payload).hexdigest())]
        start=json.loads(ch.frames[0]);end=json.loads(ch.frames[-1])
        assert start['sig']=='fixture-signed-control'
        assert end['id']==start['id']
        assert size==sum(map(len,(f for f in ch.frames if isinstance(f,bytes))))
        assert sum(pace.calls)==size
        # No per-frame rate sleeps; the 16 KiB receiver wire contract remains.
        assert len(pace.calls)<=math.ceil(size/PATCH_BURST)+1
        assert len(pace.calls)<len([f for f in ch.frames if isinstance(f,bytes)])//4
    asyncio.run(run())


def test_preemptible_mid_patch_and_heartbeat_fairness():
    async def run():
        paused=[False];at=[];ticks=[]
        class Channel(Loopback):
            def send(self,m):
                super().send(m)
                if isinstance(m,bytes) and len([x for x in self.frames if isinstance(x,bytes)])==2:
                    paused[0]=True
        ch=Channel()
        async def tick():
            for _ in range(8):
                await asyncio.sleep(.001)
                ticks.append(len(ch.frames))
        heartbeat=asyncio.create_task(tick())
        sent=asyncio.create_task(transmit(ch,b'V'*1024**2,compress=False,
                                         pacer=BulkPacer(128),window=1024**2,
                                         pause_when=lambda:paused[0]))
        while not paused[0]: await asyncio.sleep(0)
        await asyncio.sleep(.03)
        frozen=len(ch.frames)
        await asyncio.sleep(.01)
        assert len(ch.frames)==frozen
        paused[0]=False
        await asyncio.wait_for(sent,4)
        await heartbeat
        assert ticks and ticks[0]<len(ch.frames)
    asyncio.run(run())


def test_backpressure_keeps_patch_queue_bounded():
    async def run():
        window=WINDOW
        class Slow:
            readyState='open'
            bufferedAmount=0
            maximum=0
            def send(self,frame):
                self.bufferedAmount+=len(frame)
                self.maximum=max(self.maximum,self.bufferedAmount)
            async def drain(self):
                while True:
                    await asyncio.sleep(.001)
                    self.bufferedAmount=max(0,self.bufferedAmount-CHUNK)
        ch=Slow();task=asyncio.create_task(ch.drain())
        try:
            await asyncio.wait_for(transmit(ch,os.urandom(1024*1024),
                                    compress=False,pacer=BulkPacer(256),window=window),4)
            assert ch.maximum<=window+CHUNK
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    asyncio.run(run())


def test_inbound_large_digest_preserves_exact_bytes_and_is_offloop(monkeypatch):
    async def run():
        large=os.urandom(1024*1024+1)
        small=b'hello'
        assert await _wire_digest(small)==hashlib.sha256(small).digest()
        assert await _wire_digest(large)==hashlib.sha256(large).digest()
        import patchlib.async_ingest as mod
        hit=[]
        async def worker(f,*args,**kwargs):
            hit.append(True)
            await asyncio.sleep(0)
            return f(*args,**kwargs)
        monkeypatch.setattr(mod.asyncio,'to_thread',worker)
        assert await _wire_digest(large)==hashlib.sha256(large).digest()
        assert hit
    asyncio.run(run())


def test_live_elastic_pump_uses_turbo_window_and_need_fairness(monkeypatch):
    """Live gossip has a bounded high-throughput lane; NEED still wins."""
    from patchlib.elasticnet import ElasticNode
    import patchlib.elasticnet as elasticnet
    sent=[]
    async def fake_transmit(ch, wire, **kwargs):
        sent.append((wire,kwargs))
        await asyncio.sleep(0)
        return len(wire)
    monkeypatch.setattr(elasticnet,'transmit',fake_transmit)
    monkeypatch.delenv('KCIA_PATCH_WINDOW_KIB',raising=False)
    monkeypatch.delenv('KCIA_BULK_RATE_MAX_MIB',raising=False)
    async def main():
        n=ElasticNode('ws://127.0.0.1:8080/ws','a'*32,
                      origin='p'+'a'*32, remote='p'+'b'*32,
                      genesis='0'*64,unsafe=True)
        n._channel=type('Channel',(),{'readyState':'open','bufferedAmount':0})()
        n.hello_received=True
        n.lookup_requested_event=lambda o,seq: b'urgent:'+str(seq).encode()
        n.queue_requested_events([('p'+'b'*32,i) for i in range(1,21)])
        n.outgoing.put_nowait(b'ordinary')
        task=asyncio.create_task(n._pump())
        try:
            for _ in range(600):
                if len(sent)>=21:break
                await asyncio.sleep(.001)
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
        assert len(sent)>=21
        assert [s[0] for s in sent[:2]]==[b'urgent:1',b'urgent:2']
        assert sent[8][0]==b'ordinary'
        assert sent[9][0]==b'urgent:9'
        assert n.request_responses_sent==20
        assert all(kwargs['window']==2048*1024 for _,kwargs in sent)
        assert all(kwargs['pacer'].bytes_per_second==16*1024**2 for _,kwargs in sent)
        assert all(kwargs['pacer'].max_bytes_per_second==64*1024**2 for _,kwargs in sent)
    asyncio.run(main())
