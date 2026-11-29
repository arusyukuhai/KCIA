"""v150.16: high throughput without changing signed shard wire protocol."""
import asyncio
import hashlib
import math
import os
import json
from pathlib import Path

import pytest
from patchlib.shardp2p import SNAPSHOT_BURST, send_shard, send_manifest, snapshot_window, ShardSession
from patchlib.shards import _blob_path
from patchlib.p2p import BulkPacer, WINDOW, CHUNK, wait_send_window, AdaptiveBulkPacer
from patchlib.snapshot_live import LiveSnapshotLink

class Sink:
    readyState='open'
    bufferedAmount=0
    def __init__(self, receiver=None):
        self.receiver=receiver
        self.frames=[]
    def send(self, msg):
        self.frames.append(msg)
        if self.receiver is not None:
            self.receiver.feed(msg)

class PaceCounter:
    def __init__(self): self.calls=[]
    async def pace(self,n):
        self.calls.append(n)
        await asyncio.sleep(0)


def test_snapshot_window_default_and_validation(tmp_path,monkeypatch):
    monkeypatch.delenv('KCIA_SNAPSHOT_WINDOW_KIB',raising=False)
    assert snapshot_window()==4096*1024
    monkeypatch.setenv('KCIA_SNAPSHOT_WINDOW_KIB','16384')
    assert snapshot_window()==16*1024**2
    monkeypatch.setenv('KCIA_SNAPSHOT_WINDOW_KIB','256')
    assert snapshot_window()==WINDOW
    for invalid in ('0','250','16385','none','1.5','-500'):
        monkeypatch.setenv('KCIA_SNAPSHOT_WINDOW_KIB',invalid)
        with pytest.raises(ValueError): snapshot_window()


def test_autorate_snapshot_only_other_patch_defaults_unchanged(tmp_path,monkeypatch):
    monkeypatch.delenv('KCIA_SNAPSHOT_RATE_MIB',raising=False)
    monkeypatch.delenv('KCIA_BULK_RATE_MAX_MIB',raising=False)
    s=LiveSnapshotLink(tmp_path/'objects',tmp_path/'receiving',1024**2,lambda:None)
    assert s.pacer.bytes_per_second==64*1024**2
    assert s.pacer.max_bytes_per_second==256*1024**2
    assert s.send_window==4096*1024
    from patchlib.p2p import bulk_rate
    other=bulk_rate('KCIA_PATCH_RATE_MIB')
    assert other.max_bytes_per_second==16*1024**2
    monkeypatch.setenv('KCIA_BULK_RATE_MAX_MIB','6')
    s2=LiveSnapshotLink(tmp_path/'objects2',tmp_path/'receiving2',1024**2,lambda:None)
    assert s2.pacer.bytes_per_second==6*1024**2
    assert s2.pacer.max_bytes_per_second==6*1024**2


def test_large_shard_batched_pacing_and_sha_verification(tmp_path):
    async def run(compress):
        data=os.urandom(1024**2+333)
        digest=hashlib.sha256(data).hexdigest()
        store=tmp_path/'src'; dst=tmp_path/('compressed' if compress else 'plain')
        path=_blob_path(store,digest)
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
        session=ShardSession(dst,tmp_path/'received',defer_verify=True)
        session.remote_meta={'dummy':'test'}
        session.remote_hash='f'*64
        session.remote_iterator=None
        session.outstanding[digest]=len(data)
        ch=Sink(session)
        pacer=PaceCounter()
        sent=[]
        await send_shard(ch,store,digest,len(data),pacer=pacer,window=1024**2,
                         compress=compress,on_bytes=sent.append)
        assert _blob_path(dst,digest).read_bytes()==data
        assert session.received_objects==1
        assert sum(sent) == sum(len(f) for f in ch.frames if isinstance(f,bytes))
        # Old v150.15 waits for a timer after *each* 16-KiB frame; v150.16
        # batches eight frames while retaining event-loop cooperativity.
        assert len(pacer.calls)<=math.ceil(len(data)/SNAPSHOT_BURST)+1
        assert len(pacer.calls) < len(sent)//4
        assert sum(pacer.calls)==sum(sent)
        assert ch.frames[0].startswith('{')
        assert json.loads(ch.frames[-1])['type']=='shard-end'
    asyncio.run(run(False));asyncio.run(run(True))


def test_manifest_batch_pacing_preserves_signed_metadata():
    async def go():
        data=os.urandom(200000)
        pacer=PaceCounter();ch=Sink()
        await send_manifest(ch,data,signer=lambda size,digest:'test-signature',
                            pacer=pacer,window=1024**2)
        h=json.loads(ch.frames[0]); assert h['sig']=='test-signature'
        assert h['sha256']==hashlib.sha256(data).hexdigest()
        assert b''.join(x for x in ch.frames if isinstance(x,bytes))==data
        assert len(pacer.calls)<=2
    asyncio.run(go())


def test_adjusted_window_feedback_still_backs_off_under_backpressure(monkeypatch):
    clock=[0.]
    monkeypatch.setattr('patchlib.p2p.time.monotonic',lambda:clock[0])
    limiter=AdaptiveBulkPacer(initial_mib=12,maximum_mib=32)
    for i in range(4):
        clock[0]+=2.1
        for _ in range(9): limiter.feedback(buffered=0,waited=0,window=1024**2)
    assert limiter.bytes_per_second>12*1024**2
    before=limiter.bytes_per_second
    clock[0]+=3
    for _ in range(3): limiter.feedback(buffered=2*1024**2+1,waited=.5,window=1024**2)
    assert limiter.bytes_per_second<before


def test_fast_snapshot_does_not_overrun_slow_sctp_window(tmp_path):
    """Even with a 256-MiB/s target, an artificially slow channel caps queuing.

    This is a deterministic bufferedAmount model, not an Internet throughput test.
    """
    from patchlib.p2p import BulkPacer
    from patchlib.shards import _blob_path
    async def main():
        data=os.urandom(1024*1024)
        digest=hashlib.sha256(data).hexdigest()
        store=tmp_path/'slow_sender';blob=_blob_path(store,digest)
        blob.parent.mkdir(parents=True,exist_ok=True);blob.write_bytes(data)
        class SlowChannel:
            readyState='open'
            bufferedAmount=0
            maximum=0
            async def drain(self):
                while True:
                    await asyncio.sleep(.002)
                    self.bufferedAmount=max(0,self.bufferedAmount-16*1024)
            def send(self,msg):
                self.bufferedAmount+=len(msg)
                self.maximum=max(self.maximum,self.bufferedAmount)
        ch=SlowChannel()
        task=asyncio.create_task(ch.drain())
        try:
            await asyncio.wait_for(send_shard(ch,store,digest,len(data),
                                   pacer=BulkPacer(256),window=WINDOW),timeout=4)
            assert ch.maximum<=WINDOW+CHUNK
        finally:
            task.cancel()
            try:await task
            except asyncio.CancelledError:pass
    asyncio.run(main())


def test_turbo_rate_overrides_and_invalid_max(tmp_path,monkeypatch):
    from patchlib.p2p import bulk_rate
    monkeypatch.delenv('KCIA_SNAPSHOT_RATE_MIB',raising=False)
    monkeypatch.delenv('KCIA_BULK_RATE_MAX_MIB',raising=False)
    link=LiveSnapshotLink(tmp_path/'a',tmp_path/'b',1024**2,lambda:None)
    assert link.pacer.bytes_per_second==64*1024**2
    assert link.pacer.max_bytes_per_second==256*1024**2
    assert link.send_window==4*1024**2
    assert bulk_rate('KCIA_PATCH_RATE_MIB').max_bytes_per_second==16*1024**2
    monkeypatch.setenv('KCIA_BULK_RATE_MAX_MIB','128')
    link2=LiveSnapshotLink(tmp_path/'c',tmp_path/'d',1024**2,lambda:None)
    assert link2.pacer.max_bytes_per_second==128*1024**2
    monkeypatch.setenv('KCIA_SNAPSHOT_RATE_MIB','200')
    link3=LiveSnapshotLink(tmp_path/'e',tmp_path/'f',1024**2,lambda:None)
    assert link3.pacer.bytes_per_second==200*1024**2
    monkeypatch.setenv('KCIA_SNAPSHOT_RATE_MIB','257')
    with pytest.raises(ValueError):
        LiveSnapshotLink(tmp_path/'g',tmp_path/'h',1024**2,lambda:None)
