"""v150.19: bounded/off-loop codec and conservative ICE/TURN fallback."""
from __future__ import annotations

import asyncio
import hashlib
import os
import time
import json

from patchlib.p2p import (FrameReceiver, _patch_frames, transmit,
                          _PATCH_ENCODE_BATCH, RAW_CHUNK)
from patchlib.transport_recovery_v15019 import RetryPath


class ReceiveChannel:
    readyState='open'
    bufferedAmount=0
    def __init__(self):
        self.rcv=FrameReceiver(max_bytes=20*1024*1024)
        self.decoded=[]
        self.frames=0
    def send(self,msg):
        self.frames+=1
        result=self.rcv.feed(msg)
        if result is not None:self.decoded.append(result)


def test_offloop_codec_preserves_auth_frame_sha_across_batch_boundaries():
    async def run():
        for kind in ('random','zeros','periodic'):
            size=1024*1024+3*RAW_CHUNK+11
            if kind=='random':data=os.urandom(size)
            elif kind=='zeros':data=b'\0'*size
            else:data=(b'kcia-v15019-gossip!'*size)[:size]
            channel=ReceiveChannel()
            signed=[]
            physical=await transmit(channel,data,max_bytes=len(data),
                                    compress=True,
                                    signer=lambda size,sha:signed.append((size,sha)) or 'signed',
                                    window=1024*1024)
            assert channel.decoded == [data]
            assert signed == [(len(data),hashlib.sha256(data).hexdigest())]
            assert physical > 0
            assert channel.frames > 1
    asyncio.run(run())


def test_codec_lookahead_bounded_and_identity_to_original_encoder():
    async def run():
        data=os.urandom(2*1024*1024+128)
        from patchlib.wire_chunks import AdaptiveChunkEncoder
        encoder=AdaptiveChunkEncoder()
        expected=[encoder.encode(data[n:n+RAW_CHUNK])
                  for n in range(0,len(data),RAW_CHUNK)]
        actual=[part async for part in _patch_frames(data,compress=True)]
        assert actual == expected
        assert all(1 <= len(p)<=16384 for p in actual)
    asyncio.run(run())


def test_slow_compression_keeps_event_loop_timers_alive(monkeypatch):
    # Synthetic CPU-bound encoder illustrates why offloading is useful;
    # no actual network transfer or promised WAN multiplier here.
    from patchlib import p2p
    from patchlib.wire_chunks import AdaptiveChunkEncoder
    class SlowEncoder(AdaptiveChunkEncoder):
        def encode(self,raw):
            time.sleep(.002)
            return super().encode(raw)
    monkeypatch.setattr(p2p,'AdaptiveChunkEncoder',SlowEncoder)
    async def run():
        data=b'A'*(2*1024*1024)
        ch=ReceiveChannel()
        ticks=0
        async def timer():
            nonlocal ticks
            for _ in range(30):
                await asyncio.sleep(.005)
                ticks+=1
        task=asyncio.create_task(timer())
        sent=asyncio.create_task(transmit(ch,data,max_bytes=len(data),compress=True,
                                          window=1024*1024))
        await asyncio.wait_for(asyncio.gather(sent,task),timeout=6)
        assert ch.decoded == [data]
        assert ticks==30  # ICE heartbeat tasks can run during CPU compression
    asyncio.run(run())


def test_relay_probe_never_happens_before_three_short_authenticated_drops():
    p=RetryPath()
    assert p.next_relay(now=0,enabled=True) is False
    for i in range(2):
        p.disconnected(now=10+i*20,authenticated_seconds=32,was_relay=False)
        assert p.next_relay(now=30+i*20,enabled=True) is False
    p.disconnected(now=70,authenticated_seconds=34,was_relay=False)
    assert p.next_relay(now=70,enabled=False) is False
    assert p.next_relay(now=70,enabled=True) is True
    assert p.next_relay(now=71,enabled=True) is False
    assert p.relay_cooldown_until==370
    p.disconnected(now=100,authenticated_seconds=30,was_relay=True)
    assert p.next_relay(now=100,enabled=True) is False
    assert p.relay_cooldown_until==400


def test_long_lived_direct_or_relay_resets_bad_path_state():
    p=RetryPath()
    for i in range(3):p.disconnected(now=10+i*20,authenticated_seconds=45,was_relay=False)
    p.disconnected(now=300,authenticated_seconds=200,was_relay=False)
    assert p.recent_direct_drops==0
    assert p.next_relay(now=301,enabled=True) is False
    p.disconnected(now=500,authenticated_seconds=130,was_relay=True)
    assert p.prefer_relay is True
    assert p.next_relay(now=501,enabled=True) is True
    assert p.next_relay(now=502,enabled=False) is False


def test_no_auth_and_stale_drops_cannot_force_relay():
    p=RetryPath()
    p.disconnected(now=10,authenticated_seconds=0,was_relay=False)
    assert p.next_relay(now=10,enabled=True) is False
    p.disconnected(now=20,authenticated_seconds=50,was_relay=False)
    p.disconnected(now=500,authenticated_seconds=45,was_relay=False)
    assert p.recent_direct_drops==1
    assert p.next_relay(now=500,enabled=True) is False


def test_snapshot_manifest_offloop_encoding_preserves_signed_digest(monkeypatch):
    from patchlib.shardp2p import send_manifest
    from patchlib.shards import MAX_SHARD_MANIFEST
    async def run():
        data=(b'manifest-contents\0'*65536)[:1024*1024+177]
        assert len(data) < MAX_SHARD_MANIFEST
        class Channel:
            readyState='open';bufferedAmount=0
            def __init__(self):self.frames=[]
            def send(self,m):self.frames.append(m)
        ch=Channel();counters=[];unsigned=[];signed=[]
        await send_manifest(ch,data,signer=lambda n,h:signed.append((n,h)) or 'v15sig',
                            compress=True,window=1024*1024,
                            on_payload=unsigned.append,on_bytes=counters.append)
        from patchlib.wire_chunks import decode_chunk
        assert sum(unsigned)==len(data)
        assert sum(counters)==sum(len(m) for m in ch.frames if isinstance(m,bytes))
        decoded=b''.join(decode_chunk(m) for m in ch.frames if isinstance(m,bytes))
        assert decoded==data
        assert signed==[(len(data),hashlib.sha256(data).hexdigest())]
        start=json.loads(ch.frames[0]);end=json.loads(ch.frames[-1])
        assert start['sig']=='v15sig' and end['sha256']==start['sha256']
    asyncio.run(run())


def test_shard_stream_worker_bounded_and_verified(tmp_path):
    from patchlib.shardp2p import send_shard,ShardSession
    from patchlib.shards import _blob_path
    async def run():
        data=os.urandom(2*1024**2+33)
        digest=hashlib.sha256(data).hexdigest()
        source=tmp_path/'source';dest=tmp_path/'received'
        blob=_blob_path(source,digest)
        blob.parent.mkdir(parents=True);blob.write_bytes(data)
        session=ShardSession(dest,tmp_path/'output',defer_verify=True)
        session.remote_meta={'test':'v15019'}
        session.remote_hash='f'*64
        session.outstanding[digest]=len(data)
        class Channel:
            readyState='open';bufferedAmount=0
            def send(self,message):session.feed(message)
        raw=[];physical=[]
        await send_shard(Channel(),source,digest,len(data),compress=True,
                         window=1024*1024,on_payload=raw.append,on_bytes=physical.append)
        assert _blob_path(dest,digest).read_bytes()==data
        assert session.received_objects==1
        assert sum(raw)==len(data)
        assert sum(physical)>0
    asyncio.run(run())


def test_direct_link_default_does_not_force_turn():
    p=RetryPath()
    for i in range(6):
        p.disconnected(now=20+i*25,authenticated_seconds=30,was_relay=False)
    assert p.next_relay(now=170,enabled=False) is False
