"""Lossless, backwards-compatible WAN transport and adaptive pacing regressions."""
import asyncio
import hashlib
import json
import zlib
from pathlib import Path

import pytest

from patchlib.core import PatchError
from patchlib.p2p import (AdaptiveBulkPacer, BulkPacer, FrameReceiver, bulk_rate,
                          transmit)
from patchlib.wire_chunks import CODEC, MAX_FRAME, RAW_CHUNK, encode_chunk, decode_chunk
from patchlib.shardp2p import ShardSession, send_shard
from patchlib.shards import _blob_path


class Channel:
    readyState='open'
    bufferedAmount=0
    def __init__(self):
        self.frames=[]
        self.sink=None
    def send(self, data):
        self.frames.append(data)
        if self.sink:
            self.sink(data)


def test_chunk_codec_identity_and_bounded_expansion():
    for payload in (b'Z'*RAW_CHUNK, bytes(range(256))*63, bytes(range(16)),
                    bytes(range(251))*65, b'Z'*17):
        wire=encode_chunk(payload)
        assert len(wire)<=MAX_FRAME
        assert decode_chunk(wire)==payload
    assert encode_chunk(b'Z'*RAW_CHUNK)[0]==1
    assert encode_chunk(bytes(range(16)))[0]==0
    for blob in (b'', b'\x02hello', b'\x01not-zlib',
                 b'\x01'+zlib.compress(b'A'*(RAW_CHUNK+1)),
                 b'\x01'+zlib.compress(b'hi')+b'junk',
                 b'\x00'+b'X'*MAX_FRAME):
        with pytest.raises(PatchError):decode_chunk(blob)


def test_signed_original_payload_roundtrip_legacy_and_compressed():
    async def run(compress):
        c=Channel()
        originals=[]
        receiver=FrameReceiver(max_bytes=300000,
                verifier=lambda header: originals.append(header))
        received=[]
        c.sink=lambda item: (received.append(out) if (out:=receiver.feed(item)) is not None else None)
        payload=(b'FPAT1'+b'\x00'*70000+b'\xff\x09'*34567)
        def signer(size,digest):
            assert size==len(payload)
            assert digest==hashlib.sha256(payload).hexdigest()
            return 'signed-size-and-sha'
        sent=await transmit(c,payload,compress=compress,signer=signer)
        assert received==[payload]
        assert originals[0]['sig']=='signed-size-and-sha'
        assert originals[0].get('codec') == (CODEC if compress else None)
        assert sent==sum(len(frame) for frame in c.frames if isinstance(frame,bytes))
        if compress:
            assert sent<len(payload)*.5
        else:
            assert sent==len(payload)
        return c.frames
    a=asyncio.run(run(False));b=asyncio.run(run(True))
    assert len(a)>1 and len(b)>1


def test_frame_receiver_rejects_injected_bad_compressed_frames():
    r=FrameReceiver(max_bytes=10_000)
    payload=b'B'*5000
    r.feed(json.dumps(dict(v=1,type='start',id='ab',size=len(payload),
                           sha256=hashlib.sha256(payload).hexdigest(),codec=CODEC)))
    with pytest.raises(PatchError):
        r.feed(b'\x01'+zlib.compress(b'E'*10000))


def test_shard_roundtrip_compressed_without_hash_or_manifest_change(tmp_path):
    async def go():
        original=(b'example-snapshot-weights-\x00'*1500)
        digest=hashlib.sha256(original).hexdigest()
        src=tmp_path/'src'; dest=tmp_path/'dest'
        path=_blob_path(src,digest);path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(original)
        session=ShardSession(dest,tmp_path/'rx',defer_verify=True)
        session.remote_meta={'dummy':'test'}
        session.remote_hash='a'*64
        session.remote_iterator=None
        session.outstanding[digest]=len(original)
        c=Channel();c.sink=session.feed
        counts=[]
        await send_shard(c,src,digest,len(original),compress=True,on_bytes=counts.append)
        assert _blob_path(dest,digest).read_bytes()==original
        assert session.received_objects==1
        assert sum(counts)<len(original)
        start=json.loads(c.frames[0]);assert start['codec']==CODEC
        assert session.received_payload_bytes==len(original)
        # Re-run legacy mode for old v145-style peers.
        sess2=ShardSession(tmp_path/'legacy',tmp_path/'rx2',defer_verify=True)
        sess2.remote_meta={'dummy':'test'};sess2.remote_hash='a'*64
        sess2.outstanding[digest]=len(original)
        c2=Channel();c2.sink=sess2.feed
        await send_shard(c2,src,digest,len(original),compress=False)
        assert _blob_path(tmp_path/'legacy',digest).read_bytes()==original
        assert 'codec' not in json.loads(c2.frames[0])
    asyncio.run(go())


def test_adaptive_rate_probes_and_backoffs(monkeypatch):
    clock=[0.]
    monkeypatch.setattr('patchlib.p2p.time.monotonic',lambda:clock[0])
    limiter=AdaptiveBulkPacer(initial_mib=1, maximum_mib=8)
    original=limiter.bytes_per_second
    for i in range(3):
        clock[0]+=2.1
        for _ in range(10):limiter.feedback(buffered=0,waited=0)
    assert limiter.bytes_per_second>original
    healthy=limiter.bytes_per_second
    clock[0]+=3
    for _ in range(4):limiter.feedback(buffered=700000,waited=.5)
    assert limiter.bytes_per_second<healthy
    assert limiter.bytes_per_second>=.25*1024**2
    low=AdaptiveBulkPacer(maximum_mib=.5)
    assert low.bytes_per_second==.5*1024**2


def test_auto_rate_defaults_and_fixed_legacy_mode(monkeypatch):
    monkeypatch.delenv('KCIA_PATCH_RATE_MIB',raising=False)
    monkeypatch.setenv('KCIA_BULK_RATE_MAX_MIB','12')
    rate=bulk_rate('KCIA_PATCH_RATE_MIB')
    assert rate.auto and rate.max_bytes_per_second==12*1024**2
    monkeypatch.setenv('KCIA_PATCH_RATE_MIB','2.5')
    fixed=bulk_rate('KCIA_PATCH_RATE_MIB')
    assert isinstance(fixed,BulkPacer) and not hasattr(fixed,'auto')
    assert fixed.bytes_per_second==2.5*1024**2
    monkeypatch.setenv('KCIA_PATCH_RATE_MIB','auto')
    monkeypatch.setenv('KCIA_BULK_RATE_MAX_MIB','nan')
    with pytest.raises(ValueError):bulk_rate('KCIA_PATCH_RATE_MIB')


def test_compression_capability_is_signed_and_reset_on_reconnect(tmp_path,monkeypatch):
    from patchlib.elasticnet import ElasticNode, encode_control
    from patchlib.roomid import auto_identity
    class Fake:
        readyState='open'
        bufferedAmount=0
        def __init__(self):self.handlers={};self.sent=[]
        def on(self,event):
            def register(fn):self.handlers[event]=fn;return fn
            return register
        def send(self,msg):self.sent.append(msg)
        def close(self):
            self.readyState='closed'
            if 'close' in self.handlers:self.handlers['close']()
    async def run():
        a,sa,pa,_=auto_identity(tmp_path/'a.pem')
        b,sb,pb,_=auto_identity(tmp_path/'b.pem')
        node=ElasticNode('ws://localhost/ws','a'*32,origin=a,remote=b,genesis='0'*64,
                         signer=sa,public_key=pa,snapshot_store=tmp_path/'store',
                         snapshot_recv=tmp_path/'rx')
        ch=Fake();node._attach_channel(ch)
        ch.handlers['message'](encode_control(dict(type='hello',peer=b,genesis='0'*64,
                              counter=1,pub=pb,wire_compress_v1=True),sb))
        assert node.remote_supports_wire_compress
        assert node.snapshot_link.compress_outgoing
        ch.handlers['open']()
        offered=json.loads(ch.sent[0]);assert offered['wire_compress_v1'] is True
        ch.close()
        downgraded=Fake();node._attach_channel(downgraded)
        assert not node.remote_supports_wire_compress
        assert not node.snapshot_link.compress_outgoing
        downgraded.handlers['message'](encode_control(dict(type='hello',peer=b,
                              genesis='0'*64,counter=1,pub=pb),sb))
        assert not node.snapshot_link.compress_outgoing
        downgraded.close()
    asyncio.run(run())
