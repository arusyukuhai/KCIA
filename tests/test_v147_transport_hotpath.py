"""v147 hot-path regressions: exact bytes, fair scheduling, safe shard store."""
import asyncio
import hashlib
import io
import json
import os
import time

import pytest

from patchlib.core import PatchError
from patchlib.p2p import WINDOW, FrameReceiver, transmit, wait_send_window
from patchlib.wire_chunks import AdaptiveChunkEncoder, RAW_CHUNK, decode_chunk
from patchlib.shards import _blob_path, put_object, save_object


def test_frame_receiver_streams_through_bytesio_without_final_full_copy():
    raw = (b'opaque-signed-weights' * (200000)) + b'END'
    r = FrameReceiver(max_bytes=len(raw))
    assert isinstance(r.data, io.BytesIO)
    head = dict(v=1, type='start', id='signed', size=len(raw),
                sha256=hashlib.sha256(raw).hexdigest())
    assert r.feed(json.dumps(head)) is None
    for offset in range(0, len(raw), 16384):
        r.feed(raw[offset:offset + 16384])
    assert r.received == len(raw)
    assert r.feed(json.dumps(dict(v=1, type='end', id='signed'))) == raw
    assert r.received == 0
    assert isinstance(r.data, io.BytesIO)


def test_frame_receiver_still_rejects_oversize_and_wrong_hash():
    r = FrameReceiver(max_bytes=100)
    r.feed(json.dumps(dict(v=1, type='start', id='bad', size=3,
                           sha256=hashlib.sha256(b'foo').hexdigest())))
    with pytest.raises(PatchError, match='exceeds announced size'):
        r.feed(b'four')
    r = FrameReceiver(max_bytes=100)
    r.feed(json.dumps(dict(v=1, type='start', id='bad', size=3,
                           sha256=hashlib.sha256(b'foo').hexdigest())))
    r.feed(b'bar')
    with pytest.raises(PatchError, match='checksum mismatch'):
        r.feed(json.dumps(dict(v=1, type='end', id='bad')))


def test_adaptive_chunk_encoder_skips_random_but_recovers_when_content_changes():
    encoder = AdaptiveChunkEncoder()
    raw_random = os.urandom(RAW_CHUNK * 48)
    random_frames=[]
    for off in range(0, len(raw_random), RAW_CHUNK):
        part = raw_random[off:off + RAW_CHUNK]
        wire = encoder.encode(part)
        assert decode_chunk(wire) == part
        random_frames.append(wire)
    assert encoder.bypassed >= 20
    assert encoder.probes < 20
    assert all(frame[0] == 0 for frame in random_frames)
    # The phase switch is bounded by the periodic probe. Old peer decoders
    # need no changes because each frame carries its own one-byte codec flag.
    compressible=[]
    for _ in range(24):
        wire = encoder.encode(b'Z' * RAW_CHUNK)
        assert decode_chunk(wire) == b'Z' * RAW_CHUNK
        compressible.append(wire)
    assert any(frame[0] == 1 for frame in compressible)


def test_sctp_low_water_wakes_at_actual_window():
    class SCTP:
        readyState='open'
        bufferedAmount=WINDOW + 16384
        bufferedAmountLowThreshold=0
        def __init__(self):self.events={}
        def once(self,k,callback):self.events[k]=callback
        def remove_listener(self,k,callback):
            if self.events.get(k) is callback:self.events.pop(k)
        def drain(self):
            old=self.bufferedAmount
            self.bufferedAmount=WINDOW-1
            if old > self.bufferedAmountLowThreshold >= self.bufferedAmount:
                self.events.get('bufferedamountlow',lambda:None)()
    async def exercise():
        channel=SCTP()
        async def drain():
            await asyncio.sleep(.015)
            channel.drain()
        start=time.monotonic()
        await asyncio.gather(wait_send_window(channel), drain())
        assert time.monotonic()-start < .18  # original v146 waits .25 s
        assert not channel.events
    asyncio.run(exercise())


def test_unpaced_sender_still_yields_to_ice_and_gui_events():
    class Channel:
        readyState='open'
        bufferedAmount=0
        def __init__(self):self.frames=[]
        def send(self,m):self.frames.append(m)
    async def exercise():
        ch=Channel()
        observed=[]
        async def heartbeat():
            # Wait for actual transfer start, not the preflight SHA thread.
            while not ch.frames:
                await asyncio.sleep(0)
            await asyncio.sleep(0)
            observed.append(len(ch.frames))
        hb=asyncio.create_task(heartbeat())
        raw=b'FPEL1\0' + os.urandom(2 * 1024 * 1024)
        await transmit(ch,raw,max_bytes=len(raw),compress=False)
        await hb
        assert observed and 0 < observed[0] < len(ch.frames)
    asyncio.run(exercise())


def test_snapshot_shard_hashing_once_and_corrupt_cache_repaired(tmp_path, monkeypatch):
    import patchlib.shards as shards
    raw=os.urandom(64*1024)
    calls=[]
    real_sha=shards._sha
    def counted(data):
        calls.append(len(data))
        return real_sha(data)
    monkeypatch.setattr(shards, '_sha', counted)
    digest=save_object(tmp_path,raw)
    assert calls==[len(raw)]
    path=_blob_path(tmp_path,digest)
    assert path.read_bytes() == raw
    # Existing shard objects are rehashed, not trusted on path existence.
    path.write_bytes(b'X' * len(raw))
    assert save_object(tmp_path,raw)==digest
    assert path.read_bytes()==raw
    with pytest.raises(PatchError,match='hash/size'):
        put_object(tmp_path,digest,b'X'*len(raw))
