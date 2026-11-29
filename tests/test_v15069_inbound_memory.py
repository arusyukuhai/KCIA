"""v150.69 regressions: receive-side allocation, isolation and RTC lifecycle."""
import asyncio
import gc
import hashlib
import random
import struct
import weakref
import zlib
from types import SimpleNamespace

import pytest

from patchlib.aggregate_wire import HEADER, MAGIC, pack_aggregate, unpack_aggregate
from patchlib.async_ingest import AsyncInboundPipeline
from patchlib.core import PatchError
from patchlib.p2p import WINDOW, wait_send_window


def frame(raw, n=2, *, suffix=b'', raw_len=None, digest=None):
    packed = zlib.compress(raw, level=3) + suffix
    return HEADER.pack(MAGIC, n, len(raw) if raw_len is None else raw_len,
                       len(packed), hashlib.sha256(raw).digest() if digest is None else digest) + packed


def raw_events(events):
    return b''.join(struct.pack('!I', len(e)) + e for e in events)


@pytest.mark.parametrize('random_data', [False, True])
def test_streamed_aggregate_crosses_length_prefix_boundary(random_data):
    rng = random.Random(137)
    # First length prefix of the following event is split across 256 KiB blocks.
    size = 256 * 1024 - 6
    payload = rng.randbytes(size - 6) if random_data else b'x' * (size - 6)
    events = [b'FPEL1\0' + payload, b'FPEL1\0' + b'z' * 800_003,
              b'FPEL1\0' + rng.randbytes(1024)]
    cap = 2 * 1024 * 1024
    old_wire = frame(raw_events(events), n=len(events))
    assert unpack_aggregate(old_wire, max_bytes=cap) == events
    assert pack_aggregate(events, max_bytes=cap) == old_wire


@pytest.mark.parametrize('kind', ['duplicate', 'trailing', 'short', 'size', 'checksum', 'zlib-tail', 'zlib-truncated', 'extra-output', 'wrong-magic'])
def test_streamed_decoder_rejects_malformed_frames(kind):
    a, b = b'FPEL1\0' + b'x' * 400_000, b'FPEL1\0' + b'y' * 500_000
    raw = raw_events([a, b]); kwargs = {}
    if kind == 'duplicate': raw = raw_events([a, a])
    if kind == 'trailing': raw += b'x'
    if kind == 'short': raw = raw[:-1]
    if kind == 'size': raw = raw[:len(a)+4] + struct.pack('!I', 9_000_000) + b
    if kind == 'checksum': kwargs['digest'] = b'\0' * 32
    if kind == 'zlib-tail': kwargs['suffix'] = zlib.compress(b'extra')
    if kind == 'extra-output': kwargs['raw_len'] = len(raw)-1
    if kind == 'wrong-magic': raw = raw_events([a, b'badbad'])
    wire = frame(raw, **kwargs)
    if kind == 'zlib-truncated':
        magic,n,size,clen,digest = HEADER.unpack_from(wire)
        wire = HEADER.pack(magic,n,size,clen-1,digest) + wire[HEADER.size:-1]
    with pytest.raises(PatchError):
        unpack_aggregate(wire, max_bytes=2 * 1024 * 1024)


def test_worker_releases_prepared_tensors_and_wire_before_next_receive(monkeypatch):
    class Prepared: pass
    refs = []
    class Engine:
        max_wire_bytes = 1024*1024
        self_id = 'self'
        applied = set()
        adapter = SimpleNamespace(model=None)
        def _check(self, wire):
            from patchlib.elastic import EventInfo
            parts = Prepared()
            refs.append(weakref.ref(parts))
            return EventInfo('other', 1, hashlib.sha256(wire).hexdigest(), 1), parts
        def mixing_weight(self, info): return 1.
        def _apply_checked(self, info, parts): pass
    async def noop(*args, **kwargs): pass
    async def run():
        engine = Engine()
        engine.journal = SimpleNamespace(append_async=noop)
        async def apply(fn,*args,**kwargs): fn(*args)
        monkeypatch.setattr('patchlib.async_ingest.model_task', apply)
        p = AsyncInboundPipeline(engine, noop)
        p.start()
        try:
            assert p.submit('relay', b'example')
            await p.drain()
            await asyncio.sleep(0)
            gc.collect()
            assert len(refs)==1 and refs[0]() is None
            assert 'wire' not in p.task.get_coro().cr_frame.f_locals
            assert p.pending_bytes == 0
        finally: await p.stop()
    asyncio.run(run())


def test_quarantine_rechecks_already_queued_events():
    async def run():
        attempts = []
        def bad(wire):
            attempts.append(wire)
            raise PatchError('bad wire')
        async def committed(*args): raise AssertionError('invalid commit')
        pipe = AsyncInboundPipeline(SimpleNamespace(_check=bad,max_wire_bytes=4096),committed)
        pipe.start()
        try:
            for i in range(8): assert pipe.submit('relay', bytes([i]))
            await pipe.drain()
            assert len(attempts)==3
            assert pipe.quarantine.dropped==5 and pipe.pending_bytes==0
        finally: await pipe.stop()
    asyncio.run(run())


def test_cached_identity_conflict_inside_aggregate_is_rejected_before_commit():
    from patchlib.elastic import EventInfo
    async def run():
        a,b = b'first',b'conflicting'
        old = EventInfo('other',1,hashlib.sha256(a).hexdigest(),1)
        new = EventInfo('other',1,hashlib.sha256(b).hexdigest(),1)
        async def reject_journal(*args):
            raise PatchError('equivocation: different signed events with same origin/seq')
        engine = SimpleNamespace(_check=lambda w:(new,None), self_id='self',
                                 mixing_weight=lambda info:1.,
                                 journal=SimpleNamespace(append_many_async=reject_journal))
        async def committed(*args): raise AssertionError('must not ACK conflict')
        pipe=AsyncInboundPipeline(engine,committed)
        pipe._recent[hashlib.sha256(a).digest()] = old
        await pipe._ingest_aggregate('relay',[a,b])
        assert pipe.quarantine.rejected==1
    asyncio.run(run())


def test_cancelled_drain_cleans_join_waiter_without_killing_worker():
    from patchlib.elastic import EventInfo
    async def run():
        entered=asyncio.Event(); release=asyncio.Event()
        async def hold(*args): entered.set(); await release.wait()
        p=AsyncInboundPipeline(SimpleNamespace(max_wire_bytes=4096),hold)
        # Exercise the actual worker via the authenticated duplicate hot path.
        wire=b'x'
        p._recent[hashlib.sha256(wire).digest()] = EventInfo('other',1,'a'*64,1)
        p.start()
        try:
            p.submit('relay', wire); await entered.wait()
            drain=asyncio.create_task(p.drain())
            await asyncio.sleep(0); await asyncio.sleep(0)
            drain.cancel()
            with pytest.raises(asyncio.CancelledError): await drain
            assert not p.task.done()
            assert not any(t.get_coro().__qualname__=='Queue.join' for t in asyncio.all_tasks())
            release.set(); await p.drain()
        finally: release.set(); await p.stop()
    asyncio.run(run())


def test_one_shot_sctp_listener_can_already_be_removed():
    class Channel:
        readyState='open'; bufferedAmount=WINDOW+1
        def once(self,name,fn): self.cb=fn
        def remove_listener(self,name,fn):
            if self.cb is None: raise KeyError(name)
            self.cb=None
    async def run():
        ch=Channel()
        async def drain():
            await asyncio.sleep(.01)
            cb=ch.cb; ch.cb=None; ch.bufferedAmount=0; cb()
        await asyncio.gather(wait_send_window(ch),drain())
    asyncio.run(run())
