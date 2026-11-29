"""Regression cases from source review; designed for later execution."""
import asyncio
import hashlib
import threading
from types import SimpleNamespace

import pytest

from patchlib.core import PatchError
from patchlib.snapshot_live import LiveSnapshotLink
from patchlib.shardp2p import ShardSession, ctrl
from patchlib.async_ingest import AsyncInboundPipeline


def test_offer_ack_is_independent_of_receive_reset(tmp_path, monkeypatch):
    import patchlib.snapshot_live as module
    path = tmp_path / 'manifest'
    path.write_bytes(b'placeholder')
    monkeypatch.setattr(module, 'read_manifest', lambda *a, **k: {'tensors': []})
    monkeypatch.setattr(module, 'manifest_bytes', lambda m: b'new')
    link = LiveSnapshotLink(tmp_path/'store', tmp_path/'recv', 2**20, lambda: None)
    link.session.local_data = b'old'
    link.session.acked_local = True
    link.session.remote_complete = True
    assert link.reset_receiver()
    assert link.session.acked_local
    link.offer(path, None)
    assert not link.session.acked_local
    with pytest.raises(PatchError, match='awaiting completion'):
        link.offer(path, None)


def test_invalid_need_item_fails_as_protocol_error(tmp_path):
    s = ShardSession(tmp_path/'store', tmp_path/'recv')
    s.local_meta = {'tensors': []}
    s.local_hash = 'a'*64
    with pytest.raises(PatchError, match='invalid shard request hash'):
        s.feed(ctrl('need', manifest=s.local_hash, hashes=[{}]))


def test_close_releases_partial_manifest(tmp_path):
    s = ShardSession(tmp_path/'store', tmp_path/'recv')
    data = b'abc'
    s.feed(ctrl('manifest-start', size=len(data), sha256=hashlib.sha256(data).hexdigest()))
    s.feed(data[:2])
    buffer = s.raw
    s.close()
    assert buffer.closed and s.raw is None and s.head is None and s.sha is None
    assert s.reading is None


def test_cache_scan_offloop_and_requests_corrupt_shards(tmp_path, monkeypatch):
    import patchlib.snapshot_live as module
    async def run():
        main = threading.get_ident()
        calls = []
        def check(store, digest, size):
            calls.append(threading.get_ident())
            return digest == 'a'*64
        monkeypatch.setattr(module, 'has_object', check)
        link = LiveSnapshotLink(tmp_path/'store', tmp_path/'recv', 2**20, lambda: None)
        channel = SimpleNamespace(readyState='open')
        link.channel = channel
        s = link.session
        s.remote_meta = {'tensors': []}
        s.remote_hash = 'c'*64
        s.remote_iterator = iter([('a'*64, 42), ('b'*64, 43)])
        await link._scan_receiver(channel, s)
        assert calls and all(t != main for t in calls)
        assert s.reused_objects == 1 and s.outstanding == {'b'*64: 43}
        assert s.remote_iterator is None and s.requested_payload_bytes == 43
        assert 'b'*64 in link.outbox.get_nowait()[1]
    asyncio.run(run())


def test_stopped_pipeline_releases_unprocessed_queue(tmp_path):
    async def run():
        async def noop(*args): pass
        async def stalled(*args): await asyncio.Event().wait()
        p = AsyncInboundPipeline(SimpleNamespace(max_wire_bytes=2**20), noop)
        p._ingest_one = stalled
        p.start()
        assert p.submit('p', b'a'*100)
        assert p.submit('p', b'b'*100)
        await asyncio.sleep(0)
        await p.stop(drain_timeout=0.01)
        assert p.queue.empty() and p.pending_bytes == 0
        await asyncio.wait_for(p.queue.join(), timeout=0.1)
    asyncio.run(run())
