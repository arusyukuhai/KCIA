"""Regression: outgoing offer must have all blobs, and correct source store."""
import asyncio
from pathlib import Path
import pytest
from torch import nn

from patchlib.core import PatchError, UniversalAdapter
from patchlib.roomid import auto_identity
from patchlib.shards import export_state_sharded, read_manifest, shard_map, _blob_path, verify_shards
from patchlib.snapshot_offer_repair_v15014 import offer_is_complete
from patchlib.snapshot_live import LiveSnapshotLink


class FakeChannel:
    def __init__(self):
        self.readyState='open'
        self.bufferedAmount=0
        self.other=None
        self.handlers={}
    def on(self, name):
        def deco(fn):
            self.handlers[name]=fn
            return fn
        return deco
    def send(self, data):
        asyncio.get_running_loop().call_soon(self.other.handlers['message'], data)
    def close(self):
        if self.readyState=='closed': return
        self.readyState='closed'
        if self.handlers.get('close'):
            self.handlers['close']()


def build_manifest(tmp_path):
    peer, signer, _, verifier = auto_identity(tmp_path/'key.pem')
    model = nn.Sequential(nn.Linear(9, 17), nn.Linear(17, 3))
    adapter = UniversalAdapter(model,'toy','r1',kind='loha',rank=2)
    store=tmp_path/'outgoing'
    manifest=tmp_path/'offer.fmanifest'
    def export():
        return export_state_sharded(model, store, manifest, model_id='toy',
            revision='r1',peer_id=peer,adapter=adapter,shard_bytes=64*1024)
    export()
    return store,manifest,export,signer,verifier


def test_reuse_rejects_orphan_manifest_and_rebuild_revalidates(tmp_path):
    store,manifest,export,_,_=build_manifest(tmp_path)
    assert offer_is_complete(manifest,store,32*1024**2)
    obj=shard_map(read_manifest(manifest))
    digest=next(iter(obj))
    _blob_path(store,digest).unlink()  # simulate outgoing GC leaving stale manifest
    assert not offer_is_complete(manifest,store,32*1024**2)
    export()  # same model, atomic manifest replacement, re-populate objects
    assert offer_is_complete(manifest,store,32*1024**2)


def test_reuse_rejects_hash_corruption_and_refuses_symlink(tmp_path):
    store,manifest,export,_,_=build_manifest(tmp_path)
    obj=shard_map(read_manifest(manifest))
    digest=next(iter(obj))
    path=_blob_path(store,digest)
    data=path.read_bytes()
    path.write_bytes(bytes([data[0] ^ 0xFF]) + data[1:])
    assert not offer_is_complete(manifest,store,32*1024**2)
    export()
    assert offer_is_complete(manifest,store,32*1024**2)
    symlink=tmp_path/'link.fmanifest'
    symlink.symlink_to(manifest)
    with pytest.raises(PatchError,match='symlink'):
        offer_is_complete(symlink,store,32*1024**2)


def test_certified_received_shards_use_explicit_incoming_store(tmp_path):
    async def scenario():
        source_store,manifest,_,signer,verify=build_manifest(tmp_path)
        # Mimic a full-holder re-serving a certified received manifest:
        # private outgoing storage is intentionally empty.
        private=tmp_path/'private-offer-store'
        sender=LiveSnapshotLink(tmp_path/'incoming-objects',tmp_path/'sender-cache',
                               32*1024**2,lambda: verify,outgoing_store=private)
        receiver=LiveSnapshotLink(tmp_path/'recv',tmp_path/'receiver-cache',
                                 32*1024**2,lambda: verify)
        a,b=FakeChannel(),FakeChannel()
        a.other,b.other=b,a
        sender.attach(a);receiver.attach(b)
        sender.on_authenticated(signer)
        sender.offer(manifest,signer,store=source_store)
        try:
            completed=await asyncio.wait_for(receiver.completed.get(),timeout=8)
            assert completed.is_file()
            assert sender.outgoing_store==source_store
            verify_shards(read_manifest(completed),receiver.store)
        finally:
            a.close();b.close();await asyncio.sleep(0)
    asyncio.run(scenario())
