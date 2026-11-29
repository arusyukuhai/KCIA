"""Prepared regression tests: immutable offer and auxiliary journal boundaries."""
import asyncio
import hashlib
import threading
from types import SimpleNamespace

import pytest

from patchlib.core import PatchError
from patchlib.snapshot_live import LiveSnapshotLink, prepare_snapshot_offer
from patchlib.trajectory_gossip_v82 import LohaVerifiedTrajectoryGossip
from test_v15014_snapshot_offer_integrity import build_manifest


def test_prepared_offer_matches_verified_digest(tmp_path):
    store,path,_,_,_=build_manifest(tmp_path)
    raw,meta,digest,objects=prepare_snapshot_offer(path,store,32*1024**2,verify_objects=True)
    assert hashlib.sha256(raw).hexdigest()==digest
    assert digest==hashlib.sha256(path.read_bytes()).hexdigest()
    assert objects and meta['tensors']
    with pytest.raises(PatchError,match='digest mismatch'):
        prepare_snapshot_offer(path,store,32*1024**2,expected_digest='0'*64)
    with pytest.raises(PatchError,match='semantic mismatch'):
        prepare_snapshot_offer(path,store,32*1024**2,expected_semantic='0'*64)


def test_prepared_offer_rejects_replaced_connection(tmp_path):
    async def scenario():
        store,path,_,sign,verify=build_manifest(tmp_path)
        link=LiveSnapshotLink(store,tmp_path/'recv',32*1024**2,lambda:verify)
        link.channel=object();link.connected.set()
        token=link.offer_token()
        prepared=await link.prepare_offer(path,verify_objects=True)
        link.channel=object()
        with pytest.raises(PatchError,match='connection changed'):
            link.publish_prepared_offer(prepared,sign,token=token)
        assert link.outbox.empty() and link.session.local_data is None
    asyncio.run(scenario())


def fake_receiver(append, verify, index):
    gossip=object.__new__(LohaVerifiedTrajectoryGossip)
    gossip.journal=SimpleNamespace(append_async=append)
    gossip._verified_header=verify
    gossip._check_ingest=lambda is_page,h:None
    gossip._index_header=index
    return gossip


def test_trajectory_verification_offloop_and_index_on_owner():
    async def scenario():
        owner=threading.get_ident();calls=[]
        def verify(wire):
            assert threading.get_ident()!=owner
            calls.append('verify');return {'origin':'alpha','seq':1}
        async def append(origin,seq,wire):
            assert threading.get_ident()==owner
            calls.append('append');return True
        def index(is_page,h,origin,seq):
            assert threading.get_ident()==owner and is_page
            calls.append('index')
        gossip=fake_receiver(append,verify,index)
        assert await gossip.ingest_responsive(b'KCP82\0test')
        assert calls==['verify','append','index']
    asyncio.run(scenario())


def test_trajectory_cancel_does_not_skip_index():
    async def scenario():
        started,release=asyncio.Event(),asyncio.Event();calls=[]
        async def append(*args):
            started.set();await release.wait();calls.append('append');return True
        gossip=fake_receiver(append,lambda w:{'origin':'alpha','seq':1},
                             lambda *a:calls.append('index'))
        task=asyncio.create_task(gossip.ingest_responsive(b'KCP82\0test'))
        await started.wait()
        try:
            task.cancel();await asyncio.sleep(0)
            assert not task.done() and calls==[]
        finally:release.set()
        with pytest.raises(asyncio.CancelledError):await task
        assert calls==['append','index']
    asyncio.run(scenario())
