"""Prepared regressions; not executed in the static audit release."""
import asyncio

import pytest
from patchlib.core import PatchError
from patchlib import behavior_checkpoint_v82 as bc
from patchlib import trajectory_gossip_v82 as tr
from test_behavior_checkpoint_v82 import pair
from test_trajectory_gossip_v80 import sample


async def worker(fn):
    return await asyncio.to_thread(fn)


def rollout_for(gossip):
    data=sample();data['reward_mode']=gossip.reward_mode
    if gossip.reward_mode=='exact':data['reward']=0.
    return data


def test_page_batches_and_content_reuse(tmp_path,monkeypatch):
    *_,ma,mb,a,b=pair(tmp_path)
    try:
        calls=[]
        original=a.journal.append_many_async
        async def append(entries):
            calls.append(len(entries))
            return await original(entries)
        monkeypatch.setattr(a.journal,'append_many_async',append)
        blob=b'x'*(tr.PAGE_BYTES*9+1)
        async def scenario():
            frames=await a.local_responsive(rollout_for(a),checkpoint=blob,
                fanout_pages=2,model_worker=worker)
            assert calls==[8,2] and len(frames)==3
            assert a.journal.count()==11
            again=await a.local_responsive(rollout_for(a),checkpoint=blob,
                fanout_pages=2,model_worker=worker)
            assert calls==[8,2] and len(again)==1
            assert a.journal.count()==12
            assert a._checkpoint(a.self_id,tr.checkpoint_digest(blob),a.actor_epoch)==blob
        asyncio.run(scenario())
    finally:a.close();b.close();ma.close();mb.close()


def test_reindex_repairs_durable_batch_and_retry(tmp_path,monkeypatch):
    *_,ma,mb,a,b=pair(tmp_path)
    try:
        blob=b'x'*(tr.PAGE_BYTES*8+1)
        original=a._index_header
        def broken(*args):
            raise OSError('injected index failure')
        async def scenario():
            monkeypatch.setattr(a,'_index_header',broken)
            with pytest.raises(OSError,match='injected index failure'):
                await a.local_responsive(rollout_for(a),checkpoint=blob,model_worker=worker)
            assert a.journal.count()==8
            monkeypatch.setattr(a,'_index_header',original)
            a._reindex()
            assert a.journal.db.execute('SELECT COUNT(*) FROM v82_pages').fetchone()[0]==8
            await a.local_responsive(rollout_for(a),checkpoint=blob,model_worker=worker)
            assert a.journal.count()==10
            assert a._checkpoint(a.self_id,tr.checkpoint_digest(blob),a.actor_epoch)==blob
        asyncio.run(scenario())
    finally:a.close();b.close();ma.close();mb.close()


def test_capture_refuses_over_budget_before_serialization(tmp_path,monkeypatch):
    src,_,_,_,ma,mb,a,b=pair(tmp_path)
    try:
        monkeypatch.setattr(bc,'MAX_CHECKPOINT_BYTES',1)
        def fail(*args,**kwargs):
            pytest.fail('serialization must not run over raw payload budget')
        monkeypatch.setattr(bc,'safe_save',fail)
        monkeypatch.setattr(bc,'_tensor_digest',fail)
        with pytest.raises(PatchError,match='64MiB bound'):
            bc.capture(src)
    finally:a.close();b.close();ma.close();mb.close()


def test_capture_rejects_unreplayable_header(tmp_path,monkeypatch):
    src,_,_,_,ma,mb,a,b=pair(tmp_path)
    try:
        monkeypatch.setattr(bc,'safe_save',lambda *args,**kwargs:
            (1024*1024+1).to_bytes(8,'little')+b'x'*(1024*1024+1))
        with pytest.raises(PatchError,match='header exceeds replay bound'):
            bc.capture(src)
    finally:a.close();b.close();ma.close();mb.close()
