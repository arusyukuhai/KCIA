"""Prepared regressions; intentionally not executed in this static release."""
import asyncio
import threading

import pytest
import torch
from patchlib.core import PatchError
from patchlib import trajectory_gossip_v82 as tr
from test_behavior_checkpoint_v82 import pair
from test_trajectory_gossip_v80 import sample


async def worker(fn):
    return await asyncio.to_thread(fn)


def test_local_responsive_publishes_bounded_pages_and_owner_index(tmp_path,monkeypatch):
    *_,ma,mb,a,b=pair(tmp_path)
    try:
        owner=threading.get_ident()
        sign=a.signer
        index=a._index_header
        def checked_sign(*args):
            assert threading.get_ident()!=owner
            return sign(*args)
        def checked_index(*args):
            assert threading.get_ident()==owner
            return index(*args)
        monkeypatch.setattr(a,'signer',checked_sign)
        monkeypatch.setattr(a,'_index_header',checked_index)
        data=sample();data['reward_mode']=a.reward_mode
        if a.reward_mode=='exact':data['reward']=0.
        blob=b'x'*(tr.PAGE_BYTES*3+5)
        frames=asyncio.run(a.local_responsive(data,checkpoint=blob,fanout_pages=1,model_worker=worker))
        assert len(frames)==2 and frames[-1].startswith(tr.TR_MAGIC)
        assert a.journal.count()==5
        assert a._checkpoint(a.self_id,tr.checkpoint_digest(blob),a.actor_epoch)==blob
        assert a.pending()==[]
    finally:a.close();b.close();ma.close();mb.close()


def test_local_responsive_cancel_waits_for_receipt(tmp_path,monkeypatch):
    *_,ma,mb,a,b=pair(tmp_path)
    try:
        async def scenario():
            started,release=asyncio.Event(),asyncio.Event()
            original=a.journal.append_async
            async def append(*args,**kwargs):
                if args[2].startswith(tr.TR_MAGIC):
                    started.set();await release.wait()
                return await original(*args,**kwargs)
            monkeypatch.setattr(a.journal,'append_async',append)
            data=sample();data['reward_mode']=a.reward_mode
            if a.reward_mode=='exact':data['reward']=0.
            task=asyncio.create_task(a.local_responsive(data,checkpoint=b'x',model_worker=worker))
            await started.wait()
            try:
                task.cancel();await asyncio.sleep(0)
                assert not task.done()
                task.cancel();await asyncio.sleep(0)
                assert not task.done()
            finally:release.set()
            with pytest.raises(asyncio.CancelledError):await task
            assert a.pending()==[] and a.journal.count()==2
        asyncio.run(scenario())
    finally:a.close();b.close();ma.close();mb.close()


def test_responsive_replay_missing_pages_and_exactly_once(tmp_path):
    src,asrc,dst,adst,ma,mb,a,b=pair(tmp_path)
    try:
        ma.ppo_loss(src,torch.device('cpu'))
        frames=a.local(ma.export_rollout_v80(),checkpoint=ma.cached['behavior_checkpoint_v82'])
        async def scenario():
            b.ingest(frames[-1])
            assert await b.apply_pending_responsive(dst,torch.device('cpu'),model_worker=worker)==0
            for frame in frames[:-1]:b.ingest(frame)
            steps=mb.critic_steps
            assert await b.apply_pending_responsive(dst,torch.device('cpu'),model_worker=worker)==1
            assert mb.critic_steps==steps+1
            assert await b.apply_pending_responsive(dst,torch.device('cpu'),model_worker=worker)==0
        asyncio.run(scenario())
    finally:a.close();b.close();ma.close();mb.close()


def test_responsive_replay_restores_after_failed_receipt(tmp_path,monkeypatch):
    src,asrc,dst,adst,ma,mb,a,b=pair(tmp_path)
    try:
        ma.ppo_loss(src,torch.device('cpu'))
        for frame in a.local(ma.export_rollout_v80(),checkpoint=ma.cached['behavior_checkpoint_v82']):b.ingest(frame)
        before=b._snapshot()
        original=b._persist_state
        def fail_receipt(state,receipt=None):
            if receipt is not None:raise OSError('injected receipt failure')
            original(state,receipt)
        monkeypatch.setattr(b,'_persist_state',fail_receipt)
        with pytest.raises(OSError,match='injected receipt failure'):
            asyncio.run(b.apply_pending_responsive(dst,torch.device('cpu'),model_worker=worker))
        assert b._snapshot()==before and len(b.pending())==1
    finally:a.close();b.close();ma.close();mb.close()
