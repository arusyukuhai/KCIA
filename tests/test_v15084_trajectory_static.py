"""Regression cases from the v150.84 static audit (not executed for release)."""
import hashlib
import sqlite3
from types import SimpleNamespace
import pytest
from patchlib.core import PatchError
from patchlib.elastic import EventJournal
from patchlib.trajectory_gossip_v80 import TrajectoryGossip, validate_rollout
from patchlib import trajectory_gossip_v82 as tr
from test_trajectory_gossip_v80 import sample, crypt


def test_need_after_long_prefix_and_gap():
    j=EventJournal.__new__(EventJournal)
    j.db=sqlite3.connect(':memory:')
    try:
        j.db.execute('CREATE TABLE events(origin TEXT,seq INTEGER,PRIMARY KEY(origin,seq))')
        j.db.executemany('INSERT INTO events VALUES(?,?)', [('alpha',i) for i in range(1,601) if i!=300])
        lane=TrajectoryGossip.__new__(TrajectoryGossip);lane.journal=j
        assert lane.need([['alpha',650]])==[('alpha',300)]
        j.db.execute('INSERT INTO events VALUES(?,?)',('alpha',300))
        assert lane.need([['alpha',650]],limit=2)==[('alpha',601),('alpha',602)]
    finally:j.db.close()


def test_pending_cursor_wraps_and_skips_receipts():
    lane=tr.LohaVerifiedTrajectoryGossip.__new__(tr.LohaVerifiedTrajectoryGossip)
    db=sqlite3.connect(':memory:');lane.journal=SimpleNamespace(db=db)
    try:
        db.execute('CREATE TABLE v82_rollouts(origin TEXT,seq INTEGER,PRIMARY KEY(origin,seq))')
        db.execute('CREATE TABLE trajectory_applied(origin TEXT,seq INTEGER,PRIMARY KEY(origin,seq))')
        db.executemany('INSERT INTO v82_rollouts VALUES(?,?)',[('alpha',i) for i in range(1,7)])
        db.execute('INSERT INTO trajectory_applied VALUES(?,?)',('alpha',5))
        lane._pending_cursor=None
        assert lane._pending_keys(4)==[('alpha',i) for i in range(1,5)]
        lane._pending_cursor=('alpha',4)
        assert lane._pending_keys(4)==[('alpha',6)]
        lane._pending_cursor=('alpha',6)
        assert lane._pending_keys(4)==[('alpha',i) for i in range(1,5)]
    finally:db.close()


def test_large_integer_in_rollout_is_protocol_error():
    data=sample();data['behavior_logp']=[-10**1000,-2.]
    with pytest.raises(PatchError,match='probabilities'):validate_rollout(data)
    data=sample();data['reward']=10**1000
    with pytest.raises(PatchError,match='reward'):validate_rollout(data)


def test_page_helper_preserves_public_wire():
    blob=b'x'*(tr.PAGE_BYTES+13);sign,_=crypt()
    args=('alpha',2,'a'*64,'b'*64,blob,1,sign)
    assert tr.page_wire(*args)==tr._page_wire(*args,hashlib.sha256(blob).hexdigest())


def test_local_hash_once_and_limits_only_speculative_frames(tmp_path,monkeypatch):
    from test_behavior_checkpoint_v82 import pair
    _,_,_,_,ma,mb,a,b=pair(tmp_path)
    try:
        blob=b'x'*(tr.PAGE_BYTES*4+13)
        calls=[];real=tr.checkpoint_digest
        def counted(data):
            calls.append(len(data));return real(data)
        monkeypatch.setattr(tr,'checkpoint_digest',counted)
        data=sample();data['reward_mode']=a.reward_mode
        if a.reward_mode=='exact':data['reward']=0.
        frames=a.local(data,checkpoint=blob,fanout_pages=2)
        assert calls==[len(blob)]
        assert len(frames)==3 and frames[-1].startswith(tr.TR_MAGIC)
        assert a.journal.count()==6
        assert a._checkpoint(a.self_id,real(blob),a.actor_epoch)==blob
    finally:a.close();b.close();ma.close();mb.close()
