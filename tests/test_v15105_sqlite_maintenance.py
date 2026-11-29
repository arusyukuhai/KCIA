"""Regression cases for WAL maintenance and append-only repair cursors."""
import asyncio
import sqlite3
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from patchlib.elastic import EventJournal


def test_missing_prefix_advances_and_invalidates(tmp_path):
    j = EventJournal(tmp_path/'j.db', 'a'*64, min_free_mib=0)
    try:
        for seq in (1, 2, 4, 5):
            j.append('alice', seq, str(seq).encode())
        assert j.first_missing_seq('alice') == 3
        assert j.first_missing_seq('alice') == 3
        j.append('alice', 3, b'3')
        assert j.first_missing_seq('alice') == 6
        # A different connection's UPDATE/DELETE must invalidate the witness.
        db = sqlite3.connect(j.path)
        try:
            with db:
                db.execute("DELETE FROM events WHERE origin='alice' AND seq=2")
        finally:
            db.close()
        assert j.first_missing_seq('alice') == 2
    finally:
        j.close()


def test_missing_prefix_never_caches_rolled_back_rows(tmp_path):
    j = EventJournal(tmp_path/'j.db', 'b'*64, min_free_mib=0)
    try:
        j.append('alice', 1, b'1')
        j.append('alice', 3, b'3')
        assert j.first_missing_seq('alice') == 2
        j.db.execute("UPDATE events SET seq=2 WHERE origin='alice' AND seq=3")
        assert j.first_missing_seq('alice') == 3
        j.db.rollback()
        assert j.first_missing_seq('alice') == 2
    finally:
        j.close()


def test_wal_maintenance_does_not_truncate_incomplete_checkpoint(tmp_path, monkeypatch):
    j = object.__new__(EventJournal)
    j.path = tmp_path/'j.db'
    wal = Path(str(j.path)+'-wal')
    original = Path.stat
    monkeypatch.setattr(Path, 'stat', lambda self, *a, **kw:
                        SimpleNamespace(st_size=129*1024**2) if self == wal else original(self,*a,**kw))
    calls = []
    monkeypatch.setattr(j, 'passive_checkpoint', lambda: (0, 100, 5))
    monkeypatch.setattr(j, 'truncate_wal_if_idle', lambda: calls.append('truncate') or (0,0,0))
    assert j.maintain_wal() == (0,100,5)
    assert calls == []
    monkeypatch.setattr(j, 'passive_checkpoint', lambda: (0,100,100))
    assert j.maintain_wal() == (0,0,0)
    assert calls == ['truncate']


def test_maintenance_never_creates_missing_database(tmp_path):
    j = object.__new__(EventJournal)
    j.path = tmp_path/'missing.db'
    j.sync = 'FULL'
    for operation in (j.passive_checkpoint, j.truncate_wal_if_idle):
        with pytest.raises(sqlite3.OperationalError):
            operation()
        assert not j.path.exists()


def test_cancelled_read_holds_executor_slot_until_worker_exits(tmp_path, monkeypatch):
    async def run():
        j = EventJournal(tmp_path/'j.db', 'c'*64, min_free_mib=0)
        entered, release = threading.Event(), threading.Event()
        j._async_slots = asyncio.Semaphore(1)
        def blocked(*args):
            entered.set()
            assert release.wait(5)
            return None
        monkeypatch.setattr(j, '_get_worker', blocked)
        task = asyncio.create_task(j.get_async('alice', 1))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            assert j._async_slots.locked()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not j._async_slots.locked()
        finally:
            release.set()
            await asyncio.gather(task, return_exceptions=True)
            j.close()
    asyncio.run(run())
