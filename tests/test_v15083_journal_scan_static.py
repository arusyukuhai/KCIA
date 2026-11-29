"""Regression cases for v150.83 (authored during static audit)."""
import sqlite3
import pytest

from patchlib.elastic import EventJournal
from patchlib import shards
from patchlib.core import PatchError


def _insert(db, rowid, origin, seq):
    db.execute('INSERT INTO events(rowid,origin,seq,digest,wire,wire_len) '
               'VALUES(?,?,?,?,?,?)', (rowid,origin,seq,'0'*64,b'',0))


def test_inventory_keyset_preserves_order_across_rowid_holes(tmp_path):
    j=EventJournal(tmp_path/'events.db','0'*64,min_free_mib=0)
    try:
        with j.db:
            for rowid,origin,seq in [(1,'a',2),(9,'b',1),(14,'a',5)]:
                _insert(j.db,rowid,origin,seq)
        first,done,cursor=j.inventory_after(0,2)
        assert not done and cursor==9
        second,done,cursor=j.inventory_after(cursor,2)
        assert done and cursor==14
        assert first+second==j.inventory(0,96)[0]
        assert j.inventory_after(cursor,2)==([],True,14)
    finally:j.close()


def test_frontiers_refresh_and_do_not_expose_cached_rows(tmp_path):
    j=EventJournal(tmp_path/'events.db','0'*64,min_free_mib=0)
    try:
        assert j.frontiers()==[]
        with j.db:
            _insert(j.db,1,'b',4);_insert(j.db,2,'a',2);_insert(j.db,3,'a',6)
        result=j.frontiers()
        assert result==[['a',6],['b',4]]
        result[0][1]=999
        assert j.frontiers()==[['a',6],['b',4]]
        with sqlite3.connect(j.path) as other:
            _insert(other,4,'c',1)
        assert j.frontiers()==[['a',6],['b',4],['c',1]]
        j.db.execute('DELETE FROM events WHERE origin=?',('a',))
        assert j.frontiers()==[['b',4],['c',1]]
        j.db.rollback()
        assert j.frontiers()==[['a',6],['b',4],['c',1]]
    finally:j.close()


def test_manifest_rejects_oversized_file_before_parse(tmp_path,monkeypatch):
    p=tmp_path/'large.shards.json';p.write_bytes(b'x'*33)
    monkeypatch.setattr(shards,'MAX_SHARD_MANIFEST',32)
    with pytest.raises(PatchError,match='too large'):
        shards.read_manifest(p)


def test_semantic_manifest_helper_matches_canonical_identity():
    import hashlib
    from patchlib.state import semantic_state_manifest_sha256
    from patchlib.core import _canonical_json
    spec={'name':'weight','dtype':'torch.float32','shape':[2],'sha256':'a'*64}
    meta={'model_id':'model','revision':'revision','tensors':[dict(spec,entry='unused')],'peer_id':'peer'}
    expected=hashlib.sha256(_canonical_json({'model_id':'model','revision':'revision','tensors':[spec]})).hexdigest()
    assert semantic_state_manifest_sha256(meta)==expected
