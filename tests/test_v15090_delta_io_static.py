"""Regression cases for the v150.90 static audit (no training required)."""
import hashlib
import os
import random
import zlib

import pytest

from patchlib import epoch_delta_archive_v15045 as delta
from patchlib import epoch_delta_carrier_v15048 as carrier
from patchlib.core import PatchError
from patchlib.shards import _blob_path, has_object, save_object


def test_safe_blob_checks_returned_bytes(tmp_path, monkeypatch):
    data=b'expected bytes'
    digest=save_object(tmp_path,data)
    monkeypatch.setattr(delta,'_checked_file',lambda *a: b'X'*len(data))
    with pytest.raises(PatchError):delta._safe_blob(tmp_path,digest,len(data))


def test_checked_file_rejects_symlink_and_oversize(tmp_path):
    p=tmp_path/'file';p.write_bytes(b'abc')
    with pytest.raises(PatchError):delta._checked_file(p,2)
    link=tmp_path/'link'
    try:link.symlink_to(p)
    except OSError:pytest.skip('symlinks not supported')
    with pytest.raises(PatchError):delta._checked_file(link,3)


def test_shard_check_rejects_trailing_data(tmp_path):
    data=b'abc';digest=save_object(tmp_path,data)
    _blob_path(tmp_path,digest).write_bytes(data+b'd')
    assert not has_object(tmp_path,digest,len(data))


def test_xor_encoding_bounded_and_lossless(monkeypatch):
    parent=random.Random(42).randbytes(1024*1024+17)
    target=parent[:-1]+bytes([parent[-1]^1])
    old=delta._xor_bytes; sizes=[]
    def bounded(a,b):
        sizes.append(len(a));return old(a,b)
    monkeypatch.setattr(delta,'_xor_bytes',bounded)
    mode,blob=delta._encode(target,parent)
    assert mode=='xor-zlib' and max(sizes)<=256*1024
    assert old(zlib.decompress(blob),parent)==target


def test_reused_shard_verification_without_full_read(tmp_path,monkeypatch):
    data=b'hello';digest=save_object(tmp_path,data)
    def forbidden(*a):raise AssertionError('unnecessary full shard read')
    monkeypatch.setattr(delta,'_safe_blob',forbidden)
    delta._verify_or_hydrate_record(tmp_path,tmp_path,digest,{'mode':'reuse','size':len(data)},None)


def test_carrier_budget_checked_before_object_write(tmp_path,monkeypatch):
    p=tmp_path/'file';p.write_bytes(b'x'*20)
    def forbidden(*a):raise AssertionError('oversized object must not be saved')
    monkeypatch.setattr(carrier,'save_object',forbidden)
    with pytest.raises(PatchError):carrier._file_specs(p,tmp_path,shard_bytes=8,max_bytes=19)


def test_hydration_checks_manifest_actually_published(tmp_path,monkeypatch):
    archive=tmp_path/'archive';archive.mkdir()
    (archive/'target.fmanifest').write_bytes(b'wrong manifest')
    monkeypatch.setattr(delta,'verified_certificate_chain',lambda *a:True)
    monkeypatch.setattr(delta,'verify_certified_delta',lambda **kw:{'manifest_sha256':hashlib.sha256(b'correct').hexdigest()})
    output=tmp_path/'target.fmanifest'
    with pytest.raises(PatchError):
        delta.hydrate_certified_delta(ledger=None,epoch=2,parent_manifest=None,parent_store=None,archive=archive,hydrate_store=tmp_path/'store',output_manifest=output)
    assert not output.exists()
