"""Safeguards for certified parent lookup, signed control and private delta GC."""
from __future__ import annotations
import shutil
from types import SimpleNamespace
import pytest

from patchlib.core import PatchError
from patchlib.epoch_delta_live_v15048 import DeltaRetention,parent_location
from patchlib.live_generation_transport import validate_control
from test_v15047_delta_first_quorum import setting, export


def test_parent_lookup_requires_exact_quorum_certified_full_manifest(setting,tmp_path):
    s=setting
    found=parent_location(s['ledgers']['bob'],2,
       views_root=tmp_path/'views',incoming=s['parent_manifest'].parent,
       snapshot_store=s['parent_store'])
    assert found is not None
    assert found[0].read_bytes()==s['parent_manifest'].read_bytes()
    assert parent_location(s['ledgers']['bob'],3,views_root=tmp_path/'views',
            incoming=s['parent_manifest'].parent,snapshot_store=s['parent_store']) is None


def test_delta_request_frame_is_strictly_validated():
    good={'epoch':2,'manifest':'a'*64}
    assert validate_control('generation-compact-delta-request',good) is None
    for bad in ({**good,'epoch':1},{**good,'epoch':True},
                {**good,'manifest':'z'*64},{**good,'extra':1},
                {**good,'manifest':'a'*63}):
        with pytest.raises(PatchError):
            validate_control('generation-compact-delta-request',bad)


def test_gc_deletes_only_certified_superseded_candidates(tmp_path):
    root=tmp_path/'candidates'
    root.mkdir()
    digest=lambda n: f'{n:064x}'
    class Ledger:
        def certified_epoch(self,epoch):
            return {'proposal':{'manifest':digest(epoch)}} if epoch in (2,3,4) else None
    retention=DeltaRetention(root)
    paths={}
    for epoch in (2,3,4):
        path=root/f'epoch-{epoch:08d}-{digest(epoch)}';path.mkdir()
        (path/'candidate.json').write_text('safe')
        obj=path/'objects';obj.mkdir()
        (obj/(digest(epoch)+'.delta')).write_bytes(b'good')
        paths[epoch]=path
    retention.pin(2,digest(2))
    assert retention.collect(ledger=Ledger(),active_epoch=4,
                            verified_active_checkpoint=True)==(0,0)
    assert paths[2].exists()
    retention.unpin(2,digest(2))
    count,freed=retention.collect(ledger=Ledger(),active_epoch=4,
                                  verified_active_checkpoint=True)
    assert count==1 and freed>0
    assert not paths[2].exists()
    assert paths[3].exists() and paths[4].exists()


def test_gc_leaves_unknown_nested_files_and_unverified_state(tmp_path):
    root=tmp_path/'candidates';root.mkdir()
    sha='a'*64
    p=root/f'epoch-00000002-{sha}';p.mkdir()
    (p/'objects').mkdir();(p/'objects'/'unexpected').mkdir()
    (p/'objects'/'unexpected'/'important.txt').write_text('retain')
    class Ledger:
        def certified_epoch(self,epoch):
            return {'proposal':{'manifest':sha}} if epoch in (2,4) else None
    gc=DeltaRetention(root)
    assert gc.collect(ledger=Ledger(),active_epoch=4,
        verified_active_checkpoint=False)==(0,0)
    assert gc.collect(ledger=Ledger(),active_epoch=4,
        verified_active_checkpoint=True)==(0,0)
    assert (p/'objects'/'unexpected'/'important.txt').read_text()=='retain'
