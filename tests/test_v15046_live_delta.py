"""Live certified v2 delta: automatic external archive + safe cold-boot restore."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil

import pytest

from patchlib.core import PatchError
from patchlib.epoch_delta_archive_v15045 import pack_certified_delta
from patchlib.identity import verifier_from_pem
from patchlib.live_delta_archive_v15046 import (
    archive_committed_pair, recover_certified_head_from_delta,
    archive_path, MIN_FREE_ARCHIVE_BYTES,
)
from patchlib.shards import read_manifest, shard_map, verify_shards, _blob_path
from test_v15045_certified_delta_archive import build_pair


def setup_pair(tmp_path):
    ledger,parent_store,parent_manifest,child_store,child_manifest=build_pair(tmp_path)
    incoming=tmp_path/'incoming';incoming.mkdir()
    merged=tmp_path/'shared-store';merged.mkdir()
    views=tmp_path/'views';views.mkdir()
    for index,(store,manifest) in enumerate(((parent_store,parent_manifest),(child_store,child_manifest))):
        digest=hashlib.sha256(manifest.read_bytes()).hexdigest()
        (incoming/(digest+'.fmanifest')).write_bytes(manifest.read_bytes())
        view=views/digest;view.mkdir()
        (view/'checkpoint.fmanifest').write_bytes(manifest.read_bytes())
        meta=read_manifest(manifest)
        for key in shard_map(meta):
            src=_blob_path(store,key)
            for dst_store in (merged,view):
                dest=_blob_path(dst_store,key)
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():os.link(src,dest)
    trust={'alice':verifier_from_pem(tmp_path/'public.pem')}
    archive_root=tmp_path/'external';archive_root.mkdir()
    arguments=dict(ledger_path=tmp_path/'certs.sqlite3',room='delta-room',
        genesis='a'*64,trusted=trust,epoch=2,incoming=incoming,
        store=merged,archive_root=archive_root,
        min_free_bytes=1024,require_external_device=False)
    return ledger,views,archive_root,arguments,child_manifest


def test_live_archive_is_verified_and_idempotent(tmp_path):
    ledger,views,root,args,child=setup_pair(tmp_path)
    try:
        first=archive_committed_pair(**args)
        assert first['status']=='archived'
        assert first['archive_bytes']>0
        second=archive_committed_pair(**args)
        assert second['status']=='already-verified'
        assert second['archive']==first['archive']
        assert child.is_file()
    finally:ledger.close()


def test_same_volume_refused_before_archive_creation(tmp_path):
    ledger,views,root,args,child=setup_pair(tmp_path)
    try:
        args['require_external_device']=True
        with pytest.raises(PatchError,match='different storage volume'):
            archive_committed_pair(**args)
        assert not list(root.glob('epoch-*'))
    finally:ledger.close()


def test_low_space_archive_refuses_before_writing(tmp_path):
    ledger,views,root,args,child=setup_pair(tmp_path)
    try:
        args['min_free_bytes']=10**18
        with pytest.raises(PatchError,match='free reserve'):
            archive_committed_pair(**args)
        assert not list(root.glob('epoch-*'))
    finally:ledger.close()


def test_budget_aborts_mid_pack_without_publish(tmp_path):
    ledger,parent,pm,child,cm=build_pair(tmp_path)
    try:
        with pytest.raises(PatchError,match='capacity budget'):
            pack_certified_delta(ledger=ledger,epoch=2,
                parent_manifest=pm,parent_store=parent,
                target_manifest=cm,target_store=child,
                archive=tmp_path/'out',max_archive_bytes=4096)
        assert not (tmp_path/'out').exists()
        assert not list(tmp_path.glob('.cert-delta-building-*'))
    finally:ledger.close()


def test_missing_active_shard_restored_from_certified_delta(tmp_path):
    ledger,views,root,args,child_manifest=setup_pair(tmp_path)
    try:
        archive_committed_pair(**args)
        child=views/hashlib.sha256(child_manifest.read_bytes()).hexdigest()
        metadata=read_manifest(child/'checkpoint.fmanifest')
        unique=next(k for k in shard_map(metadata)
                    if not _blob_path(views/hashlib.sha256((tmp_path/'epoch-1.fmanifest').read_bytes()).hexdigest(),k).exists())
        _blob_path(child,unique).unlink()
        assert recover_certified_head_from_delta(
            ledger=ledger,epoch=2,views_root=views,archive_root=root)
        verify_shards(metadata,child)
        assert not recover_certified_head_from_delta(
            ledger=ledger,epoch=2,views_root=views,archive_root=root)
    finally:ledger.close()


def test_corrupt_existing_active_shard_fails_closed(tmp_path):
    ledger,views,root,args,child_manifest=setup_pair(tmp_path)
    try:
        archive_committed_pair(**args)
        child=views/hashlib.sha256(child_manifest.read_bytes()).hexdigest()
        metadata=read_manifest(child/'checkpoint.fmanifest')
        digest=next(iter(shard_map(metadata)))
        obj=_blob_path(child,digest)
        # Hard-linked from the parent/main store: unlink before corrupting to
        # avoid damaging trusted parent/test fixtures as well.
        obj.unlink();obj.write_bytes(b'bad')
        with pytest.raises(PatchError,match='exists but is corrupt'):
            recover_certified_head_from_delta(
                ledger=ledger,epoch=2,views_root=views,archive_root=root)
        assert obj.read_bytes()==b'bad'
    finally:ledger.close()


def test_untrusted_ledger_and_missing_parent_do_not_create_files(tmp_path):
    ledger,views,root,args,child_manifest=setup_pair(tmp_path)
    try:
        args['genesis']='f'*64
        with pytest.raises(PatchError):archive_committed_pair(**args)
        args['genesis']='a'*64
        archive_committed_pair(**args)
        parent_digest=ledger.certified_epoch(1)['proposal']['manifest']
        (views/parent_digest/'checkpoint.fmanifest').unlink()
        current=views/hashlib.sha256(child_manifest.read_bytes()).hexdigest()
        # Missing active data requires the archived parent; an intact active
        # checkpoint is (correctly) independent of the historical parent.
        digest=next(iter(shard_map(read_manifest(child_manifest))))
        _blob_path(current,digest).unlink()
        with pytest.raises(PatchError,match='parent checkpoint manifest'):
            recover_certified_head_from_delta(
                ledger=ledger,epoch=2,views_root=views,archive_root=root)
    finally:ledger.close()


def test_manifest_publication_after_success_only(tmp_path):
    ledger,views,root,args,child_manifest=setup_pair(tmp_path)
    try:
        archive_committed_pair(**args)
        child=views/hashlib.sha256(child_manifest.read_bytes()).hexdigest()
        # The canonical manifest is absent while a hydrate task runs.
        (child/'checkpoint.fmanifest').unlink()
        for p in child.glob('objects/*/*.shard'):p.unlink()
        assert recover_certified_head_from_delta(
            ledger=ledger,epoch=2,views_root=views,archive_root=root)
        assert (child/'checkpoint.fmanifest').read_bytes()==child_manifest.read_bytes()
        verify_shards(read_manifest(child_manifest),child)
    finally:ledger.close()


def test_intact_active_checkpoint_does_not_require_external_volume_or_parent(tmp_path):
    ledger,views,root,args,child_manifest=setup_pair(tmp_path)
    try:
        # The external drive is unplugged and the historical full parent is
        # unavailable; a normal, fully present ACTIVE checkpoint must boot.
        digest=ledger.certified_epoch(1)['proposal']['manifest']
        (views/digest/'checkpoint.fmanifest').unlink()
        shutil.rmtree(root)
        assert not recover_certified_head_from_delta(
            ledger=ledger,epoch=2,views_root=views,archive_root=root)
    finally:ledger.close()


def test_missing_active_shard_and_missing_external_drive_fail_normal_boot(tmp_path):
    ledger,views,root,args,child_manifest=setup_pair(tmp_path)
    try:
        child=views/hashlib.sha256(child_manifest.read_bytes()).hexdigest()
        sha=next(iter(shard_map(read_manifest(child/'checkpoint.fmanifest'))))
        _blob_path(child,sha).unlink()
        shutil.rmtree(root)
        assert not recover_certified_head_from_delta(
            ledger=ledger,epoch=2,views_root=views,archive_root=root)
        with pytest.raises(PatchError):
            verify_shards(read_manifest(child/'checkpoint.fmanifest'),child)
    finally:ledger.close()


def test_abandoned_live_delta_stage_reclaimed_without_touching_published(tmp_path):
    from patchlib.epoch_delta_archive_v15045 import reclaim_abandoned_delta_builds
    root=tmp_path/'external';root.mkdir()
    staged=root/'.cert-delta-building-abcdefgh';staged.mkdir()
    (staged/'.owner.lock').write_bytes(b'')
    folder=staged/'objects';folder.mkdir()
    digest='a'*64
    (folder/(digest+'.delta')).write_bytes(b'broken-but-unpublished')
    completed=root/('epoch-00000002-'+'b'*64)
    # Published archives/unknown entries are never reclaimed.
    completed.mkdir()
    (completed/'important.data').write_bytes(b'preserve')
    n,byte_count=reclaim_abandoned_delta_builds(root)
    assert n==1 and byte_count >= len(b'broken-but-unpublished')
    assert not staged.exists()
    assert (completed/'important.data').read_bytes()==b'preserve'


def test_live_exporter_stage_lock_prevents_cross_process_reclaim(tmp_path):
    from patchlib.epoch_delta_archive_v15045 import reclaim_abandoned_delta_builds, _lock_stage
    root=tmp_path/'external';root.mkdir()
    staged=root/'.cert-delta-building-abcdef12';staged.mkdir()
    fd=os.open(staged/'.owner.lock',os.O_CREAT|os.O_RDWR)
    try:
        _lock_stage(fd)
        assert reclaim_abandoned_delta_builds(root)==(0,0)
        assert staged.is_dir()
    finally:os.close(fd)
    assert reclaim_abandoned_delta_builds(root)[0]==1


def test_abandoned_stage_symlink_is_rejected_and_outside_file_untouched(tmp_path):
    from patchlib.epoch_delta_archive_v15045 import reclaim_abandoned_delta_builds
    root=tmp_path/'external';root.mkdir()
    staged=root/'.cert-delta-building-abcdef12';staged.mkdir()
    (staged/'.owner.lock').write_bytes(b'')
    outside=tmp_path/'important';outside.write_bytes(b'original')
    (staged/'objects').symlink_to(outside)
    with pytest.raises(PatchError):
        reclaim_abandoned_delta_builds(root)
    assert outside.read_bytes()==b'original'


def test_gui_desktop_opt_in_external_archive_arg(tmp_path,monkeypatch):
    from patchlib.gui import DesktopController
    from patchlib.roomid import create_room_id
    manager=DesktopController()
    manifest=manager.create_manifest('org/model','main','causal-lm',
        [{'repo':'org/data','revision':'main','config':None,'split':'train',
          'columns':{'text':'text'},'weight':1.0}])
    manifest_file=manager.save_manifest(tmp_path/'model.json',manifest)
    base=tmp_path/'genesis.fstate';base.touch()
    archive=tmp_path/'external';archive.mkdir()
    kwargs=dict(room=create_room_id(),model='org/model',revision='main',base=base,
        manifest=manifest_file,ws='wss://localhost/ws',task='causal-lm',
        kind='loha',rank=8,journal=tmp_path/'events.sqlite3')
    monkeypatch.setenv('KCIA_LIVE_DELTA_ARCHIVE_DIR',str(archive))
    result=manager.build_command(**kwargs)
    assert '--live-delta-archive-dir' in result
    assert result[result.index('--live-delta-archive-dir')+1]==str(archive)
    monkeypatch.delenv('KCIA_LIVE_DELTA_ARCHIVE_DIR')
    assert '--live-delta-archive-dir' not in manager.build_command(**kwargs)
    monkeypatch.setenv('KCIA_LIVE_DELTA_ARCHIVE_DIR',str(tmp_path/'missing'))
    with pytest.raises(ValueError,match='existing non-symlink'):
        manager.build_command(**kwargs)


def test_healthy_checkpoint_skips_duplicate_full_sha_scan(tmp_path,monkeypatch):
    import patchlib.live_delta_archive_v15046 as live
    ledger,views,root,args,child_manifest=setup_pair(tmp_path)
    try:
        def forbidden(*_a,**_k):
            raise AssertionError('healthy active checkpoint must be verified exactly once by normal boot')
        monkeypatch.setattr(live,'has_object',forbidden)
        assert not live.recover_certified_head_from_delta(
            ledger=ledger,epoch=2,views_root=views,archive_root=root)
    finally:ledger.close()
