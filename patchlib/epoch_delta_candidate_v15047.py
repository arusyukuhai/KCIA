"""EXPERIMENTAL delta-first certified-epoch candidate, no child full Shards.

A previous certified full checkpoint is mandatory.  We stream the new
*effective* tensor bytes into a bounded delta archive while computing the
unchanged canonical complete-manifest hash. Independent pinned voters can
validate every reconstructed shard and the exact journal cut before signing
an existing v2 quorum vote.  This module deliberately does NOT retire any
signed journal or switch on P2P transport/generation auto-activation.
"""
from __future__ import annotations
from .platform_io import sync_file

import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import tempfile

from .core import PatchError, _canonical_json
from .epoch_delta_archive_v15045 import (
    MAX_PAYLOAD_BYTES, MAX_ARCHIVE_METADATA, _checked_file, _sha, _is_sha,
    _safe_blob, _encode, _fsync_dir, _lock_stage, _verify_or_hydrate_record,
)
from .epoch_certificate_v46 import CompactEpochLedger, proposal_v2
from .epoch_export_v57 import (
    _indexed_frontier, verify_receipt, RECEIPT_PROTOCOL,
)
from .epoch_live_rebase_v52 import verify_certified_cut
from .frontier_commitment_v44 import build_frontier_pages
from .online_generation import _digest, _sign
from .shards import (
    export_state_sharded,read_manifest,parse_manifest,shard_map,
    semantic_shard_sha256, verify_shards,
)

FORMAT='kcia-epoch-delta-candidate-v1'
_BUILDING=re.compile(r'^\.delta-first-building-[A-Za-z0-9_-]{8}$')


def reclaim_abandoned_delta_candidates(directory, *, max_entries=256):
    """Only private candidate scratch owned by a dead export can be removed.

    A portable process-wide lock protects active exporters. No finalized
    candidate, committed checkpoint, parent, event log or unknown directory
    is ever deleted. Designed to be invoked while offline or on next boot.
    """
    directory=Path(directory)
    if directory.is_symlink() or not directory.is_dir():return (0,0)
    count=freed=0
    for i,stage in enumerate(directory.iterdir()):
        if i>=max_entries:break
        if not _BUILDING.fullmatch(stage.name):continue
        if stage.is_symlink() or not stage.is_dir():
            raise PatchError('unsafe delta-first candidate stage')
        marker=stage/'.owner.lock'
        if marker.is_symlink() or not marker.is_file():
            continue
        fd=os.open(marker,os.O_RDWR|getattr(os,'O_NOFOLLOW',0))
        try:
            try:_lock_stage(fd,blocking=False)
            except (BlockingIOError,PermissionError):continue
            allowed={'objects','target.fmanifest','candidate.json','proposal.json','receipt.json','.owner.lock'}
            if any(p.name not in allowed or p.is_symlink() for p in stage.iterdir()):
                raise PatchError('unexpected delta-first stage content')
            objects=stage/'objects'
            if objects.exists():
                if objects.is_symlink() or not objects.is_dir():
                    raise PatchError('unsafe delta-first object folder')
                for object_path in objects.iterdir():
                    if (object_path.is_symlink() or not object_path.is_file() or
                        not re.fullmatch(r'[0-9a-f]{64}\.delta',object_path.name)):
                        raise PatchError('unsafe delta-first payload')
            freed+=sum(p.stat().st_size for p in stage.rglob('*') if p.is_file())
            os.close(fd);fd=-1
            shutil.rmtree(stage)
            count+=1
        finally:
            if fd>=0:os.close(fd)
    return count,freed


def _require_parent(ledger,epoch,parent_manifest,parent_store,*,allow_committed_child=False):
    if not isinstance(ledger,CompactEpochLedger) or type(epoch) is not int or epoch < 2:
        raise PatchError('delta-first requires an existing certified parent epoch')
    cert=ledger.certified_epoch(epoch-1)
    if cert is None:
        raise PatchError('delta-first parent certificate missing')
    parent=cert['proposal']
    last=ledger.latest()
    if last is None or (last['proposal']['epoch']!=epoch-1 or ledger.head()!=_digest(parent)):
        if not allow_committed_child or last is None or last['proposal']['epoch']!=epoch:
            raise PatchError('delta-first is not based on latest committed epoch')
        child=ledger.certified_epoch(epoch)
        if child is None or child['proposal']['parent']!=_digest(parent):
            raise PatchError('delta-first certified child has an invalid parent')
    raw=_checked_file(parent_manifest,MAX_ARCHIVE_METADATA)
    if _sha(raw)!=parent['manifest']:
        raise PatchError('delta-first parent manifest is not certified')
    meta=parse_manifest(raw,max_state_bytes=2*1024**4)
    if semantic_shard_sha256(meta)!=parent['semantic']:
        raise PatchError('delta-first parent semantic digest mismatch')
    store=Path(parent_store)
    if store.is_symlink() or not store.is_dir():
        raise PatchError('unsafe delta-first parent store')
    verify_shards(meta,store)
    return parent,meta


def _ordered_positions(meta):
    return {(tensor['name'],i):chunk
            for tensor in meta['tensors'] for i,chunk in enumerate(tensor['shards'])}


class _DeltaSink:
    def __init__(self, *, parent, parent_store, temporary, max_archive_bytes):
        self.parent_by_hash=shard_map(parent)
        self.parent_by_position=_ordered_positions(parent)
        self.parent_store=Path(parent_store)
        self.objects=temporary/'objects';self.objects.mkdir()
        self.records={}
        self.max_bytes=max_archive_bytes
        self.used=0

    def __call__(self, data, *, name, index):
        digest=_sha(data);size=len(data)
        existing=self.records.get(digest)
        if existing is not None:
            if existing['size']!=size:raise PatchError('duplicate digest with inconsistent size')
            return digest
        if self.parent_by_hash.get(digest)==size:
            record={'mode':'reuse','size':size,'base':digest}
        else:
            prior=self.parent_by_position.get((name,index))
            if prior is not None and prior['size']==size:
                baseline=_safe_blob(self.parent_store,prior['sha256'],size)
            else:baseline=None
            kind,blob=_encode(data,baseline)
            if len(blob)>MAX_PAYLOAD_BYTES:
                raise PatchError('delta-first compressed shard over capacity')
            blob_hash=_sha(blob)
            object_path=self.objects/(blob_hash+'.delta')
            if not object_path.exists():
                if self.max_bytes is not None and self.used+len(blob)>self.max_bytes:
                    raise PatchError('delta-first archive capacity exhausted')
                self.used+=len(blob)
                with object_path.open('xb') as fp:
                    fp.write(blob);fp.flush();os.fsync(fp.fileno())
            record={'mode':kind,'size':size,'base':prior['sha256'] if kind=='xor-zlib' else None,
                    'blob':blob_hash,'compressed_bytes':len(blob)}
        self.records[digest]=record
        return digest


def export_delta_candidate(*,ledger,journal,model,adapter,parent_manifest,
                           parent_store,archive,room,epoch,replicas,signer,peer,
                           max_state_bytes,shard_bytes=4*1024**2,frozen=None,
                           max_archive_bytes=None):
    """Return the *existing v2* proposal/pages/signed trainer-cut receipt.

    This publishes a DELTA candidate only. It does not publish full child
    shards, and consumers must use ``verify_delta_candidate`` before vote.
    Producer must own the same frozen model and ingress/journal cut as the
    normal fenced exporter.  Concurrent optimizer mutation is forbidden unless
    the caller passes an already-finalized immutable FrozenCertifiedExport.
    """
    if not callable(signer) or peer not in replicas or room!=ledger.room:
        raise PatchError('untrusted delta-first producer')
    parent,_parent_meta=_require_parent(ledger,epoch,parent_manifest,parent_store)
    if frozen is None:
        frontier,inventory=_indexed_frontier(journal)
        effective_adapter=adapter
        count=journal.count()
    else:
        if frozen.frontier is None or frozen.inventory is None:
            raise PatchError('unfinalized delta-first frozen cut')
        frozen.assert_immutable_base()
        frontier,inventory=frozen.frontier,frozen.inventory
        effective_adapter=frozen.adapter
        count=frozen.event_count
    header,pages=build_frontier_pages(frontier)
    archive=Path(archive)
    if archive.is_symlink() or archive.exists() or archive.parent.is_symlink():
        raise PatchError('refusing to overwrite delta-first candidate')
    archive.parent.mkdir(parents=True,exist_ok=True)
    if type(max_archive_bytes) is not int and max_archive_bytes is not None:
        raise PatchError('invalid delta-first storage budget')
    stage=Path(tempfile.mkdtemp(prefix='.delta-first-building-',dir=archive.parent))
    owner_fd=os.open(stage/'.owner.lock',os.O_RDWR|os.O_CREAT|os.O_EXCL,0o600)
    _lock_stage(owner_fd)
    try:
        sink=_DeltaSink(parent=_parent_meta,parent_store=parent_store,
                         temporary=stage,max_archive_bytes=max_archive_bytes)
        target_manifest=stage/'target.fmanifest'
        meta=export_state_sharded(model,stage/'unused-full-store',target_manifest,
            model_id=adapter.model_id,revision=adapter.revision,peer_id=peer,
            seq=count,adapter=effective_adapter,shard_bytes=shard_bytes,
            max_state_bytes=max_state_bytes,
            frozen_base_sources=(frozen.frozen_base_sources if frozen is not None else None),
            save_shard=sink,save_shard_positioned=True)
        if frozen is None:
            if _indexed_frontier(journal)!=(frontier,inventory):
                raise PatchError('signed journal changed while exporting delta-first candidate')
        else:
            frozen.assert_immutable_base()
            verify_certified_cut(journal,frontier,inventory)
        raw=target_manifest.read_bytes()
        manifest_hash=_sha(raw)
        proposal=proposal_v2(room=room,epoch=epoch,parent=_digest(parent),
            manifest=manifest_hash,semantic=semantic_shard_sha256(meta),
            inventory=inventory,frontier_header=header,replicas=list(replicas))
        from .epoch_certificate_v46 import verify_paged_candidate
        verify_paged_candidate(proposal,pages,journal.db)
        record={'format':FORMAT,'epoch':epoch,'parent_proposal':_digest(parent),
                'parent_manifest':parent['manifest'],'target_proposal':_digest(proposal),
                'target_manifest':manifest_hash,'target_semantic':proposal['semantic'],
                'shards':sink.records}
        payload=_canonical_json(record)
        if len(payload)>MAX_ARCHIVE_METADATA or (max_archive_bytes is not None and
            sink.used+len(payload)+len(raw)>max_archive_bytes):
            raise PatchError('delta-first candidate metadata exceeds capacity budget')
        receipt=_sign({'protocol':RECEIPT_PROTOCOL,'room':room,'epoch':epoch,
            'proposal':_digest(proposal),'manifest':manifest_hash,
            'inventory':inventory,'frontier_digest':proposal['frontier_digest']},peer,signer)
        contents={'candidate.json':payload,'proposal.json':_canonical_json(proposal),
                  'receipt.json':_canonical_json(receipt)}
        if max_archive_bytes is not None and sink.used+len(raw)+sum(map(len,contents.values()))>max_archive_bytes:
            raise PatchError('delta-first signed metadata exceeds capacity budget')
        if any(len(data)>MAX_ARCHIVE_METADATA for data in contents.values()):
            raise PatchError('delta-first signed metadata exceeds size limit')
        for filename,contents_bytes in contents.items():
            with (stage/filename).open('xb') as fp:
                fp.write(contents_bytes);fp.flush();os.fsync(fp.fileno())
        for sub in (sink.objects,stage):_fsync_dir(sub)
        sync_file(target_manifest)
        os.rename(stage,archive)
        _fsync_dir(archive.parent)
        if frozen is None:
            if _indexed_frontier(journal)!=(frontier,inventory):
                raise PatchError('signed journal changed before delta-first receipt')
        else:
            frozen.assert_immutable_base()
            verify_certified_cut(journal,frontier,inventory)
        return proposal,pages,receipt
    finally:
        # Release the cross-process lock before deleting the stage (Windows).
        os.close(owner_fd)
        if stage.exists():shutil.rmtree(stage)


def verify_delta_candidate(*,ledger,proposal,parent_manifest,parent_store,archive,
                           hydrate_store=None,max_state_bytes=2*1024**4):
    """Independent quorum-voter verification, without a full child store.

    No accepted child cert is assumed; the proposal is cross-checked against
    an already quorum-certified, exact parent and every reconstructed shard.
    """
    epoch=proposal['epoch']
    parent,parent_meta=_require_parent(
        ledger,epoch,parent_manifest,parent_store,allow_committed_child=True)
    child=ledger.certified_epoch(epoch)
    if child is not None and child['proposal']!=proposal:
        raise PatchError('delta-first candidate differs from committed certificate')
    from .epoch_certificate_v46 import proposal_v2
    expected=proposal_v2(room=proposal['room'],epoch=epoch,parent=proposal['parent'],
        manifest=proposal['manifest'],semantic=proposal['semantic'],
        inventory=proposal['inventory'],frontier_header=proposal['frontier_header'],
        replicas=proposal['replicas'])
    if expected!=proposal or proposal['parent']!=_digest(parent) or proposal['room']!=ledger.room:
        raise PatchError('delta-first proposal is not bound to certified parent')
    archive=Path(archive)
    if (archive.is_symlink() or not archive.is_dir() or
            (archive/'objects').is_symlink() or not (archive/'objects').is_dir()):
        raise PatchError('unsafe or missing delta-first candidate')
    raw_proposal=_checked_file(archive/'proposal.json',MAX_ARCHIVE_METADATA)
    if raw_proposal!=_canonical_json(proposal):
        raise PatchError('delta-first archived proposal differs from vote')
    receipt_raw=_checked_file(archive/'receipt.json',MAX_ARCHIVE_METADATA)
    try:receipt=json.loads(receipt_raw)
    except (ValueError,UnicodeError) as exc:
        raise PatchError('invalid delta-first trainer receipt') from exc
    verify_receipt(receipt,proposal,trusted=ledger.trusted,
                   committee=ledger.committee)
    info=_checked_file(archive/'candidate.json',MAX_ARCHIVE_METADATA)
    try:record=json.loads(info)
    except (UnicodeError,ValueError) as exc:raise PatchError('invalid delta-first candidate index') from exc
    expected_keys={'format','epoch','parent_proposal','parent_manifest',
                   'target_proposal','target_manifest','target_semantic','shards'}
    if (not isinstance(record,dict) or set(record)!=expected_keys or
        record['format']!=FORMAT or record['epoch']!=epoch or
        record['parent_proposal']!=_digest(parent) or
        record['parent_manifest']!=parent['manifest'] or
        record['target_proposal']!=_digest(proposal) or
        record['target_manifest']!=proposal['manifest'] or
        record['target_semantic']!=proposal['semantic']):
        raise PatchError('candidate not bound to voted epoch')
    raw=_checked_file(archive/'target.fmanifest',MAX_ARCHIVE_METADATA)
    if _sha(raw)!=proposal['manifest']:
        raise PatchError('delta-first target manifest differs from proposal')
    target=parse_manifest(raw,max_state_bytes=max_state_bytes)
    if semantic_shard_sha256(target)!=proposal['semantic']:
        raise PatchError('delta-first target semantic mismatch')
    if (target['model_id']!=parent_meta['model_id'] or
            target['revision']!=parent_meta['revision']):
        raise PatchError('delta-first cannot silently replace the model or revision')
    expected_shards=shard_map(target)
    records=record['shards']
    if not isinstance(records,dict) or set(records)!=set(expected_shards):
        raise PatchError('missing delta-first candidate shards')
    parent_shards=shard_map(parent_meta)
    if hydrate_store is not None:
        hydrate_store=Path(hydrate_store)
        if hydrate_store.is_symlink():raise PatchError('unsafe delta-first hydrate store')
    verified=0
    for digest,entry in records.items():
        if (not _is_sha(digest) or not isinstance(entry,dict) or
            type(entry.get('size')) is not int or entry['size']!=expected_shards[digest]):
            raise PatchError('invalid delta-first shard record')
        mode=entry.get('mode');size=entry['size']
        if mode=='reuse':
            if set(entry)!={'mode','size','base'} or entry['base']!=digest or parent_shards.get(digest)!=size:
                raise PatchError('invalid delta-first reused shard')
        elif mode in ('zlib','xor-zlib'):
            if (set(entry)!={'mode','size','base','blob','compressed_bytes'} or
                not _is_sha(entry['blob']) or
                type(entry['compressed_bytes']) is not int or
                not 0<entry['compressed_bytes']<=MAX_PAYLOAD_BYTES or
                (mode=='zlib' and entry['base'] is not None) or
                (mode=='xor-zlib' and (not _is_sha(entry['base']) or parent_shards.get(entry['base'])!=size))):
                raise PatchError('invalid delta-first compressed shard')
        else:raise PatchError('unknown delta-first encoding')
        _verify_or_hydrate_record(archive,Path(parent_store),digest,entry,hydrate_store)
        verified+=size
    if hydrate_store is not None:verify_shards(target,hydrate_store)
    return {'epoch':epoch,'manifest_sha256':proposal['manifest'],
            'verified_bytes':verified,'verified_shards':len(records),
            'physical_delta_bytes':sum(p.stat().st_size for p in archive.rglob('*.delta'))}
