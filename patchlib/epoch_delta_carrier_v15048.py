"""Delta-first candidates over KCIA's existing high-throughput WebRTC ShardSession.

A carrier is a VALID kcia-sharded-state manifest whose uint8 tensors are the
candidate's already compressed files, not model weights. ShardSession gives
us signed manifest framing, bounded data, integrity, backpressure, reconnect
reuse and cached content hashes without a second ad-hoc SCTP protocol.

No carrier is a certifiable model: callers MUST verify_delta_candidate with a
pinned quorum ledger and parent before voting, activating, or publishing.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import shutil

from .core import PatchError, PEER_ID, _canonical_json
from .shards import (MIN_SHARD_BYTES, MAX_SHARD_BYTES, MAX_SHARD_MANIFEST,
                     _blob_path, save_object, read_manifest, manifest_bytes,
                     shard_map, _open_regular)
from .epoch_delta_archive_v15045 import MAX_ARCHIVE_METADATA, MAX_PAYLOAD_BYTES, _checked_file

MODEL_ID='kcia.delta.candidate.transport.v1'
META_NAMES=('candidate.json','proposal.json','receipt.json','target.fmanifest')
FILE_NAME=re.compile(r'^[0-9a-f]{64}\.delta$')
REVISION=re.compile(r'^epoch-([1-9][0-9]{0,8})-([0-9a-f]{64})$')


def _files(candidate):
    candidate=Path(candidate)
    if candidate.is_symlink() or not candidate.is_dir():
        raise PatchError('delta candidate source missing/unsafe')
    obj=candidate/'objects'
    if obj.is_symlink() or not obj.is_dir():
        raise PatchError('delta candidate objects missing/unsafe')
    names=list(META_NAMES)
    names.extend('objects/'+p.name for p in sorted(obj.iterdir())
                 if p.is_file() and FILE_NAME.fullmatch(p.name))
    if len(names)>100_000:
        raise PatchError('too many delta carrier files')
    for p in candidate.iterdir():
        if p.name not in (*META_NAMES,'objects','.owner.lock'):
            raise PatchError('unexpected delta candidate file')
        if p.is_symlink():raise PatchError('symlink in delta candidate')
    for p in obj.iterdir():
        if p.is_symlink() or not p.is_file() or not FILE_NAME.fullmatch(p.name):
            raise PatchError('unexpected delta candidate payload')
    return names


def _file_specs(path, store, *, shard_bytes, max_bytes=MAX_PAYLOAD_BYTES):
    digest=hashlib.sha256(); chunks=[]
    with _open_regular(path) as src:
        size=os.fstat(src.fileno()).st_size
        if not 0<size<=max_bytes:
            raise PatchError('invalid or oversized delta transport file')
        remaining=size
        while remaining:
            amount=min(shard_bytes,remaining)
            piece=src.read(amount)
            if len(piece)!=amount:
                raise PatchError('truncated delta transport file')
            digest.update(piece)
            key=save_object(store,piece)
            chunks.append({'sha256':key,'size':len(piece)})
            remaining-=len(piece)
        if src.read(1):
            raise PatchError('delta transport file grew during export')
    return size,digest.hexdigest(),chunks


def export_candidate_carrier(candidate, store, output, *, epoch, manifest_hash,
                             peer_id, shard_bytes=1024*1024,
                             max_total_bytes=32*1024**3):
    """Package a candidate for WebRTC without materializing model weights."""
    if (type(epoch) is not int or epoch<2 or epoch>=10**9 or
            not isinstance(manifest_hash,str) or not re.fullmatch('[0-9a-f]{64}',manifest_hash) or
            not isinstance(peer_id,str) or not PEER_ID.fullmatch(peer_id) or
            type(shard_bytes) is not int or not MIN_SHARD_BYTES<=shard_bytes<=MAX_SHARD_BYTES):
        raise PatchError('invalid candidate carrier identity/size')
    candidate=Path(candidate);output=Path(output);store=Path(store)
    if output.exists() or output.is_symlink():raise PatchError('candidate carrier manifest exists')
    names=_files(candidate)
    raw=_checked_file(candidate/'proposal.json',MAX_ARCHIVE_METADATA)
    proposal=json.loads(raw)
    if proposal.get('epoch')!=epoch or proposal.get('manifest')!=manifest_hash:
        raise PatchError('candidate carrier mismatches epoch/manifest')
    tensors=[];total=0
    for i,name in enumerate(names):
        limit=MAX_ARCHIVE_METADATA if name in META_NAMES else MAX_PAYLOAD_BYTES
        size,digest,shards=_file_specs(candidate/name,store,shard_bytes=shard_bytes,
            max_bytes=min(limit,max_total_bytes-total))
        if name=='proposal.json' and digest!=hashlib.sha256(raw).hexdigest():
            raise PatchError('delta carrier proposal changed during export')
        total+=size
        if total>max_total_bytes:raise PatchError('delta carrier exceeds storage cap')
        tensors.append({'name':f'file_{i:06d}', 'entry':f'tensors/{i:06d}.bin',
                        'dtype':'torch.uint8','shape':[size], 'bytes':size,
                        'sha256':digest,'shards':shards})
    meta={'format':'kcia-sharded-state','version':1,'model_id':MODEL_ID,
          'revision':f'epoch-{epoch}-{manifest_hash}', 'peer_id':peer_id,
          'seq':epoch,'shard_bytes':shard_bytes,'total_tensor_bytes':total,
          'tensors':tensors}
    raw=manifest_bytes(meta)
    output.parent.mkdir(parents=True,exist_ok=True)
    fd,tmp=tempfile.mkstemp(prefix='.delta-carrier-',dir=output.parent)
    try:
        with os.fdopen(fd,'wb') as fp:
            fp.write(raw);fp.flush();os.fsync(fp.fileno())
        if output.exists():raise PatchError('candidate carrier manifest concurrently created')
        os.link(tmp,output)  # never overwrite an in-flight manifest
    finally:
        Path(tmp).unlink(missing_ok=True)
    return hashlib.sha256(raw).hexdigest()


def carrier_identity(meta):
    if meta.get('model_id')!=MODEL_ID:return None
    match=REVISION.fullmatch(meta.get('revision',''))
    if not match or meta.get('seq')!=int(match.group(1)) or len(meta.get('tensors',[]))<4:
        raise PatchError('invalid received delta carrier identity')
    return int(match.group(1)),match.group(2)


def import_candidate_carrier(manifest,store,output,*, max_total_bytes=32*1024**3):
    """Build a disposable candidate directory, never an active model snapshot.

    Returns (epoch, manifest_hash, candidate_dir). Caller must verify it with
    the pinned quorum ledger and parent before using it. The full target model
    is NOT hydrated as part of this import.
    """
    meta=read_manifest(manifest,max_state_bytes=max_total_bytes)
    identity=carrier_identity(meta)
    if identity is None:raise PatchError('not a delta candidate carrier')
    epoch,manifest_hash=identity
    shard_map(meta)  # reject inconsistent sizes for a shared digest
    output=Path(output)
    if output.exists() or output.is_symlink():raise PatchError('refusing to replace received candidate')
    output.parent.mkdir(parents=True,exist_ok=True)
    tmp=Path(tempfile.mkdtemp(prefix='.delta-carrier-building-',dir=output.parent))
    try:
        # The candidate.json records all compressed object names. It is not
        # trusted until verify_delta_candidate runs; enforce file whitelist.
        first=meta['tensors'][0]
        if first['name'] != 'file_000000':
            raise PatchError('carrier metadata index 0 invalid')
        def materialize(spec,path,limit=MAX_ARCHIVE_METADATA):
            size=spec['bytes'];sha=hashlib.sha256();written=0
            if not 0<size<=limit or spec['dtype']!='torch.uint8' or spec['shape']!=[size]:
                raise PatchError('invalid carrier file size or dtype')
            with path.open('xb') as out:
                for chunk in spec['shards']:
                    file=_blob_path(store,chunk['sha256'])
                    with _open_regular(file) as inp:
                        remaining=chunk['size']
                        if os.fstat(inp.fileno()).st_size!=remaining:
                            raise PatchError('invalid carrier shard size')
                        blockhash=hashlib.sha256()
                        while remaining:
                            piece=inp.read(min(256*1024,remaining))
                            if not piece:raise PatchError('truncated carrier shard')
                            out.write(piece);sha.update(piece);blockhash.update(piece)
                            remaining-=len(piece);written+=len(piece)
                        if inp.read(1) or blockhash.hexdigest()!=chunk['sha256']:
                            raise PatchError('carrier shard checksum mismatch')
                out.flush();os.fsync(out.fileno())
            if written!=size or sha.hexdigest()!=spec['sha256']:
                raise PatchError('candidate carrier materialization failed')
        materialize(first,tmp/'candidate.json')
        info=json.loads(_checked_file(tmp/'candidate.json',MAX_ARCHIVE_METADATA))
        records=info.get('shards') if isinstance(info,dict) else None
        if not isinstance(records,dict) or len(records)>100_000:
            raise PatchError('invalid carrier candidate index')
        objects=set()
        for entry in records.values():
            if not isinstance(entry,dict):raise PatchError('invalid carrier candidate record')
            if entry.get('mode') in ('zlib','xor-zlib'):
                digest=entry.get('blob')
                if not isinstance(digest,str) or not re.fullmatch('[0-9a-f]{64}',digest):
                    raise PatchError('invalid carrier object name')
                objects.add(digest)
        objects=sorted(objects)
        names=['candidate.json',*META_NAMES[1:]]+['objects/'+d+'.delta' for d in objects]
        if len(names)!=len(meta['tensors']):
            raise PatchError('carrier payload count differs from declared candidate')
        (tmp/'objects').mkdir()
        for index,(spec,name) in enumerate(zip(meta['tensors'][1:],names[1:]),1):
            if spec['name'] != f'file_{index:06d}':
                raise PatchError('carrier file order invalid')
            materialize(spec,tmp/name,MAX_ARCHIVE_METADATA if name in META_NAMES else MAX_PAYLOAD_BYTES)
        proposal=json.loads(_checked_file(tmp/'proposal.json',MAX_ARCHIVE_METADATA))
        if proposal.get('epoch')!=epoch or proposal.get('manifest')!=manifest_hash:
            raise PatchError('delta carrier identity differs from proposal')
        os.rename(tmp,output)
    finally:
        if tmp.exists():shutil.rmtree(tmp)
    return epoch,manifest_hash,output
