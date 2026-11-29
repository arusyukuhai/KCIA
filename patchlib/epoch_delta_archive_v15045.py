"""KCIA v150.45: lossless, quorum-anchored *archival* delta for certified epochs.

Not a new wire/consensus protocol.  The existing v2 quorum certificate and its
complete target .fmanifest remain the authority.  This module allows an old,
non-active certified snapshot to be archived relative to its predecessor, and
reconstructed byte-for-byte (including exactly the same shard identifiers).

A delta archive does NOT authorize old-journal GC, unpinning a base, or removal
of the active/served full checkpoint.  Callers may only retire redundant full
objects under the existing separately proven lifecycle/anti-entropy gates.
"""
from __future__ import annotations

import hashlib
import re
import json
import os
from pathlib import Path
import shutil
import tempfile
import zlib

from .scratch_ownership import scratch_gate, open_lease
from .core import PatchError, _canonical_json
from .epoch_certificate_v46 import CompactEpochLedger
from .online_generation import _digest
from .shards import (MAX_SHARD_BYTES, _blob_path, read_manifest, parse_manifest,
                     semantic_shard_sha256, shard_map, has_object,
                     verify_shards, _open_regular, _write_verified_object)

FORMAT='kcia-certified-delta-archive-v1'
MAX_ARCHIVE_METADATA=96*1024*1024
MAX_PAYLOAD_BYTES=MAX_SHARD_BYTES+1024*1024
_STAGE_NAME=re.compile(r'^\.cert-delta-building-[A-Za-z0-9_-]{8}$')


def _lock_stage(fd, blocking=True):
    # Cross-process advisory lock with automatic release after power failure.
    if os.name=='nt':
        import msvcrt
        os.lseek(fd,0,os.SEEK_SET)
        try:msvcrt.locking(fd,msvcrt.LK_LOCK if blocking else msvcrt.LK_NBLCK,1)
        except OSError as exc:
            if not blocking:raise BlockingIOError('delta pack still active') from exc
            raise
    else:
        import fcntl
        fcntl.flock(fd,fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))


def reclaim_abandoned_delta_builds(archive_root, *, max_entries=256):
    """Remove ONLY abandoned v150.46-owned, LOCKED scratch directories.

    Never touches an immutable published delta, v150.45 unmarked scratch,
    canonical shards, active checkpoint, journal, or external files. This is
    safe across competing exporter processes, including abrupt termination.
    """
    root=Path(archive_root)
    if root.is_symlink() or not root.is_dir():
        return 0,0
    with scratch_gate(root, _lock_stage):
        count=used=0
        scanned=0
        for stage in root.iterdir():
            if not _STAGE_NAME.fullmatch(stage.name):continue
            if scanned >= max_entries:break
            scanned+=1
            if stage.is_symlink() or not stage.is_dir():
                raise PatchError('unsafe delta packing stage')
            lock=stage/'.owner.lock'
            if lock.is_symlink() or not lock.is_file():
                continue  # not created by this protected version; leave alone
            try:fd=open_lease(lock)
            except FileNotFoundError:continue
            try:
                try:_lock_stage(fd,blocking=False)
                except (BlockingIOError,PermissionError):continue
                allowed={'objects','target.fmanifest','delta.json','.owner.lock'}
                if any(x.name not in allowed or x.is_symlink() or
                       (x.name!='objects' and not x.is_file()) for x in stage.iterdir()):
                    raise PatchError('unexpected content in abandoned delta stage')
                objects=stage/'objects'
                if objects.exists():
                    if objects.is_symlink() or not objects.is_dir():
                        raise PatchError('unsafe delta object folder')
                    for item in objects.iterdir():
                        if (item.is_symlink() or not item.is_file() or
                                not re.fullmatch(r'[0-9a-f]{64}\.delta',item.name)):
                            raise PatchError('unsafe abandoned delta payload')
                size=sum(p.stat().st_size for p in stage.rglob('*') if p.is_file())
                # On Windows, an open lock file cannot be unlinked. At this point
                # no live process can own the stage and its random name is stable.
                os.close(fd);fd=-1
                shutil.rmtree(stage)
                count+=1
                used+=size
            finally:
                if fd>=0:os.close(fd)
        return count,used


def _sha(raw):return hashlib.sha256(raw).hexdigest()


def _is_sha(value):
    return isinstance(value,str) and len(value)==64 and all(c in '0123456789abcdef' for c in value)


def _fsync_dir(path):
    # Windows cannot portably open a directory descriptor with os.open().
    # File-level fsync still runs; POSIX directory durability is explicit.
    if os.name=='nt':
        return
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
    try:os.fsync(fd)
    finally:os.close(fd)


def _checked_file(path, size_limit):
    try:
        with _open_regular(Path(path)) as source:
            size = os.fstat(source.fileno()).st_size
            if not 0 < size <= size_limit:
                raise PatchError('missing, linked, or oversized certified delta file')
            raw = source.read(size + 1)
            if len(raw) != size:
                raise PatchError('certified delta file size changed during read')
            return raw
    except OSError as exc:
        raise PatchError('cannot read certified delta file') from exc


def _safe_blob(store,digest,size):
    if type(size) is not int or not 0 < size <= MAX_SHARD_BYTES:
        raise PatchError('invalid certified shard size')
    # Verify the exact returned bytes, not a separate earlier file read.
    data = _checked_file(_blob_path(store,digest),size)
    if len(data)!=size or _sha(data)!=digest:
        raise PatchError('parent/target shard is missing or corrupt')
    return data


def _commits(ledger,epoch):
    if not isinstance(ledger,CompactEpochLedger) or type(epoch) is not int or epoch<2:
        raise PatchError('delta archives require two existing verified v2 quorum epochs')
    parent=ledger.certified_epoch(epoch-1)
    child=ledger.certified_epoch(epoch)
    if parent is None or child is None:
        raise PatchError('certified delta requires a complete historical quorum chain')
    if child['proposal'].get('parent')!=_digest(parent['proposal']):
        raise PatchError('certified delta parent commitment does not match')
    return parent['proposal'],child['proposal']


def _manifest_at(path,proposal):
    raw=_checked_file(path,MAX_ARCHIVE_METADATA)
    if _sha(raw)!=proposal['manifest']:
        raise PatchError('manifest bytes are not those of certified epoch')
    meta=parse_manifest(raw,max_state_bytes=2*1024**4)
    if semantic_shard_sha256(meta)!=proposal['semantic']:
        raise PatchError('certified manifest semantic mismatch')
    return raw,meta


def _position_map(meta):
    return {(s['name'],i):c for s in meta['tensors'] for i,c in enumerate(s['shards'])}


def _decompress(raw,size):
    if len(raw)>MAX_PAYLOAD_BYTES or size>MAX_SHARD_BYTES or size<=0:
        raise PatchError('oversized compressed delta object')
    decompressor=zlib.decompressobj()
    output=decompressor.decompress(raw,size+1)
    if (len(output)!=size or not decompressor.eof or decompressor.unused_data
            or decompressor.unconsumed_tail):
        raise PatchError('corrupt or expanding delta object')
    return output


def _xor_bytes(left, right):
    if len(left)!=len(right):
        raise PatchError('certified delta base size mismatch')
    # NumPy is already a dependency of the PyTorch trainer. The previous
    # Python zip comprehension is ~100x slower on multi-MiB shards.
    try:
        import numpy as np
    except ImportError:
        return bytes(a^b for a,b in zip(left,right))
    return np.bitwise_xor(np.frombuffer(left,dtype=np.uint8),
                          np.frombuffer(right,dtype=np.uint8)).tobytes()


def _encode(target, parent):
    direct=zlib.compress(target,level=3)
    if parent is None:
        return 'zlib',direct
    if len(target)!=len(parent):
        raise PatchError('certified delta base size mismatch')
    # XOR only one bounded block at a time; the full-size XOR array is never
    # needed during compression. Stop if the candidate cannot beat direct.
    compressor=zlib.compressobj(level=3)
    diff=bytearray()
    left,right=memoryview(target),memoryview(parent)
    for start in range(0,len(target),256*1024):
        stop=start+256*1024
        diff.extend(compressor.compress(_xor_bytes(left[start:stop],right[start:stop])))
        if len(diff)>=len(direct):
            return 'zlib',direct
    diff.extend(compressor.flush())
    return ('xor-zlib',bytes(diff)) if len(diff)<len(direct) else ('zlib',direct)


def _verify_or_hydrate_record(archive,parent_store,digest,record,hydrate_store):
    """Caller has checked record schema and parent/target commitments."""
    size=record['size']
    if record['mode']=='reuse':
        if hydrate_store is None:
            if not has_object(parent_store,digest,size):
                raise PatchError('parent/target shard is missing or corrupt')
            return
        data=_safe_blob(parent_store,digest,size)
    else:
        raw=_checked_file(archive/'objects'/(record['blob']+'.delta'),MAX_PAYLOAD_BYTES)
        if len(raw)!=record['compressed_bytes'] or _sha(raw)!=record['blob']:
            raise PatchError('corrupt delta payload checksum or byte count')
        part=_decompress(raw,size)
        del raw
        if record['mode']=='xor-zlib':
            data=_xor_bytes(part,_safe_blob(parent_store,record['base'],size))
        else:
            data=part
        del part
        if len(data)!=size or _sha(data)!=digest:
            raise PatchError('reconstructed shard differs from certified full checkpoint')
    if hydrate_store is not None:
        # data is immutable bytes and its certified digest was just checked.
        # Existing destination objects and the final full store still verify.
        _write_verified_object(hydrate_store,digest,data)


def pack_certified_delta(*, ledger,epoch,parent_manifest,parent_store,
                         target_manifest,target_store,archive, max_archive_bytes=None):
    """Write a fsynced complete delta archive, preserving certified full bytes.

    Only accepts TWO already certified and independently verified full snapshots.
    Atomic directory publication; never deletes the source, parent or journals.
    """
    if max_archive_bytes is not None and (type(max_archive_bytes) is not int or max_archive_bytes<4096):
        raise PatchError('invalid certified delta archive capacity budget')
    p0,p1=_commits(ledger,epoch)
    _,old=_manifest_at(parent_manifest,p0)
    target_raw,new=_manifest_at(target_manifest,p1)
    parent_store=Path(parent_store);target_store=Path(target_store)
    for store in (parent_store,target_store):
        if store.is_symlink() or not store.is_dir():
            raise PatchError('unsafe certified delta source store')
    archive=Path(archive)
    if archive.is_symlink() or archive.exists() or archive.parent.is_symlink():
        raise PatchError('refusing to overwrite existing certified delta archive')
    archive.parent.mkdir(parents=True,exist_ok=True)
    verify_shards(old,parent_store)
    verify_shards(new,target_store)
    parent_objects=shard_map(old)
    old_positions=_position_map(old)
    new_positions=_position_map(new)
    # Each shard is represented only once, regardless of tensor aliasing.
    first_positions={}
    for key,chunk in new_positions.items():
        first_positions.setdefault(chunk['sha256'],key)
    entries={}
    used_bytes=len(target_raw)
    with scratch_gate(archive.parent, _lock_stage):
        building=Path(tempfile.mkdtemp(prefix='.cert-delta-building-',dir=archive.parent))
        owner_fd=None
        try:
            owner_fd=open_lease(building/'.owner.lock',create=True)
            _lock_stage(owner_fd)
        except BaseException:
            if owner_fd is not None:os.close(owner_fd)
            shutil.rmtree(building,ignore_errors=True)
            raise
    try:
        objects=building/'objects';objects.mkdir()
        for target_digest,(name,index) in first_positions.items():
            chunk=new_positions[name,index];size=chunk['size']
            if target_digest in parent_objects:
                if parent_objects[target_digest]!=size:
                    raise PatchError('inconsistent reused certified shard')
                entries[target_digest]={'size':size,'mode':'reuse','base':target_digest}
                continue
            candidate=old_positions.get((name,index))
            if candidate is not None and candidate['size']!=size:
                candidate=None
            parent_bytes=(_safe_blob(parent_store,candidate['sha256'],size)
                          if candidate is not None else None)
            target_bytes=_safe_blob(target_store,target_digest,size)
            kind,blob=_encode(target_bytes,parent_bytes)
            if len(blob)>MAX_PAYLOAD_BYTES:
                raise PatchError('delta object exceeds payload limit')
            blob_digest=_sha(blob)
            path=objects/(blob_digest+'.delta')
            if not path.exists():
                if max_archive_bytes is not None and used_bytes+len(blob)+4096>max_archive_bytes:
                    raise PatchError('certified delta archive capacity budget exhausted')
                used_bytes+=len(blob)
                with path.open('xb') as f:
                    f.write(blob);f.flush();os.fsync(f.fileno())
            entries[target_digest]={'size':size,'mode':kind,
                    'base':candidate['sha256'] if kind=='xor-zlib' else None,
                    'blob':blob_digest,'compressed_bytes':len(blob)}
            del parent_bytes,target_bytes,blob
        payload={'format':FORMAT,'version':1,'epoch':epoch,
                 'parent_manifest':p0['manifest'],'parent_proposal':_digest(p0),
                 'target_manifest':p1['manifest'],'target_proposal':_digest(p1),
                 'target_semantic':p1['semantic'],'shards':entries}
        data=_canonical_json(payload)
        if max_archive_bytes is not None and used_bytes+len(data)+4096>max_archive_bytes:
            raise PatchError('certified delta archive metadata exceeds capacity budget')
        if len(data)>MAX_ARCHIVE_METADATA:
            raise PatchError('delta archive index exceeds limit')
        for name,raw in (('target.fmanifest',target_raw),('delta.json',data)):
            with (building/name).open('xb') as f:
                f.write(raw);f.flush();os.fsync(f.fileno())
        _fsync_dir(objects);_fsync_dir(building)
        with scratch_gate(archive.parent, _lock_stage):
            os.rename(building,archive)
        _fsync_dir(archive.parent)
        return {'epoch':epoch,'full_shard_bytes':sum(shard_map(new).values()),
                'archive_bytes':sum(p.stat().st_size for p in archive.rglob('*') if p.is_file()),
                'reused_shards':sum(1 for x in entries.values() if x['mode']=='reuse'),
                'delta_shards':sum(1 for x in entries.values() if x['mode']!='reuse')}
    finally:
        # The lock continues to cover all stages through rename/cleanup.
        # After clean publication, the small owner marker is harmless.
        try:
            with scratch_gate(archive.parent, _lock_stage):
                os.close(owner_fd)
                owner_fd=None
                if building.exists():shutil.rmtree(building)
        finally:
            if owner_fd is not None:os.close(owner_fd)


def _read_index(archive,ledger,epoch,parent_manifest):
    p0,p1=_commits(ledger,epoch)
    if archive.is_symlink() or not archive.is_dir():
        raise PatchError('unsafe or missing certified delta archive')
    if (archive/'objects').is_symlink() or not (archive/'objects').is_dir():
        raise PatchError('unsafe delta payload directory')
    raw=_checked_file(archive/'delta.json',MAX_ARCHIVE_METADATA)
    try:info=json.loads(raw)
    except (ValueError,UnicodeError) as exc:raise PatchError('invalid certified delta metadata') from exc
    if (not isinstance(info,dict) or
            set(info)!={'format','version','epoch','parent_manifest','parent_proposal',
                       'target_manifest','target_proposal','target_semantic','shards'} or
            info['format']!=FORMAT or info['version']!=1 or info['epoch']!=epoch or
            info['parent_manifest']!=p0['manifest'] or
            info['parent_proposal']!=_digest(p0) or
            info['target_manifest']!=p1['manifest'] or
            info['target_proposal']!=_digest(p1) or
            info['target_semantic']!=p1['semantic']):
        raise PatchError('delta archive does not match certified parent/child chain')
    _,parent=_manifest_at(parent_manifest,p0)
    target_raw=_checked_file(archive/'target.fmanifest',MAX_ARCHIVE_METADATA)
    if _sha(target_raw)!=p1['manifest']:
        raise PatchError('tampered target manifest in certified archive')
    target=parse_manifest(target_raw,max_state_bytes=2*1024**4)
    if semantic_shard_sha256(target)!=p1['semantic']:
        raise PatchError('tampered target checkpoint semantics')
    expected=shard_map(target)
    records=info['shards']
    if not isinstance(records,dict) or set(records)!=set(expected):
        raise PatchError('delta archive is missing certified shard records')
    parents=shard_map(parent)
    for digest,record in records.items():
        if not isinstance(record,dict) or not _is_sha(digest) or type(record.get('size')) is not int or record['size']!=expected[digest]:
            raise PatchError('invalid certified delta record')
        mode=record.get('mode')
        if mode=='reuse':
            if set(record)!={'size','mode','base'} or record['base']!=digest or parents.get(digest)!=record['size']:
                raise PatchError('untrusted reused delta shard')
        elif mode in ('xor-zlib','zlib'):
            if (set(record)!={'size','mode','base','blob','compressed_bytes'} or
                    not _is_sha(record['blob']) or
                    type(record['compressed_bytes']) is not int or
                    not 0<record['compressed_bytes']<=MAX_PAYLOAD_BYTES or
                    (mode=='zlib' and record['base'] is not None) or
                    (mode=='xor-zlib' and (not _is_sha(record['base']) or parents.get(record['base'])!=record['size']))):
                raise PatchError('invalid compressed certified delta record')
        else:raise PatchError('unknown certified delta encoding')
    return target,records,p1['manifest']


def verify_certified_delta(*,ledger,epoch,parent_manifest,parent_store,archive,
                           hydrate_store=None):
    """Reconstruct and independently SHA-verify every target shard.

    Optionally rehydrate a standard v1 shard store for existing EVAL/trainers.
    Rehydration does NOT authorize any journal deletion or epoch transition.
    """
    archive=Path(archive);parent_store=Path(parent_store)
    if parent_store.is_symlink() or not parent_store.is_dir():
        raise PatchError('unsafe certified parent store')
    target,records,manifest_digest=_read_index(archive,ledger,epoch,parent_manifest)
    if hydrate_store is not None:
        hydrate_store=Path(hydrate_store)
        if hydrate_store.is_symlink() or (hydrate_store.exists() and not hydrate_store.is_dir()):
            raise PatchError('unsafe certified delta hydration store')
    complete=0
    for target_digest,record in records.items():
        _verify_or_hydrate_record(archive,parent_store,target_digest,record,hydrate_store)
        complete+=record['size']
    if hydrate_store is not None:
        verify_shards(target,hydrate_store)
    return {'epoch':epoch,'verified_shards':len(records),'verified_bytes':complete,
            'manifest_sha256':manifest_digest}


def open_offline_verified_ledger(path, *, room, genesis, trusted):
    """Read-only, pinned-key view of an existing v2 quorum ledger.

    Does NOT create the database, take ownership of the trainer, cast votes,
    persist a new certificate, or infer trust from disk alone.  Caller supplies
    the original room/genesis and peer-key pins independently.
    """
    import sqlite3
    from .epoch_certificate_v46 import MAX_COMMITTEE
    path=Path(path)
    if (path.is_symlink() or not path.is_file() or path.parent.is_symlink()
            or not isinstance(room,str) or not room or not _is_sha(genesis)
            or not isinstance(trusted,dict) or not 1<=len(trusted)<=MAX_COMMITTEE
            or not all(isinstance(k,str) and k and callable(v) for k,v in trusted.items())):
        raise PatchError('offline ledger requires an existing safe database and pinned identities')
    ledger=object.__new__(CompactEpochLedger)
    ledger.room=room
    ledger.genesis=genesis
    ledger.peer='__offline_read_only__'
    ledger.signer=None
    ledger.committee=tuple(sorted(trusted))
    ledger.trusted=trusted
    ledger.majority=len(trusted)//2+1
    # Use the genuine historical CompactEpochLedger verification methods,
    # while prohibiting any write via SQLite query_only and mode=ro.
    ledger.db=sqlite3.connect(path.resolve().as_uri()+'?mode=ro',uri=True,timeout=10)
    try:
        ledger.db.execute('PRAGMA query_only=ON')
        row=ledger.db.execute("SELECT value FROM config WHERE key='fingerprint'").fetchone()
        if row is None or row[0]!=_digest([room,genesis,ledger.committee]):
            raise PatchError('offline ledger does not match pinned room/genesis/committee')
        return ledger
    except Exception:
        ledger.db.close()
        raise


def verified_certificate_chain(ledger,epoch):
    """Never trust a ledger whose earlier quorum chain has a gap or bad vote."""
    if type(epoch) is not int or not 2<=epoch<=100_000:
        raise PatchError('invalid historical epoch for certified delta')
    for i in range(1,epoch+1):
        if ledger.certified_epoch(i) is None:
            raise PatchError('incomplete quorum-certified epoch chain')
    return True


def hydrate_certified_delta(*,ledger,epoch,parent_manifest,parent_store,archive,
                            hydrate_store,output_manifest):
    """Publish a standard full manifest only AFTER all shards verify.

    Existing training/EVAL consumers only see a regular .fmanifest and verified
    content-addressed store. Failed hydration may leave reusable trusted blobs
    but can never publish a partial checkpoint manifest.
    """
    verified_certificate_chain(ledger,epoch)
    archive=Path(archive)
    hydrate_store=Path(hydrate_store)
    output_manifest=Path(output_manifest)
    if (output_manifest.is_symlink() or output_manifest.parent.is_symlink() or
            hydrate_store.is_symlink() or
            (hydrate_store.exists() and not hydrate_store.is_dir())):
        raise PatchError('unsafe certified hydration destination')
    # Avoid deleting or overwriting a previously published manifest.
    source=_checked_file(archive/'target.fmanifest',MAX_ARCHIVE_METADATA)
    if output_manifest.exists():
        if _checked_file(output_manifest,MAX_ARCHIVE_METADATA)!=source:
            raise PatchError('refusing to replace an existing checkpoint manifest')
    info=verify_certified_delta(ledger=ledger,epoch=epoch,
            parent_manifest=parent_manifest,parent_store=parent_store,
            archive=archive,hydrate_store=hydrate_store)
    if _sha(source)!=info['manifest_sha256']:
        raise PatchError('manifest changed during certified hydration')
    output_manifest.parent.mkdir(parents=True,exist_ok=True)
    if output_manifest.exists():
        if _checked_file(output_manifest,MAX_ARCHIVE_METADATA)!=source:
            raise PatchError('manifest appeared or changed during hydration')
    else:
        fd,temp=tempfile.mkstemp(prefix='.delta-hydrating-',suffix='.part',
                                  dir=output_manifest.parent)
        try:
            with os.fdopen(fd,'wb') as stream:
                stream.write(source);stream.flush();os.fsync(stream.fileno())
            # Refuse if an external writer published the manifest while
            # verifying; the offline caller must own its output directory.
            if output_manifest.exists():
                raise PatchError('manifest appeared during delta hydration')
            os.link(temp,output_manifest)
            _fsync_dir(output_manifest.parent)
        finally:Path(temp).unlink(missing_ok=True)
    return info
