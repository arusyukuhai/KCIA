"""Offline-only, reference-audited GUI model shard mark/quarantine/sweep GC.

This subsystem never touches signed journals, immutable epoch stores, fast
resume, P2P snapshots, current GUI manifests, or shared-inode objects.

* PREVIEW: read-only, tentative; can run while a writer is alive.
* STAGE: explicit GUI-offline confirmation, exclusive *all peer* trainer locks,
  complete manifest scan, SHA verification, original inode checks, SAME-VOLUME
  atomic rename into a recovery-capable quarantine.
* PURGE: reacquire every lock and rescan *all* manifests; restore newly
  referenced shards, delete only still-unreferenced, exclusive files.
* RESTORE: move quarantined shards back to their original content addresses;
  never overwrite an existing shard.

Concurrent GUI EVAL processes may not honor .train.lock. Mutating modes must
only run after shutting down all KCIA GUI and background worker processes.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import time

from .core import PatchError
from .shards import MAX_SHARD_BYTES, MAX_SHARD_MANIFEST, parse_manifest, shard_map

_HEX = re.compile(r'^[0-9a-f]{64}$')
_PROFILE = re.compile(r'^peer-[0-9a-f]{16}$')
_RUN = re.compile(r'^gc-[0-9a-f]{24}$')
_MIB = 1024**2
_GIB = 1024**3
_MAX_SCANNED_FILES = 250_000
_MAX_MANIFESTS = 20_000
_MAX_CANDIDATES = 100_000
_MANIFEST_SUFFIXES = ('.shards.json', '.fmanifest')


def _is_dir(path):
    return path.is_dir() and not path.is_symlink()


def _safe_root(path, name):
    if path.is_symlink() or not path.is_dir():
        raise PatchError(f'{name} missing or symlink: {path}')
    return path


def _fsync_dir(directory):
    try:
        fd=os.open(directory, os.O_RDONLY|getattr(os, 'O_DIRECTORY', 0))
        try:os.fsync(fd)
        finally:os.close(fd)
    except OSError:
        # Some volumes do not permit syncing directories. File fsyncs and
        # explicit quarantine restoration still protect crash recovery.
        pass


def _atomic_json(path, value):
    if path.exists() or path.is_symlink():
        raise PatchError('refusing to replace an existing GC plan')
    payload=json.dumps(value,ensure_ascii=True,separators=(',',':'),sort_keys=True).encode('utf-8')
    fd=os.open(path, os.O_CREAT|os.O_EXCL|os.O_WRONLY|getattr(os, 'O_NOFOLLOW',0),0o600)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(payload)
            stream.flush();os.fsync(stream.fileno())
        _fsync_dir(path.parent)
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def _replace_state(path, state):
    temp=path.with_name('.new-state-'+secrets.token_hex(8))
    _atomic_json(temp, {'state':state,'updated_at':int(time.time())})
    try:
        os.replace(temp,path)
        _fsync_dir(path.parent)
    finally:
        temp.unlink(missing_ok=True)


def gui_paths(journal):
    journal=Path(journal).expanduser().absolute()
    profile=journal.parent.name
    room=journal.parent.parent.parent
    if (journal.name!='events.sqlite3' or journal.parent.parent.name!='peers' or
            not _PROFILE.fullmatch(profile) or room.parent.name!='rooms'):
        raise ValueError('GUI GC requires .../rooms/<room>/peers/peer-<16hex>/events.sqlite3')
    for ancestor in (room.parent,room.parent.parent):
        if ancestor.is_symlink():
            raise PatchError('symlink in KCIA GUI room ancestry')
    for path,name in ((room,'room'),(room/'peers','peer directory'),
                      (journal.parent,'profile directory'),(room/'models','models root'),
                      (room/'models'/profile,'GUI store'),
                      (room/'models'/profile/'objects','GUI object root'),
                      (room/'checkpoints','GUI checkpoint root')):
        _safe_root(path,name)
    if journal.is_symlink() or not journal.is_file():
        raise PatchError('signed journal must be an existing regular file')
    quarantine=room/'.gui-shard-gc-quarantine'/profile
    return journal,room,profile,room/'models'/profile,quarantine


@contextmanager
def _room_writer_locks(room, journal):
    """Use the same room-wide barrier and epoch lock audit as retention GC."""
    # Lazy import avoids the retention module's dependency on this module.
    from .checkpoint_retention_v15059 import _offline_barrier
    with _offline_barrier(room):
        yield


def _open_gc_lock(path):
    """Never lock a FIFO, device, symlink or multiply linked lock inode."""
    try:
        previous = path.lstat()
    except FileNotFoundError:
        previous = None
    if previous is not None and (not stat.S_ISREG(previous.st_mode) or previous.st_nlink != 1):
        raise PatchError('unsafe GC lock inode: ' + str(path))
    fd = os.open(path, os.O_CREAT | os.O_RDWR | getattr(os, 'O_NOFOLLOW', 0)
                 | getattr(os, 'O_NONBLOCK', 0), 0o600)
    try:
        st = os.fstat(fd)
        current = path.lstat()
        if (not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or
                not stat.S_ISREG(current.st_mode) or
                (st.st_dev, st.st_ino) != (current.st_dev, current.st_ino)):
            raise PatchError('unsafe GC lock inode: ' + str(path))
    except BaseException:
        os.close(fd)
        raise
    return fd


def _manifest_refs(room, *, maps=None):
    """Protect digests in *every* known room manifest, across all profiles."""
    refs=set();manifests=[];count=0;scanned=0
    skip_gc='.gui-shard-gc-quarantine'
    for directory, dirs, names in os.walk(room,topdown=True,followlinks=False):
        directory=Path(directory)
        kept=[]
        for name in dirs:
            d=directory/name
            if d.is_symlink():
                raise PatchError(f'room contains symlinked directory: {d}')
            if directory==room and name in (skip_gc,'.kcia-retention-quarantine'):
                continue
            # The immutable GUI object blobs cannot themselves contain
            # manifests; skip only this exact canonical objects subtree.
            if directory.parent==room/'models' and name=='objects':
                continue
            if directory.parent.parent==room/'models' and name=='objects':
                continue
            kept.append(name)
        dirs[:]=kept
        for name in names:
            scanned+=1
            if scanned>_MAX_SCANNED_FILES:
                raise PatchError('room too large to prove complete manifest reachability')
            path=directory/name
            if path.is_symlink() and name.endswith(_MANIFEST_SUFFIXES):
                raise PatchError(f'symlinked checkpoint manifest: {path}')
            if directory.is_relative_to(room/'checkpoints') and name.endswith(('.shards.json.tmp','.fmanifest.tmp','.shards.json.part','.fmanifest.part')):
                raise PatchError(f'unfinished checkpoint manifest requires review: {path}')
            if not name.endswith(_MANIFEST_SUFFIXES):continue
            meta=path.lstat()
            if not stat.S_ISREG(meta.st_mode) or meta.st_size>MAX_SHARD_MANIFEST:
                raise PatchError(f'unsafe or oversized checkpoint manifest: {path}')
            count+=1
            if count>_MAX_MANIFESTS:raise PatchError('too many checkpoint manifests')
            # Strictly reject incomplete/foreign manifests: falsely treating
            # them as zero references could destroy a recoverable checkpoint.
            from .shards import _open_regular
            with _open_regular(path) as fp:
                opened=os.fstat(fp.fileno())
                if (opened.st_dev,opened.st_ino,opened.st_size,opened.st_mtime_ns)!=(meta.st_dev,meta.st_ino,meta.st_size,meta.st_mtime_ns):
                    raise PatchError('manifest changed during GC open')
                contents=fp.read(meta.st_size+1)
                after=os.fstat(fp.fileno())
                if len(contents)!=meta.st_size or (after.st_size,after.st_mtime_ns)!=(meta.st_size,meta.st_mtime_ns):
                    raise PatchError('manifest changed during GC read')
            parsed=parse_manifest(contents,max_state_bytes=16*1024**4)
            pairs=shard_map(parsed)
            refs.update(pairs)
            if maps is not None:maps[path]=pairs
            manifests.append((str(path.relative_to(room)),meta.st_dev,meta.st_ino,
                              meta.st_size,meta.st_mtime_ns,
                              hashlib.sha256(contents).hexdigest()))
    if not manifests:raise PatchError('no valid checkpoint manifests: GC prohibited')
    return refs,tuple(sorted(manifests)),scanned


def _objects(store, refs):
    root=store/'objects';_safe_root(root,'object root')
    all_count=0;unused=[];skipped_links=0;unknown=0;all_size=0
    for folder in sorted(root.iterdir()):
        if folder.is_symlink():raise PatchError('symlink in GUI object store')
        if not folder.is_dir() or not re.fullmatch('[0-9a-f]{2}',folder.name):
            unknown+=1;continue
        for candidate in sorted(folder.iterdir()):
            st=candidate.lstat()
            if not stat.S_ISREG(st.st_mode):
                raise PatchError('symlink or non-file in content-addressed object tree')
            digest=candidate.name[:-6] if candidate.name.endswith('.shard') else ''
            if not _HEX.fullmatch(digest) or digest[:2]!=folder.name or not 0<st.st_size<=MAX_SHARD_BYTES:
                unknown+=1;continue
            all_count+=1;all_size+=st.st_size
            if digest in refs:continue
            if st.st_nlink!=1:
                skipped_links+=1;continue
            unused.append({'sha':digest,'size':st.st_size,
                           'dev':st.st_dev,'ino':st.st_ino,
                           'mtime_ns':st.st_mtime_ns,
                           'allocated':getattr(st,'st_blocks',0)*512})
            if len(unused)>_MAX_CANDIDATES:raise PatchError('too many orphan shards')
    return {'files':all_count,'logical_bytes':all_size,
            'candidates':unused,'unknown':unknown,'hardlink_skips':skipped_links}


def _verify_exact(path,record,*,check_original=True):
    if path.is_symlink():raise PatchError('symlink where GC shard expected')
    st=path.lstat()
    if (not stat.S_ISREG(st.st_mode) or st.st_nlink!=1 or
        st.st_size!=record['size'] or st.st_dev!=record['dev'] or
        st.st_ino!=record['ino'] or st.st_mtime_ns!=record['mtime_ns']):
        raise PatchError(f'GC shard changed after planning: {path}')
    h=hashlib.sha256()
    fd=os.open(path,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0)|getattr(os,'O_NONBLOCK',0))
    try:
        st2=os.fstat(fd)
        def identity(info):
            return (info.st_dev,info.st_ino,info.st_mode,info.st_nlink,info.st_size,info.st_mtime_ns)
        if identity(st2)!=identity(st):
            raise PatchError('GC shard changed during open')
        with os.fdopen(fd,'rb',closefd=False) as fp:
            remaining=record['size']
            while remaining:
                data=fp.read(min(1024*1024,remaining))
                if not data:raise PatchError('GC shard truncated during verification')
                h.update(data);remaining-=len(data)
            if fp.read(1) or identity(os.fstat(fd))!=identity(st) or identity(path.lstat())!=identity(st):
                raise PatchError('GC shard changed during verification')
    finally:os.close(fd)
    if h.hexdigest()!=record['sha']:
        raise PatchError(f'GC candidate digest mismatch: {path}')
    return st


def _blob(root,digest):
    if not _HEX.fullmatch(digest):raise PatchError('unsafe GC digest')
    return root/'objects'/digest[:2]/(digest+'.shard')


def _run_dir(quarantine,run_id):
    if not isinstance(run_id,str) or not _RUN.fullmatch(run_id):
        raise PatchError('invalid GUI GC run id')
    folder=quarantine/run_id
    _safe_root(folder,'GC run')
    return folder


def _plan(run,profile,store):
    plan_file=run/'plan.json'
    if plan_file.is_symlink() or not plan_file.is_file():
        raise PatchError('GUI GC plan missing/unsafe')
    if plan_file.stat().st_size>32*_MIB:
        raise PatchError('oversized GC plan')
    plan=json.loads(plan_file.read_bytes())
    if (not isinstance(plan,dict) or plan.get('version')!=1 or
        plan.get('profile')!=profile or plan.get('store')!=str(store) or
        not isinstance(plan.get('items'),list) or len(plan['items'])>_MAX_CANDIDATES):
        raise PatchError('invalid GC plan identity')
    seen=set()
    for entry in plan['items']:
        if (not isinstance(entry,dict) or set(entry)!=
            {'sha','size','dev','ino','mtime_ns','allocated'} or
            not _HEX.fullmatch(entry['sha']) or entry['sha'] in seen or
            any(type(entry[k]) is not int or entry[k]<0 for k in
                ('size','dev','ino','mtime_ns','allocated')) or
            not 0<entry['size']<=MAX_SHARD_BYTES):
            raise PatchError('invalid GC plan entry')
        seen.add(entry['sha'])
    return plan


def _ensure_offline(offline_confirmed):
    if not offline_confirmed:
        raise PatchError('mutating GUI GC requires --offline-confirmed after closing GUI, EVAL and all training workers')


def preview(journal):
    journal,room,profile,store,quarantine=gui_paths(journal)
    refs,manifests,_=_manifest_refs(room)
    inventory=_objects(store,refs)
    candidates=inventory.pop('candidates')
    summary={'mode':'preview','profile':profile,'room':str(room),
             'manifests':len(manifests),'referenced_digests':len(refs),
             'orphan_candidates':len(candidates),
             'candidate_logical_bytes':sum(x['size'] for x in candidates),
             'candidate_exclusive_allocated_bytes':sum(x['allocated'] for x in candidates),
             'candidates_are_provisional':True,**inventory}
    return summary


def stage(journal,*,offline_confirmed=False):
    _ensure_offline(offline_confirmed)
    journal,room,profile,store,quarantine=gui_paths(journal)
    with _room_writer_locks(room,journal):
        from .checkpoint_retention_v15059 import _has_pending, _safe_no_other_gc
        if _has_pending(room):raise PatchError('unresolved checkpoint retention quarantine; restore/purge first')
        _safe_no_other_gc(room)
        refs,manifests,_=_manifest_refs(room)
        inventory=_objects(store,refs)
        items=inventory['candidates']
        if not items:
            return {'mode':'quarantine','run_id':None,'files':0,'bytes':0}
        if quarantine.is_symlink():raise PatchError('unsafe GC quarantine root')
        quarantine.mkdir(parents=True,exist_ok=True,mode=0o700)
        if not _is_dir(quarantine):raise PatchError('unsafe quarantine')
        if store.stat().st_dev != quarantine.stat().st_dev:
            raise PatchError('GUI GC quarantine must be on the SAME volume as the store')
        # An unfinished prior transaction has to be restored or purged first;
        # otherwise repeat staging can make the recovery graph ambiguous.
        for old in quarantine.iterdir():
            if old.is_symlink():raise PatchError('symlink in quarantine root')
            if old.is_dir() and _RUN.fullmatch(old.name) and any((old/'objects').rglob('*.shard')):
                raise PatchError(f'prior quarantine {old.name} still contains shards; restore or purge it first')
        run_id='gc-'+secrets.token_hex(12)
        run=quarantine/run_id
        run.mkdir(mode=0o700)
        (run/'objects').mkdir(mode=0o700)
        _atomic_json(run/'plan.json',{'version':1,'profile':profile,
                                     'store':str(store),'items':items})
        _replace_state(run/'state.json','preparing')
        moved=0;bytes_=0
        try:
            # Manifest fingerprint check: a writer cannot change checkpoint
            # references between the sweep and moves without being detected.
            if _manifest_refs(room)[1]!=manifests:
                raise PatchError('checkpoint manifests changed during GUI GC staging')
            for entry in items:
                src=_blob(store,entry['sha']);dest=_blob(run,entry['sha'])
                _verify_exact(src,entry)
                dest.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
                if dest.exists() or dest.is_symlink():raise PatchError('GC quarantine destination exists')
                os.rename(src,dest)
                moved+=1;bytes_+=entry['size']
            _fsync_dir(store/'objects');_fsync_dir(run/'objects')
            if _manifest_refs(room)[1]!=manifests:
                raise PatchError('checkpoint manifests changed while GUI GC staged files')
            _replace_state(run/'state.json','staged')
        except BaseException:
            # No files are deleted. A partial, persistently journaled stage
            # can always be restored via --restore <run_id> after a crash.
            raise
        return {'mode':'quarantine','run_id':run_id,'files':moved,'bytes':bytes_,
                'note':'no disk space freed until --purge; --restore can undo quarantine'}


def _restore_items(run,store,plan,*,only=None):
    count=0;bytes_=0
    for entry in plan['items']:
        sha=entry['sha']
        if only is not None and sha not in only:continue
        src=_blob(run,sha);dst=_blob(store,sha)
        if not src.exists() and not src.is_symlink():continue
        _verify_exact(src,entry)
        if dst.exists() or dst.is_symlink():
            # Never overwrite another checkpoint writer's newly published blob.
            raise PatchError(f'cannot restore: canonical object already exists {dst}')
        _safe_root(dst.parent,'canonical object bucket')
        os.rename(src,dst)
        count+=1;bytes_+=entry['size']
    _fsync_dir(store/'objects');_fsync_dir(run/'objects')
    return count,bytes_


def restore(journal,run_id,*,offline_confirmed=False):
    _ensure_offline(offline_confirmed)
    journal,room,profile,store,quarantine=gui_paths(journal)
    with _room_writer_locks(room,journal):
        run=_run_dir(quarantine,run_id);plan=_plan(run,profile,store)
        state_file=run/'state.json'
        if state_file.is_symlink() or not state_file.is_file():
            raise PatchError('missing GC state')
        current=json.loads(state_file.read_text()).get('state')
        if current in ('purging','purged'):
            raise PatchError('GC purge already begun; full recovery requires external backup')
        if current not in ('preparing','staged','restored'):
            raise PatchError('invalid GC recovery state')
        count,bytes_=_restore_items(run,store,plan)
        _replace_state(run/'state.json','restored')
        return {'mode':'restore','run_id':run_id,'restored_files':count,'bytes':bytes_}


def purge(journal,run_id,*,offline_confirmed=False):
    _ensure_offline(offline_confirmed)
    journal,room,profile,store,quarantine=gui_paths(journal)
    with _room_writer_locks(room,journal):
        from .checkpoint_retention_v15059 import _has_pending
        if _has_pending(room):raise PatchError('unresolved checkpoint retention quarantine; restore/purge first')
        run=_run_dir(quarantine,run_id);plan=_plan(run,profile,store)
        state_file=run/'state.json'
        if state_file.is_symlink() or not state_file.is_file():
            raise PatchError('missing GC state')
        state=json.loads(state_file.read_text())
        if state.get('state') not in ('staged','purging'):
            raise PatchError('GC quarantine is incomplete or already restored; use --restore')
        refs,manifests,_=_manifest_refs(room)
        # Validate EVERY present staged file before deleting ANY. An arbitrary
        # change to a quarantined inode must fail closed, not be vacuumed.
        for item in plan['items']:
            src=_blob(run,item['sha'])
            if src.exists() or src.is_symlink():_verify_exact(src,item)
        if _manifest_refs(room)[1]!=manifests:
            raise PatchError('checkpoint manifest changed before GC purge')
        # If a checkpoint began referring to a staged shard since the first
        # pass, restore that shard instead of purging it.
        restored,restored_bytes=_restore_items(run,store,plan,only=refs)
        _replace_state(run/'state.json','purging')
        deleted=0;bytes_=0;estimated_freed=0
        for entry in plan['items']:
            src=_blob(run,entry['sha'])
            if not src.exists() and not src.is_symlink():continue
            if entry['sha'] in refs:continue
            if deleted % 128 == 0 and _manifest_refs(room)[1]!=manifests:
                raise PatchError('manifest references changed during GC purge')
            st=_verify_exact(src,entry)
            os.unlink(src)
            deleted+=1;bytes_+=entry['size']
            estimated_freed+=getattr(st,'st_blocks',0)*512
        if _manifest_refs(room)[1]!=manifests:
            raise PatchError('checkpoint manifests changed during final GC pass')
        _replace_state(run/'state.json','purged')
        _fsync_dir(run/'objects')
        return {'mode':'purge','run_id':run_id,'purged_files':deleted,
                'purged_logical_bytes':bytes_,
                'estimated_freed_bytes':estimated_freed,
                'restored_newly_referenced_files':restored,
                'restored_newly_referenced_bytes':restored_bytes,
                'note':'APFS clones and external hardlinks can alter actual freed capacity'}


def format_result(info):
    """Human-readable one-screen summary, with no promise of APFS freed space."""
    parts=['KCIA GUI SHARD GC '+info['mode'].upper()]
    for key,value in info.items():
        if key=='mode':continue
        if key.endswith('_bytes') and type(value) is int:
            parts.append(f'{key}: {value:,} ({value/_GIB:.3f} GiB)')
        else:parts.append(f'{key}: {value}')
    return '\n'.join(parts)
