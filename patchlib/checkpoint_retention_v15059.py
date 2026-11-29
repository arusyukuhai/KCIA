"""v150.59: OFFLINE, fail-closed, reversible retention of GUI effective snapshots.

No training data, live epochs, fast resume, certificates or non-effective
manifests are ever moved. Old GUI effective manifests and uniquely orphaned
content-addressed objects are moved into SAME-volume quarantine in one
recoverable transaction; purge requires an independent explicit confirmation.

Do not confuse local manifest reachability with proof of all external
consumers. All mutating calls require a user-confirmed, fully stopped KCIA.
"""
from __future__ import annotations

from contextlib import contextmanager, ExitStack
from . import platform_lock as fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import time

from .core import PatchError
from .gui_shard_gc_v15053 import (
    _PROFILE, _HEX, _RUN, _atomic_json, _replace_state, _fsync_dir,
    _safe_root, _manifest_refs, _blob, _verify_exact, _open_gc_lock,
)
from .online_storage_gc_v15057 import _online_gui_paths, _LOCK
from .shards import read_manifest, shard_map, _check_object

MIB=1024**2
GIB=1024**3
ROOT_NAME='.kcia-retention-quarantine'
PIN_NAME='.kcia-retention-pins.json'
MAX_OBJECTS=100_000
MAX_MANIFESTS=20_000
MAX_METADATA_FILES=20_000
MAX_METADATA_BYTES=16*MIB
EFFECTIVE=re.compile(r'^effective-[A-Za-z0-9_-]+\.shards\.json$')


def _check_file(path):
    if path.is_symlink():raise PatchError('symlinked retention file: '+str(path))
    st=path.lstat()
    if not stat.S_ISREG(st.st_mode):raise PatchError('nonregular retention file: '+str(path))
    return st


def _retirement_root(room):
    root=room/ROOT_NAME
    if root.is_symlink():raise PatchError('symlinked retention root')
    return root


def _run_root(room,profile,run_id):
    if not _RUN.fullmatch(run_id):raise PatchError('invalid retention run id')
    root=_retirement_root(room)/profile/run_id
    for path in (root.parent,root):
        if path.is_symlink():raise PatchError('unsafe retention quarantine path')
    return root


def _has_pending(room):
    root=_retirement_root(room)
    if not root.exists():return False
    _safe_root(root,'retention root')
    for profile in root.iterdir():
        if profile.is_symlink() or not profile.is_dir() or not _PROFILE.fullmatch(profile.name):
            raise PatchError('unknown retention quarantine profile')
        for run in profile.iterdir():
            if run.is_symlink() or not run.is_dir() or not _RUN.fullmatch(run.name):
                raise PatchError('unknown retention quarantine run')
            f=run/'state.json'
            if f.is_symlink():raise PatchError('symlinked retention run state')
            if not f.exists():
                # Transaction plan is written before the first file move.
                # An empty, failed initialization has no source data to
                # recover; a written plan without a state is restorable.
                if (not (run/'plan.json').exists() and
                        not any((run/'manifests').rglob('*')) and
                        not any((run/'objects').rglob('*'))):
                    continue
                return True
            st=_check_file(f)
            if st.st_size>4096:raise PatchError('oversized retention state')
            from .shards import _open_regular
            try:
                with _open_regular(f) as fp:
                    data=fp.read(4097)
                if len(data)>4096:raise PatchError('oversized retention state')
                status=json.loads(data)['state']
            except (ValueError,KeyError,OSError) as exc:raise PatchError('corrupt retention run state') from exc
            if status not in ('restored','purged'):
                return True
    return False


def assert_no_pending_retention(journal):
    """Detect a staged GUI retirement before any trainer initializes a DB.

    First-time GUI rooms may have no events.sqlite3 file yet, so probing the
    online GC path resolver (which requires an existing DB) would block fresh
    training. Resolve ONLY an exact GUI room layout, without following links.
    """
    path=Path(getattr(journal,'path',journal)).expanduser().absolute()
    if (re.fullmatch(r'epoch-[0-9]{8}\.sqlite3',path.name)
            and path.parent.name=='journals' and
            path.parent.parent.name=='events.sqlite3.live-epoch'):
        path=path.parent.parent.with_name('events.sqlite3')
    if (path.name!='events.sqlite3' or not _PROFILE.fullmatch(path.parent.name)
            or path.parent.parent.name!='peers' or
            path.parent.parent.parent.parent.name!='rooms'):
        return
    room=path.parent.parent.parent
    for ancestor in (room,room/'peers',path.parent):
        if ancestor.is_symlink():raise PatchError('symlinked GUI retention ancestor')
    if room.is_dir() and _has_pending(room):
        raise PatchError('unresolved checkpoint retention quarantine: restore or purge offline before training')


@contextmanager
def _offline_barrier(room):
    """Room-wide exclusive object writer barrier + signed trainer lock audit.

    Checks the base journal, retired epoch writers and stable online-GC locks.
    The explicit offline-confirmed requirement also covers GUI/EVAL readers
    that do not take trainer locks.
    """
    with ExitStack() as stack:
        for name in ('.gui-shard-gc-lock',_LOCK):
            path=room/name
            if path.is_symlink():raise PatchError('symlinked GC barrier')
            fd=_open_gc_lock(path)
            stack.callback(os.close,fd)
            try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError as exc:raise PatchError('active checkpoint reader/writer or another GC') from exc
        peers=room/'peers';_safe_root(peers,'room peers')
        for peer in sorted(peers.iterdir()):
            if peer.is_symlink() or not peer.is_dir() or not _PROFILE.fullmatch(peer.name):
                raise PatchError('unknown/symlinked peer in room')
            locks=[peer/'events.sqlite3.train.lock']
            cap=room/'.kcia-online-gc-peers'/(peer.name+'.lock')
            locks.append(cap)
            live=peer/'events.sqlite3.live-epoch'
            if live.is_symlink():raise PatchError('symlink in epoch journal path')
            if live.exists():
                _safe_root(live,'live epoch store')
                journals=live/'journals'
                if journals.is_symlink():raise PatchError('symlinked epoch journal directory')
                if journals.exists():
                    _safe_root(journals,'epoch journals')
                    for f in journals.iterdir():
                        if f.is_symlink():raise PatchError('symlinked epoch journal')
                        if f.is_file() and re.fullmatch(r'epoch-[0-9]{8}\.sqlite3(\.train\.lock)?',f.name):
                            locks.append(f if f.name.endswith('.train.lock') else Path(str(f)+'.train.lock'))
                        if len(locks)>4096:raise PatchError('too many epoch locks')
            for lock in set(locks):
                if lock.is_symlink() or lock.parent.is_symlink():
                    raise PatchError('symlinked trainer lock')
                if not lock.parent.exists():continue
                fd=_open_gc_lock(lock)
                stack.callback(os.close,fd)
                try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError as exc:
                    raise PatchError('active trainer or epoch writer (active KCIA trainer): '+str(lock)) from exc
        yield


def _metadata_pins(room, effective):
    """Conservative local reference detector for non-manifest control JSON.

    A named effective manifest referenced by a live room JSON status is pinned.
    Log files and SQLite are historical/dynamic, not authoritative path pins;
    external/unknown consumers require explicit operator confirmation.
    """
    all_bases={p.name.encode('utf-8'):p for p in effective}
    pinned=set()
    inspected=0
    for current,dirs,names in os.walk(room,topdown=True,followlinks=False):
        directory=Path(current)
        kept=[]
        for name in dirs:
            p=directory/name
            if p.is_symlink():raise PatchError('symlinked room metadata directory')
            if directory==room and name in (ROOT_NAME,'.gui-shard-gc-quarantine'):
                continue
            if directory.parent.parent==room/'models' and name=='objects':
                continue
            kept.append(name)
        dirs[:]=kept
        for name in names:
            if not (name.endswith('.json') or name.endswith('.request')) or name.endswith('.shards.json'):
                continue
            p=directory/name
            inspected+=1
            if inspected>MAX_METADATA_FILES:raise PatchError('too many metadata files to verify pins')
            st=_check_file(p)
            if st.st_size>MAX_METADATA_BYTES:raise PatchError('oversized room control metadata: '+str(p))
            contents=p.read_bytes()
            for basename,full in all_bases.items():
                if basename in contents:pinned.add(full)
    return pinned


def _explicit_pins(room, effective):
    file=room/PIN_NAME
    if not file.exists() and not file.is_symlink():return set()
    st=_check_file(file)
    if st.st_size>1024*1024:raise PatchError('oversized retention pins')
    try:data=json.loads(file.read_bytes())
    except ValueError as exc:raise PatchError('invalid retention pins JSON') from exc
    if set(data) != {'version','keep'} or data['version']!=1 or not isinstance(data['keep'],list):
        raise PatchError('invalid retention pins format')
    pins=set()
    for name in data['keep']:
        if not isinstance(name,str):raise PatchError('invalid pin name')
        path=Path(name)
        if len(path.parts)!=2 or path.is_absolute() or not _PROFILE.fullmatch(path.parts[0]) or not EFFECTIVE.fullmatch(path.parts[1]):
            raise PatchError('unsafe retention pin')
        dst=room/'checkpoints'/path
        if dst not in effective:raise PatchError('pinned checkpoint missing: '+str(dst))
        pins.add(dst)
    return pins


def _roots(room):
    """Return strict refs for all room manifests, using shared GC parser."""
    by_path={}
    _,fprints,scanned=_manifest_refs(room,maps=by_path)
    # The maps and fingerprints describe the very same verified bytes.
    # Do not reopen and parse a potentially different manifest.
    refs={room/name:(dev,ino,length,mtime,sha)
          for name,dev,ino,length,mtime,sha in fprints}
    return by_path,refs,scanned


def _effectives(room,by_path):
    result={}
    for p in by_path:
        rel=p.relative_to(room).parts
        if len(rel)==3 and rel[0]=='checkpoints' and _PROFILE.fullmatch(rel[1]) and EFFECTIVE.fullmatch(rel[2]):
            result[p]=rel[1]
    return result


def _record(path):
    st=_check_file(path)
    return {'size':st.st_size,'dev':st.st_dev,'ino':st.st_ino,
            'mtime_ns':st.st_mtime_ns,'allocated':getattr(st,'st_blocks',0)*512}


def _plan_retention(room,profile,keep_latest,min_age_hours,*,full_validation=False):
    if type(keep_latest) is not int or not 1<=keep_latest<=100:
        raise ValueError('keep-latest must be 1..100')
    if type(min_age_hours) is not int or not 0<=min_age_hours<=8760:
        raise ValueError('min-age-hours must be 0..8760')
    by_path,fingerprints,scanned=_roots(room)
    effective=_effectives(room,by_path)
    eligible=sorted((p for p,pr in effective.items() if pr==profile),
                    key=lambda p:(fingerprints[p][3],p.name),reverse=True)
    pinned=_explicit_pins(room,effective) | _metadata_pins(room,effective)
    keep=set(eligible[:keep_latest]) | pinned
    age_cutoff=time.time_ns()-min_age_hours*3600*10**9
    retire=[p for p in eligible if p not in keep and fingerprints[p][3]<age_cutoff]
    # Global references from *all* other manifests, including immutable
    # certified epoch views. Never use a same-profile-only reference graph.
    global_roots=set()
    for p,shards in by_path.items():
        if p not in retire:global_roots.update(shards)
    candidate={}
    for p in retire:
        for sha,size in by_path[p].items():
            if sha not in global_roots:
                existing=candidate.setdefault(sha,size)
                if existing!=size:raise PatchError('conflicting orphan shard sizes')
    if len(candidate)>MAX_OBJECTS:raise PatchError('too many candidate shards')
    store=room/'models'/profile
    _safe_root(store,'GUI profile store');_safe_root(store/'objects','GUI object root')
    blobs=[];skipped_links=0;missing=0
    for sha,size in sorted(candidate.items()):
        p=_blob(store,sha)
        if not p.exists():
            missing+=1
            continue
        stat_= _record(p)
        if stat_['size']!=size:raise PatchError('checkpoint shard size mismatch: '+str(p))
        if stat_['dev']!=store.stat().st_dev:raise PatchError('cross-volume shard')
        if stat_['dev']<=0:raise PatchError('invalid device number')
        if p.parent.is_symlink():raise PatchError('symlink in shard bucket')
        if p.stat().st_nlink>1:
            skipped_links+=1
            continue
        blobs.append({'sha':sha,**stat_})
    if missing:
        # Even retired checkpoints must be restorable before quarantine;
        # missing shards may be held externally, so require human review.
        raise PatchError(f'{missing} retired checkpoint shards missing; refuse retention')
    if full_validation:
        # Independently verify ALL surviving effective GUI snapshots can be
        # read from their local store before quarantining anything.
        for p in eligible:
            if p in retire:continue
            meta=read_manifest(p,max_state_bytes=16*1024**4)
            for sha,size in shard_map(meta).items():
                blob=_blob(store,sha)
                if blob.parent.is_symlink() or not _check_object(blob,sha,size):
                    raise PatchError('missing or corrupt retained checkpoint shard: '+str(blob))
        # Verify payload before any rename, not merely sha-like filenames.
        for item in blobs:_verify_exact(_blob(store,item['sha']),item)
    manifests=[]
    for p in retire:
        dev,ino,length,mtime,sha=fingerprints[p]
        manifests.append({'name':p.name,'sha256':sha,'size':length,
                          'dev':dev,'ino':ino,'mtime_ns':mtime})
    return {'version':1,'profile':profile,'room':str(room),
            'keep_latest':keep_latest,'min_age_hours':min_age_hours,
            'retired_manifests':manifests,'items':blobs,
            'protected_manifests':len(by_path)-len(retire),
            'effective_manifests':len(eligible),'pinned_count':len(pinned),
            'skipped_hardlinks':skipped_links,'manifest_fingerprints':[(str(p.relative_to(room)),*v) for p,v in fingerprints.items()],
            'candidate_logical_bytes':sum(i['size'] for i in blobs),
            'candidate_allocated_bytes':sum(i['allocated'] for i in blobs),
            'scanned_files':scanned}


def _checked_paths(journal):
    base,room,profile,store,_=_online_gui_paths(journal)
    _retirement_root(room)
    return base,room,profile,store


def preview(journal,*,keep_latest=3,min_age_hours=1):
    _,room,profile,_=_checked_paths(journal)
    if _has_pending(room):
        raise PatchError('unfinished retention quarantine; use --restore or --purge')
    plan=_plan_retention(room,profile,keep_latest,min_age_hours)
    return {'mode':'preview','profile':profile,'keep_latest':keep_latest,
            'effective_manifests':plan['effective_manifests'],
            'protected_manifests':plan['protected_manifests'],
            'retire_manifests':len(plan['retired_manifests']),
            'pin_protections':plan['pinned_count'],
            'candidate_objects':len(plan['items']),
            'candidate_gib':round(plan['candidate_logical_bytes']/GIB,4),
            'allocated_gib':round(plan['candidate_allocated_bytes']/GIB,4),
            'skipped_hardlinks':plan['skipped_hardlinks'],
            'note':'read-only estimate, NOT permission to delete; external pins are unknown'}


def _assert_offline(confirmed):
    if not confirmed:
        raise PatchError('stop ALL KCIA GUI/trainer/EVAL processes; pass --offline-confirmed')


def _safe_no_other_gc(room):
    old=room/'.gui-shard-gc-quarantine'
    if old.is_symlink():raise PatchError('symlinked old GC quarantine')
    if old.exists():
        for p in old.rglob('*'):
            if p.is_symlink():raise PatchError('symlinked old GC quarantine entry')
            if p.is_file() and p.suffix=='.shard':
                raise PatchError('old GUI GC quarantine not resolved; restore/purge first')


def _verify_manifest(path,item):
    st=_check_file(path)
    if st.st_nlink!=1:
        raise PatchError('hardlinked checkpoint manifest requires manual review: '+str(path))
    if (st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns) != (item['dev'],item['ino'],item['size'],item['mtime_ns']):
        raise PatchError('checkpoint manifest changed: '+str(path))
    h=hashlib.sha256(path.read_bytes()).hexdigest()
    if h!=item['sha256']:raise PatchError('checkpoint manifest SHA mismatch: '+str(path))


def _open_run(room,profile,run_id):
    run=_run_root(room,profile,run_id)
    _safe_root(run,'retention transaction')
    f=run/'plan.json';_check_file(f)
    if f.stat().st_size>48*MIB:raise PatchError('oversized retention plan')
    try:plan=json.loads(f.read_bytes())
    except ValueError as exc:raise PatchError('corrupt retention plan') from exc
    if (plan.get('version')!=1 or plan.get('room')!=str(room) or
            plan.get('profile')!=profile or
            not isinstance(plan.get('retired_manifests'),list) or
            not isinstance(plan.get('items'),list) or
            len(plan['items'])>MAX_OBJECTS or len(plan['retired_manifests'])>MAX_MANIFESTS):
        raise PatchError('invalid retention transaction identity')
    seen=set();shas=set()
    for m in plan['retired_manifests']:
        if (set(m)!={'name','sha256','size','dev','ino','mtime_ns'} or
                not EFFECTIVE.fullmatch(m['name']) or not _HEX.fullmatch(m['sha256']) or
                m['name'] in seen):raise PatchError('unsafe retention manifest plan')
        seen.add(m['name'])
    for i in plan['items']:
        if (set(i)!={'sha','size','dev','ino','mtime_ns','allocated'} or
                not _HEX.fullmatch(i['sha']) or i['sha'] in shas):
            raise PatchError('unsafe retention object plan')
        shas.add(i['sha'])
    s=run/'state.json'
    if not s.exists() and not s.is_symlink():
        # Crash after writing plan but before the first state fsync: moves
        # cannot have begun yet. Treat as a restorable preparing run.
        state='preparing'
    else:
        _check_file(s)
        try:state=json.loads(s.read_bytes())['state']
        except (KeyError,ValueError) as exc:raise PatchError('invalid retention state') from exc
    return run,plan,state


def stage(journal,*,keep_latest=3,min_age_hours=1,offline_confirmed=False):
    _assert_offline(offline_confirmed)
    _,room,profile,store=_checked_paths(journal)
    with _offline_barrier(room):
        if _has_pending(room):raise PatchError('unfinished retention transaction; restore/purge first')
        _safe_no_other_gc(room)
        plan=_plan_retention(room,profile,keep_latest,min_age_hours,full_validation=True)
        if not plan['retired_manifests']:
            return {'mode':'quarantine','run_id':None,'manifests':0,'objects':0}
        root=_retirement_root(room)
        root.mkdir(mode=0o700,exist_ok=True)
        profile_root=root/profile
        profile_root.mkdir(mode=0o700,exist_ok=True)
        if profile_root.stat().st_dev != store.stat().st_dev:
            raise PatchError('quarantine and objects must share volume')
        run_id='gc-'+secrets.token_hex(12)
        run=profile_root/run_id
        run.mkdir(mode=0o700)
        (run/'manifests').mkdir(mode=0o700)
        (run/'objects').mkdir(mode=0o700)
        _atomic_json(run/'plan.json',plan)
        _replace_state(run/'state.json','preparing')
        if _manifest_refs(room)[1] != tuple(tuple(v) for v in plan['manifest_fingerprints']):
            raise PatchError('room manifests changed after retention plan; restore transaction')
        # File-to-file SAME-VOLUME renames preserve inode and permit recovery
        # after a process crash without writing multi-GiB temporary copies.
        moved_manifests=0;moved_objects=0
        for item in plan['retired_manifests']:
            p=room/'checkpoints'/profile/item['name']
            q=run/'manifests'/item['name']
            _verify_manifest(p,item)
            if q.exists() or q.is_symlink():raise PatchError('quarantine manifest already exists')
            os.rename(p,q)
            moved_manifests+=1
        for item in plan['items']:
            p=_blob(store,item['sha']);q=_blob(run,item['sha'])
            _verify_exact(p,item)
            q.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            if q.exists() or q.is_symlink():raise PatchError('quarantine blob already exists')
            os.rename(p,q)
            moved_objects+=1
        _fsync_dir(room/'checkpoints'/profile)
        _fsync_dir(run/'manifests');_fsync_dir(run/'objects')
        _replace_state(run/'state.json','staged')
        return {'mode':'quarantine','run_id':run_id,
                'manifests':moved_manifests,'objects':moved_objects,
                'logical_gib':round(plan['candidate_logical_bytes']/GIB,4),
                'note':'no space freed; --restore is available before purge'}


def restore(journal,run_id,*,offline_confirmed=False):
    _assert_offline(offline_confirmed)
    _,room,profile,store=_checked_paths(journal)
    with _offline_barrier(room):
        run,plan,state=_open_run(room,profile,run_id)
        if state in ('purged','purging'):
            raise PatchError('purge already begun; full recovery requires external backup')
        if state not in ('preparing','staged','restored'):
            raise PatchError('invalid retention recovery state')
        restored_objects=restored_manifests=0
        # Restore shards before publishing manifests referring to them.
        for item in plan['items']:
            src=_blob(run,item['sha']);dst=_blob(store,item['sha'])
            if not src.exists() and not src.is_symlink():
                if dst.exists():_verify_exact(dst,item)
                else:raise PatchError('missing retention blob in both locations')
                continue
            _verify_exact(src,item)
            if dst.exists() or dst.is_symlink():raise PatchError('canonical blob conflict')
            if dst.parent.is_symlink():raise PatchError('symlinked canonical object bucket')
            dst.parent.mkdir(parents=True,exist_ok=True,mode=0o700)
            os.rename(src,dst);restored_objects+=1
        for item in plan['retired_manifests']:
            src=run/'manifests'/item['name']
            dst=room/'checkpoints'/profile/item['name']
            if not src.exists() and not src.is_symlink():
                if dst.exists():_verify_manifest(dst,item)
                else:raise PatchError('missing retention manifest in both locations')
                continue
            _verify_manifest(src,item)
            if dst.exists() or dst.is_symlink():raise PatchError('canonical manifest conflict')
            os.rename(src,dst);restored_manifests+=1
        _fsync_dir(store/'objects');_fsync_dir(room/'checkpoints'/profile)
        _replace_state(run/'state.json','restored')
        return {'mode':'restore','run_id':run_id,
                'manifests':restored_manifests,'objects':restored_objects}


def purge(journal,run_id,*,offline_confirmed=False,backup_verified=False):
    _assert_offline(offline_confirmed)
    if not backup_verified:
        raise PatchError('permanent purge requires --backup-verified; verify an external backup first')
    _,room,profile,store=_checked_paths(journal)
    with _offline_barrier(room):
        run,plan,state=_open_run(room,profile,run_id)
        if state not in ('staged','purging'):
            raise PatchError('retention is not fully staged or already finalized')
        _safe_no_other_gc(room)
        # No additional effective manifests may have appeared since the
        # snapshot: new writers would invalidate the old retention decision.
        remaining,fp,_=_roots(room)
        retired_names={m['name'] for m in plan['retired_manifests']}
        retired_paths={'checkpoints/'+profile+'/'+name for name in retired_names}
        expected={tuple(x) for x in plan['manifest_fingerprints'] if x[0] not in retired_paths}
        if {(str(p.relative_to(room)),*v) for p,v in fp.items()}!=expected:
            raise PatchError('new/changed manifest after quarantine; restore before purge')
        refs=set().union(*(set(d) for d in remaining.values())) if remaining else set()
        # New metadata pin created after staging requires restore, not purge.
        staged_files={room/'checkpoints'/profile/m['name'] for m in plan['retired_manifests']}
        if _metadata_pins(room,staged_files):
            raise PatchError('staged checkpoint is now referenced in room metadata; restore')
        pin_file=room/PIN_NAME
        if pin_file.exists() and any(m['name'] in pin_file.read_text() for m in plan['retired_manifests']):
            raise PatchError('pinned checkpoint appears in staged set; restore')
        if refs.intersection(i['sha'] for i in plan['items']):
            raise PatchError('new manifest references a quarantined shard; restore before purge')
        for m in plan['retired_manifests']:
            f=run/'manifests'/m['name']
            if f.exists() or f.is_symlink():_verify_manifest(f,m)
            elif state=='staged':raise PatchError('staged manifest absent')
        for i in plan['items']:
            f=_blob(run,i['sha'])
            if f.exists() or f.is_symlink():_verify_exact(f,i)
            elif state=='staged':raise PatchError('staged object absent')
        _replace_state(run/'state.json','purging')
        removed=0;estimated=0
        # No rollback after this point; the transaction is resumeable.
        for i in plan['items']:
            f=_blob(run,i['sha'])
            if not f.exists() and not f.is_symlink():continue
            st=_verify_exact(f,i)
            f.unlink();removed+=1;estimated+=getattr(st,'st_blocks',0)*512
        retired=0
        for m in plan['retired_manifests']:
            f=run/'manifests'/m['name']
            if not f.exists() and not f.is_symlink():continue
            _verify_manifest(f,m)
            f.unlink();retired+=1
        _fsync_dir(run/'objects');_fsync_dir(run/'manifests')
        _replace_state(run/'state.json','purged')
        return {'mode':'purge','run_id':run_id,'deleted_objects':removed,
                'deleted_manifests':retired,'estimated_freed_gib':round(estimated/GIB,4),
                'note':'APFS clones/snapshots may reduce actual recovered space'}
