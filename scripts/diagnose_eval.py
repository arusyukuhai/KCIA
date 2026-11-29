"""Read-only KCIA EVAL/save diagnostics. Does not read private keys or mutate data."""
from __future__ import annotations
import argparse
import json
import os
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))


def diagnose(data_root, room_id=None, verify=False):
    from patchlib.room_manifest import load_manifest
    from patchlib.shards import read_manifest, shard_map, _blob_path, verify_shards
    base=Path(data_root).expanduser().resolve()/'.kcia-gui'/'rooms'
    print('KCIA EVAL diagnosis (read only)')
    print('rooms:',base)
    if not base.is_dir():
        print('No GUI rooms directory found. Check KCIA data root.');return
    rooms=([base/room_id] if room_id else sorted(p for p in base.iterdir() if p.is_dir()))
    for room in rooms:
        mpath=room/'manifest.json'
        if not mpath.is_file():continue
        print('\nROOM',room.name)
        try:
            model=load_manifest(mpath)['model']
            print('model:',model['id'],'revision:',model['revision'])
        except Exception as exc:
            print('ROOM MANIFEST INVALID:',type(exc).__name__,str(exc)[:320]);continue
        for req in sorted(room.glob('eval-snapshot-*.request')):
            print('pending save request:',req.name)
        for st in sorted(room.glob('eval-snapshot-*.status.json')):
            try:
                value=json.loads(st.read_text(encoding='utf8'))
                print('snapshot status:',st.name,'state:',value.get('state'),
                      'error:',str(value.get('error',''))[:320],
                      'checkpoint:',Path(value.get('checkpoint','')).name)
            except (OSError,ValueError) as exc:
                print('STATUS FILE INVALID:',st.name,str(exc)[:100])
        cpdir=room/'checkpoints'
        if not cpdir.is_dir():
            print('No checkpoint folder; save from a live worker first');continue
        manifests=sorted((p for p in cpdir.glob('*/*.shards.json') if p.is_file() and not p.is_symlink()),
                         key=lambda p:p.stat().st_mtime_ns,reverse=True)[:80]
        if not manifests:print('No saved checkpoint manifests found')
        from patchlib.eval_identity_v15024 import allowed_eval_revisions, require_checkpoint_identity
        ok=0
        allowed_cache={}
        for checkpoint in manifests:
            profile=checkpoint.parent.name
            store=room/'models'/profile
            try:
                state=read_manifest(checkpoint,max_state_bytes=2048*1024**3)
                if profile not in allowed_cache:
                    allowed_cache[profile]=allowed_eval_revisions(room,model,profile=profile)
                require_checkpoint_identity(state,model,
                                            allowed_revisions=allowed_cache[profile])
                if not store.is_dir():raise ValueError('shard store directory missing')
                shards=shard_map(state)
                for digest,n in shards.items():
                    target=_blob_path(store,digest)
                    if not target.is_file() or target.is_symlink() or target.stat().st_size!=n:
                        raise ValueError('missing/short shard '+digest[:12])
                if verify:verify_shards(state,store)
                ok+=1
                print('OK:',checkpoint.name,'profile:',profile,'seq:',state['seq'],
                      'tensors:',len(state['tensors']),'objects:',len(shards),
                      'GiB:',round(state['total_tensor_bytes']/1024**3,3),
                      'SHA256:',('verified' if verify else 'unchecked'))
            except Exception as exc:
                print('INVALID:',checkpoint.name,type(exc).__name__,str(exc)[:300])
        print('usable manifests:',ok,'of',len(manifests))
        # The GUI log is read only; show just recent EVAL/CHECKPOINT error lines.
        logs=sorted(room.glob('**/*.gui.log'),key=lambda x:x.stat().st_mtime_ns,reverse=True)
        for logfile in logs[:2]:
            print('training log:',logfile.relative_to(room))
            try:
                tail=logfile.read_bytes()[-32768:].decode('utf8','replace').splitlines()
                hits=[line[:300] for line in tail if any(w in line.upper() for w in
                      ('EVAL SNAPSHOT','CHECKPOINT SAVE','TRACEBACK','OUT OF MEMORY','RESOURCEBUDGETEXCEEDED'))]
                for line in hits[-8:]:print(' >',line)
            except OSError as exc:print('unreadable log',exc)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=None,help='KCIA working/data root (not .kcia-gui folder)')
    parser.add_argument('--room',default=None,help='Optional room ID')
    parser.add_argument('--verify-sha',action='store_true',help='Hash every saved shard; slower but stronger')
    args=parser.parse_args()
    if args.root is None:
        from patchlib.storage_location import choose_data_root
        args.root=choose_data_root()
    if args.room is not None:
        from patchlib.roomid import validate_room
        validate_room(args.room)
    diagnose(args.root,args.room,args.verify_sha)


if __name__=='__main__':main()
