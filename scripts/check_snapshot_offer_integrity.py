#!/usr/bin/env python3
"""Read-only forensic inspection of KCIA outgoing snapshot offers.

No private keys, journal payloads, or tensor bytes are printed or modified.
Can be run with the Python standard library from any working directory.
"""
import argparse
import hashlib
import json
from pathlib import Path


def check_shard(store: Path, digest: str, expected: int):
    if len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
        return 'bad-digest'
    p=store/'objects'/digest[:2]/(digest+'.shard')
    if p.is_symlink():return 'symlink'
    if not p.is_file():return 'missing'
    if p.stat().st_size!=expected:return 'wrong-size'
    h=hashlib.sha256()
    with p.open('rb') as inp:
        for chunk in iter(lambda:inp.read(1024*1024),b''):
            h.update(chunk)
    return 'ok' if h.hexdigest()==digest else 'bad-hash'


def inspect(offers_dir: Path, *, max_manifests=8):
    paths=sorted(offers_dir.glob('*.fmanifest'),key=lambda p:p.stat().st_mtime,reverse=True)
    print('OFFERS:',offers_dir,'count=',len(paths),flush=True)
    private_store=offers_dir.parent/'store'
    incoming_store=offers_dir.parent.parent/'objects'
    for path in paths[:max_manifests]:
        print('  MANIFEST:',path.name,'bytes=',path.stat().st_size,flush=True)
        if path.is_symlink():
            print('    INVALID: symlink manifest');continue
        try:
            manifest=json.loads(path.read_bytes())
            refs={}
            for spec in manifest['tensors']:
                for shard in spec['shards']:
                    refs[shard['sha256']]=shard['size']
            problem=[]
            for digest,size in refs.items():
                state=check_shard(private_store,digest,size)
                if state!='ok':
                    secondary=check_shard(incoming_store,digest,size)
                    problem.append((digest[:16],state,secondary))
            print('    OBJECTS:',len(refs),'healthy=',len(refs)-len(problem),'unavailable=',len(problem),flush=True)
            for d,state,secondary in problem[:12]:
                print(f'    FAILED: sha256={d} private={state} receive_store={secondary}',flush=True)
        except (OSError,ValueError,KeyError,TypeError,UnicodeError) as exc:
            print('    BAD MANIFEST:',type(exc).__name__,str(exc)[:160])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--room',default='9Ek519bAwBPxLfqEdQlbAkzU_lb1NxM5')
    p.add_argument('--limit',type=int,default=8)
    p.add_argument('--rooms-root',type=Path,default=Path.home()/'Library'/'Application Support'/'KCIA'/'.kcia-gui'/'rooms')
    args=p.parse_args()
    if '/' in args.room or '\\' in args.room or args.room in ('.','..'):
        p.error('room id must not contain path separators')
    root=args.rooms_root/args.room
    if not root.is_dir():
        raise SystemExit(f'Room directory not found: {root}')
    found=0
    for offers in sorted(root.glob('peers/*/events.sqlite3*.snapshots/offers/manifests')):
        if offers.is_dir():
            found+=1
            inspect(offers,max_manifests=max(1,min(args.limit,32)))
    if not found:
        print('No outgoing offers found for room:',args.room)

if __name__=='__main__':main()
