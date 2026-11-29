"""Explicit offline access to certificate-bound delta checkpoint archives.

No destructive action is provided: a protected active checkpoint and signed
journal must not be deleted as a side effect of an archival experiment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import PatchError
from .epoch_delta_archive_v15045 import (
    open_offline_verified_ledger,verified_certificate_chain,
    pack_certified_delta,verify_certified_delta,hydrate_certified_delta,
)
from .identity import verifier_from_pem


def main(command,argv):
    parser=argparse.ArgumentParser(description='Offline, quorum-bound lossless delta archive (never deletes signed history)')
    parser.add_argument('--ledger',type=Path,required=True,help='Existing compact epoch v2 ledger SQLite')
    parser.add_argument('--trust',type=Path,required=True,help='Pinned trust JSON: room, genesis, public_keys:{peer:/path/key.pem}')
    parser.add_argument('--epoch',type=int,required=True,help='Target certified epoch >= 2')
    parser.add_argument('--parent-manifest',type=Path,required=True)
    parser.add_argument('--parent-store',type=Path,required=True)
    parser.add_argument('--archive',type=Path,required=True)
    if command=='epoch-delta-pack':
        parser.add_argument('--target-manifest',type=Path,required=True)
        parser.add_argument('--target-store',type=Path,required=True)
    elif command=='epoch-delta-hydrate':
        parser.add_argument('--output-manifest',type=Path,required=True)
        parser.add_argument('--output-store',type=Path,required=True)
    elif command!='epoch-delta-verify':
        parser.error('unsupported certified delta subcommand')
    args=parser.parse_args(argv)
    if args.trust.is_symlink() or not args.trust.is_file() or args.trust.stat().st_size>64*1024:
        raise PatchError('unsafe or missing trust configuration')
    payload=json.loads(args.trust.read_text(encoding='utf-8'))
    if (not isinstance(payload,dict) or set(payload)!={'room','genesis','public_keys'} or
            not isinstance(payload['public_keys'],dict)):
        raise PatchError('invalid pinned trust configuration')
    trusted={key:verifier_from_pem(Path(path)) for key,path in payload['public_keys'].items()}
    ledger=open_offline_verified_ledger(args.ledger,room=payload['room'],
            genesis=payload['genesis'],trusted=trusted)
    try:
        verified_certificate_chain(ledger,args.epoch)
        common=dict(ledger=ledger,epoch=args.epoch,parent_manifest=args.parent_manifest,
            parent_store=args.parent_store,archive=args.archive)
        if command=='epoch-delta-pack':
            result=pack_certified_delta(**common,target_manifest=args.target_manifest,
                                      target_store=args.target_store)
        elif command=='epoch-delta-hydrate':
            result=hydrate_certified_delta(**common,hydrate_store=args.output_store,
                                          output_manifest=args.output_manifest)
        else:
            result=verify_certified_delta(**common)
        print(json.dumps({'command':command,'result':result,
              'notice':'No full checkpoint, journal, or shard was automatically deleted.'},
              ensure_ascii=False,sort_keys=True,indent=2))
        return 0
    finally:ledger.close()
