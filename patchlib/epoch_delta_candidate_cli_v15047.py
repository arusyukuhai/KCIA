"""Offline read-only verification of an uncommitted delta-first proposal.

The trust roots and parent certificate come from the independently pinned
ledger, not from files supplied by an untrusted source. No vote is cast here.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from .core import PatchError
from .epoch_delta_archive_v15045 import (
    open_offline_verified_ledger, _checked_file, MAX_ARCHIVE_METADATA, _fsync_dir,
)
from .epoch_delta_candidate_v15047 import (
    verify_delta_candidate,reclaim_abandoned_delta_candidates,
)
from .identity import verifier_from_pem
from .shards import read_manifest,verify_shards


def main(action,argv):
    if action=='epoch-delta-candidate-reclaim':
        p=argparse.ArgumentParser(description='Remove ONLY unowned private delta-first write stages')
        p.add_argument('--candidate-directory',type=Path,required=True)
        args=p.parse_args(argv)
        n,bytes_freed=reclaim_abandoned_delta_candidates(args.candidate_directory)
        print(json.dumps({'removed_stages':n,'reclaimed_bytes':bytes_freed}))
        return 0
    p=argparse.ArgumentParser(description='Pinned quorum delta-first candidate verification (never deletes signed history)')
    p.add_argument('--ledger',type=Path,required=True)
    p.add_argument('--trust',type=Path,required=True)
    p.add_argument('--parent-manifest',type=Path,required=True)
    p.add_argument('--parent-store',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    if action=='epoch-delta-candidate-hydrate':
        p.add_argument('--output-store',type=Path,required=True)
        p.add_argument('--output-manifest',type=Path,required=True)
    elif action!='epoch-delta-candidate-verify':
        p.error('unknown candidate subcommand')
    args=p.parse_args(argv)
    cfg=json.loads(_checked_file(args.trust,65536))
    if (not isinstance(cfg,dict) or set(cfg)!= {'room','genesis','public_keys'} or
        not isinstance(cfg['public_keys'],dict)):
        raise PatchError('invalid pinned quorum trust configuration')
    trusted={key:verifier_from_pem(Path(path)) for key,path in cfg['public_keys'].items()}
    ledger=open_offline_verified_ledger(args.ledger,room=cfg['room'],genesis=cfg['genesis'],trusted=trusted)
    try:
        proposal=json.loads(_checked_file(args.candidate/'proposal.json',MAX_ARCHIVE_METADATA))
        if not isinstance(proposal,dict) or type(proposal.get('epoch')) is not int:
            raise PatchError('invalid delta-first proposed epoch')
        if action=='epoch-delta-candidate-hydrate':
            cert=ledger.certified_epoch(proposal['epoch'])
            if cert is None or cert['proposal']!=proposal:
                raise PatchError('refusing to publish a checkpoint before quorum certification')
            output=args.output_manifest
            if output.is_symlink() or output.exists() or output.parent.is_symlink():
                raise PatchError('refusing to overwrite an existing checkpoint manifest')
            result=verify_delta_candidate(ledger=ledger,proposal=proposal,
                parent_manifest=args.parent_manifest,parent_store=args.parent_store,
                archive=args.candidate,hydrate_store=args.output_store)
            # Only publish the existing verified full manifest after complete
            # reconstruction and byte-level checking.
            body=_checked_file(args.candidate/'target.fmanifest',MAX_ARCHIVE_METADATA)
            if hashlib.sha256(body).hexdigest()!=result['manifest_sha256']:
                raise PatchError('manifest changed during delta-first hydration')
            output.parent.mkdir(parents=True,exist_ok=True)
            fd,tmp=tempfile.mkstemp(prefix='.delta-first-hydrate-',dir=output.parent)
            try:
                with os.fdopen(fd,'wb') as stream:
                    stream.write(body);stream.flush();os.fsync(stream.fileno())
                if output.exists():raise PatchError('output manifest appeared during hydration')
                # Cross-process replace is deliberately NOT used on an active
                # manifest. Operator must own a fresh output destination.
                os.link(tmp,output)
                _fsync_dir(output.parent)
            finally:Path(tmp).unlink(missing_ok=True)
        else:
            result=verify_delta_candidate(ledger=ledger,proposal=proposal,
                parent_manifest=args.parent_manifest,parent_store=args.parent_store,
                archive=args.candidate)
        print(json.dumps({'action':action,'result':result,
            'warning':'No signed journal or certified object was removed.'},ensure_ascii=False,indent=2))
        return 0
    finally:ledger.close()
