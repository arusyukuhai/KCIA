#!/usr/bin/env python3
"""Read-only report of KCIA model IDs with equivalent creation identity.

This does not delete, merge, move, or modify checkpoints or journal files.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from patchlib.room_manifest import load_manifest, room_creation_identity


def duplicate_groups(workdir: Path) -> list[dict]:
    base = Path(workdir) / '.kcia-gui' / 'rooms'
    groups: dict[str,list[dict]] = collections.defaultdict(list)
    if not base.exists():
        return []
    for path in sorted(base.glob('*/manifest.json')):
        if path.is_symlink():
            continue
        try:
            manifest = load_manifest(path)
            if manifest.get('version') != 2:
                continue
            digest = room_creation_identity(manifest)
            groups[digest].append({
                'room_id': path.parent.name,
                'model': manifest['model']['id'],
                'revision': manifest['model']['revision'],
                'datasets': [source['repo'] for source in manifest['datasets']['sources']],
                'path': str(path),
            })
        except (OSError, ValueError, KeyError):
            continue
    return [
        {'model_identity_sha256': digest, 'count': len(rows), 'rooms': rows}
        for digest, rows in sorted(groups.items()) if len(rows) > 1
    ]


def main():
    parser=argparse.ArgumentParser(description='List identically configured KCIA model rooms without changing them')
    parser.add_argument('--workdir',default=None,help='KCIA data root; defaults to the GUI data directory')
    args=parser.parse_args()
    if args.workdir is None:
        from patchlib.storage_location import choose_data_root
        args.workdir=choose_data_root()
    result=duplicate_groups(Path(args.workdir))
    print(json.dumps({'duplicate_groups':result,'group_count':len(result),'read_only':True},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
