#!/usr/bin/env python3
"""KCIA local chart history diagnosis, read-only, no training-state mutation."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from patchlib.live_telemetry import history_samples, _archive_path
from patchlib.storage_location import choose_data_root


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root',type=Path,default=None,
                        help='parent of .kcia-gui, e.g. ~/Library/Application Support/KCIA')
    parser.add_argument('--room',help='optional exact room ID')
    args=parser.parse_args()
    root=(args.data_root.expanduser().resolve() if args.data_root
          else choose_data_root())
    telemetry=root/'.kcia-gui'/'telemetry'
    if not telemetry.is_dir() or telemetry.is_symlink():
        raise SystemExit('No local telemetry directory: '+str(telemetry))
    print('KCIA local chart history (read only):',telemetry)
    pattern='history-'+(args.room if args.room else '*')+'-*.jsonl'
    paths={p for p in telemetry.glob(pattern)
           if p.is_file() and not p.is_symlink() and not p.name.endswith('.archive.jsonl')}
    for archive in telemetry.glob(pattern+'.archive.jsonl'):
        if archive.is_file() and not archive.is_symlink():
            paths.add(archive.with_name(archive.name.removesuffix('.archive.jsonl')))
    for path in sorted(paths):
        archive=_archive_path(path)
        rows=history_samples(path,window_seconds=0,max_points=1600)
        def size(p):
            return round(p.stat().st_size/1024**2,2) if p.is_file() and not p.is_symlink() else 0
        print('\nPROFILE:',path.name)
        print('  live MiB:',size(path),'archive MiB:',size(archive))
        print('  preview samples:',len(rows))
        if rows:
            print('  first step:',rows[0]['steps'],'last step:',rows[-1]['steps'])
            print('  first wall timestamp:',rows[0].get('wall_time_epoch'),
                  'last wall timestamp:',rows[-1].get('wall_time_epoch'))
    if not paths:
        print('No local graph history found.')
    print('\nArchive stores a bounded approximation, not every raw measurement.')
    print('Measurements already truncated by releases before v150.29 cannot be recreated.')

if __name__=='__main__':
    main()
