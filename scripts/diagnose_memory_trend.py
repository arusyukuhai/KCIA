#!/usr/bin/env python3
"""Read-only KCIA worker RSS / MPS memory trend from .gui.log.

No journal, model, checkpoint or key file is opened or modified. Use --log
when your GUI rooms directory differs from the default macOS layout.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

FIELDS = re.compile(r'\b(rss_mib|budget_mib|available_mib|device_allocated_mib|device_driver_mib)=(-?\d+)')

def recent_lines(path: Path, max_bytes=8*1024*1024):
    with path.open('rb') as f:
        f.seek(0,2)
        size=f.tell()
        f.seek(max(0,size-max_bytes))
        if size>max_bytes:f.readline()
        yield from (line.decode('utf-8','replace') for line in f)

def parse_log(path: Path):
    if path.is_symlink() or not path.is_file():
        raise ValueError('refusing non-regular/symlink training log')
    snapshots=[]; warnings=[]
    for line in recent_lines(path):
        if 'KCIA MEMORY ' in line and 'KCIA MEMORY RECLAIM ' not in line:
            fields={k:int(v) for k,v in FIELDS.findall(line)}
            if 'rss_mib' in fields:
                snapshots.append(fields)
        if any(word in line for word in ('RSS PRESSURE HOLD','RSS CRITICAL',
                                          'CUDA out of memory', 'MPS backend out of memory',
                                          'torch.OutOfMemoryError')):
            warnings.append(line.strip()[-240:])
    return snapshots, warnings[-12:]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--log',type=Path,help='exact events.sqlite3.gui.log file')
    ap.add_argument('--rooms',type=Path,default=Path.home()/'Library/Application Support/KCIA/.kcia-gui/rooms')
    args=ap.parse_args()
    if args.log:
        paths=[args.log]
    else:
        root=args.rooms
        if root.is_symlink() or not root.is_dir():
            raise SystemExit('rooms root missing or symlink; use --log')
        paths=sorted((f for f in root.glob('*/peers/*.gui.log') if not f.is_symlink()),
                     key=lambda p:p.stat().st_mtime,reverse=True)[:12]
    if not paths:
        print('No GUI worker logs found. Start v150.26 and wait for KCIA MEMORY samples.')
        return
    for path in paths:
        samples,warnings=parse_log(path)
        print('\nLOG',path)
        if not samples:
            print('No KCIA MEMORY samples yet (v150.26 logs every ~30 seconds).')
        else:
            first,last=samples[0],samples[-1]
            def fmt(d,k):return str(d.get(k,'n/a'))
            print('samples:',len(samples),'RSS first/last/peak MiB:',fmt(first,'rss_mib'),
                  fmt(last,'rss_mib'),max(s['rss_mib'] for s in samples))
            print('budget MiB:',fmt(last,'budget_mib'),
                  'RAM available MiB:',fmt(last,'available_mib'))
            print('device allocated MiB first/last:',fmt(first,'device_allocated_mib'),
                  fmt(last,'device_allocated_mib'),
                  'driver last:',fmt(last,'device_driver_mib'))
            if len(samples)>=3:
                print('RSS delta per sample avg MiB:',round((last['rss_mib']-first['rss_mib'])/(len(samples)-1),2))
        for warning in warnings:
            print('WARNING',warning)
if __name__=='__main__':main()
