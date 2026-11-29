#!/usr/bin/env python3
"""Apply only the public GET /api/rooms CORS header to the KCIA Nim server."""
import argparse
from pathlib import Path

HEADER='    headers["Access-Control-Allow-Origin"]="*"\n'
def transform(source):
    start=source.index('proc directoryHandler(request:Request)')
    end=source.index('\nproc ', start+1)
    block=source[start:end]
    if 'headers["Access-Control-Allow-Origin"]' in block:
        if HEADER in block:return source
        raise ValueError('Existing CORS configuration differs; inspect manually.')
    anchor='    request.respond(200,headers,$(%*{"rooms":resultRows,"limit":MaxListedRooms}))'
    if block.count(anchor)!=1:raise ValueError('Unexpected directory handler; no file changed.')
    return source[:start]+block.replace(anchor,HEADER+anchor)+source[end:]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,default=Path.cwd())
    p.add_argument('--check',action='store_true')
    args=p.parse_args();file=args.repo/'src/main.nim'
    raw=file.read_bytes();old=raw.decode('utf-8');new=transform(old)
    if new==old:print('Already enabled:',file);return
    if args.check:print('Patch applicable:',file);return
    file.write_bytes(new.encode('utf-8'));print('Updated:',file)
    print('Rebuild the signal container on the VPS; no WebSocket or data changes.')
if __name__=='__main__':main()
