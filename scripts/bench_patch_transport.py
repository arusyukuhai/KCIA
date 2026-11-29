#!/usr/bin/env python3
"""Local-only transport pacing benchmark. No real WAN or receiver is involved."""
from __future__ import annotations
import argparse
import asyncio
import hashlib
import statistics
import time

from patchlib.p2p import BulkPacer, transmit, patch_window


class NullSCTP:
    readyState='open'
    bufferedAmount=0
    def __init__(self):
        self.sent=0
    def send(self,frame):
        if isinstance(frame,bytes):
            self.sent+=len(frame)


async def bench(size_mib,rate_mib,repeats):
    # Stable bytes avoid measuring random-number generation / SHA inside run.
    data=b'kcia-patch-bench\0' * ((size_mib*1048576)//17+1)
    data=data[:size_mib*1048576]
    digest=hashlib.sha256(data).hexdigest()
    results=[]
    for _ in range(repeats):
        link=NullSCTP()
        start=time.monotonic()
        await transmit(link,data,max_bytes=len(data),known_digest=digest,
                       pacer=BulkPacer(rate_mib),compress=False,
                       window=patch_window())
        elapsed=time.monotonic()-start
        assert link.sent==len(data)
        results.append(elapsed)
    seconds=statistics.median(results)
    print(f'LOCAL ONLY size_mib={size_mib} rate_target_mib_s={rate_mib} '
          f'patch_window_kib={patch_window()//1024} '
          f'median_seconds={seconds:.4f} simulated_mib_s={size_mib/seconds:.2f}')
    print('This does NOT measure real WebRTC/TURN/Wi-Fi bandwidth or receiver throughput.')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--size-mib',type=int,default=6)
    p.add_argument('--rate-mib',type=float,default=128)
    p.add_argument('--repeats',type=int,default=3)
    args=p.parse_args()
    if not 1<=args.size_mib<=64 or not 1<=args.repeats<=10:
        p.error('size_mib must be 1..64, repeats 1..10')
    asyncio.run(bench(args.size_mib,args.rate_mib,args.repeats))

if __name__=='__main__':main()
