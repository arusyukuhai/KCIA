#!/usr/bin/env python3
"""Local codec / scheduler benchmark, not a WAN throughput test."""
import argparse, asyncio, hashlib, os, statistics, time
from patchlib.p2p import transmit

class Sink:
    readyState='open'
    bufferedAmount=0
    def __init__(self):self.total=0
    def send(self, frame):
        if isinstance(frame,bytes):self.total+=len(frame)

async def run(size_mib: int, repeats: int):
    size=size_mib*1024*1024
    # Float-like high-entropy + repeated nonzero content, to mimic differing
    # compression behavior in an LoHA patch (not a real signed FPEL export).
    raw=os.urandom(size//2)
    data=(raw+b'KCIAv15019-learning-state\0'*(size//50+2))[:size]
    digest=hashlib.sha256(data).hexdigest()
    durations=[]; actual=[]; lag=[]
    for _ in range(repeats):
        ch=Sink()
        ticks=[]; running=True
        async def heartbeat():
            before=asyncio.get_running_loop().time()
            while running:
                await asyncio.sleep(.01)
                after=asyncio.get_running_loop().time()
                ticks.append(max(0,after-before-.01));before=after
        watch=asyncio.create_task(heartbeat())
        t=time.perf_counter()
        try:
            await transmit(ch,data,max_bytes=size,known_digest=digest,
                           compress=True,window=2*1024*1024)
        finally:
            running=False
            await watch
        duration=time.perf_counter()-t
        durations.append(duration); actual.append(ch.total);lag.append(max(ticks,default=0))
    print(f'codec_local size_mib={size_mib} median_s={statistics.median(durations):.4f} '
          f'physical_mib={statistics.median(actual)/1048576:.2f} '
          f'max_heartbeat_lag_ms={max(lag)*1000:.2f}; NOT real WAN')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mib',type=int,default=8);p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args();assert 2<=a.mib<=64 and 1<=a.repeats<=10
    asyncio.run(run(a.mib,a.repeats))
