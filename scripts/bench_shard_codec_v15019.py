#!/usr/bin/env python3
"""Local immutable shard codec benchmark, NOT a Mac/Colab WAN measurement."""
import argparse, asyncio, hashlib, os, statistics, tempfile, time
from pathlib import Path
from patchlib.shardp2p import send_shard
from patchlib.shards import _blob_path

class Sink:
    readyState='open'
    bufferedAmount=0
    def __init__(self):self.total=0
    def send(self,frame):
        if isinstance(frame,bytes):self.total+=len(frame)

async def run(mib,repeats):
    half=os.urandom(mib*1048576//2)
    data=half+b'Z'*(mib*1048576-len(half))
    digest=hashlib.sha256(data).hexdigest()
    with tempfile.TemporaryDirectory() as td:
        store=Path(td)
        blob=_blob_path(store,digest);blob.parent.mkdir(parents=True,exist_ok=True);blob.write_bytes(data)
        durations=[];lags=[];physical=[]
        for _ in range(repeats):
            ch=Sink();running=True;ticks=[]
            async def watch():
                previous=asyncio.get_running_loop().time()
                while running:
                    await asyncio.sleep(.01)
                    current=asyncio.get_running_loop().time()
                    ticks.append(max(0,current-previous-.01));previous=current
            ticker=asyncio.create_task(watch())
            t=time.perf_counter()
            try:
                await send_shard(ch,store,digest,len(data),compress=True,window=2*1024*1024)
            finally:
                running=False;await ticker
            durations.append(time.perf_counter()-t);lags.append(max(ticks,default=0));physical.append(ch.total)
        print(f'shard_codec_local size_mib={mib} median_s={statistics.median(durations):.4f} '
              f'physical_mib={statistics.median(physical)/1048576:.2f} '
              f'max_heartbeat_lag_ms={max(lags)*1000:.2f}; NOT real WAN')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mib',type=int,default=8);p.add_argument('--repeats',type=int,default=3)
    a=p.parse_args();assert 2<=a.mib<=64 and 1<=a.repeats<=10
    asyncio.run(run(a.mib,a.repeats))
