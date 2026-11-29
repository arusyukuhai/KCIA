"""CPU-only microbenchmark; not a measured real-world WAN/LLM speedup."""
import json
import os
import statistics
import time
import argparse

import torch
from torch import nn
from patchlib.core import UniversalAdapter


def run(dim=1024,rank=8,tokens=4,trials=12):
    torch.set_num_threads(1)
    torch.manual_seed(331)
    model=nn.Sequential(nn.Linear(dim,dim,bias=False))
    adapter=UniversalAdapter(model,'bench/model','fixed',kind='loha',rank=rank,target_scope='linear')
    for factor in adapter.groups[0].overlay.local.parts:
        with torch.no_grad():factor.normal_(std=.03)
    inp=torch.randn(tokens,dim)
    numbers={}
    with torch.no_grad():
        for flag,label in [('0','dense_v147'),('1','factorized_v148')]:
            os.environ['KCIA_FAST_FACTOR_LINEAR']=flag
            for _ in range(3):model(inp)
            elapsed=[]
            for _ in range(trials):
                started=time.perf_counter();model(inp);elapsed.append((time.perf_counter()-started)*1000)
            numbers[label]=round(statistics.median(elapsed),3)
        os.environ['KCIA_FAST_FACTOR_LINEAR']='1'
    numbers['speedup_factor']=round(numbers['dense_v147']/max(.00001,numbers['factorized_v148']),3)
    numbers.update(dict(dim=dim,rank=rank,tokens=tokens,device='cpu',dtype='float32',kind='loha',
                        note='microbenchmark single Linear forward; model-level throughput not assessed'))
    return numbers


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--dim',type=int,default=1024)
    ap.add_argument('--rank',type=int,default=8);ap.add_argument('--tokens',type=int,default=4)
    a=ap.parse_args();print(json.dumps(run(a.dim,a.rank,a.tokens),indent=2))
