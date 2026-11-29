"""Local CPU microbenchmarks: v148 GPT2-style dense vs v149 factorized; frozen Khatri-Rao cache.

No network access, no model download, no extrapolation to GPU or end-to-end LLM training.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time

import torch
from torch import nn

from patchlib.core import FactorDelta, FrozenDelta, UniversalAdapter


class Conv1D(nn.Module):
    """Minimal GPT-2 Conv1D semantics; no transformers import necessary."""
    def __init__(self, width):
        super().__init__()
        self.nf=width
        self.weight=nn.Parameter(torch.randn(width,width)*0.01)
        self.bias=nn.Parameter(torch.zeros(width))

    def forward(self, x):
        shape=x.size()[:-1]+(self.nf,)
        return torch.addmm(self.bias,x.view(-1,x.size(-1)),self.weight).view(shape)


Conv1D.__module__='transformers.pytorch_utils'


def median_ms(fn, rounds=12):
    for _ in range(3):
        fn()
    samples=[]
    for _ in range(rounds):
        started=time.perf_counter()
        fn()
        samples.append((time.perf_counter()-started)*1000)
    return round(statistics.median(samples), 4)


def run(dim=1024, rank=8, tokens=4, rounds=12):
    torch.set_num_threads(1)
    torch.manual_seed(2026149)
    model=nn.Sequential(Conv1D(dim))
    adapter=UniversalAdapter(model,'benchmark/gpt2','v149',kind='loha',rank=rank,target_scope='linear')
    for factor in adapter.groups[0].overlay.local.parts:
        with torch.no_grad():
            factor.normal_(std=.04)
    x=torch.randn(tokens,dim)
    times={}
    try:
        for flag,label in [('0','v148_dense'),('1','v149_factorized')]:
            os.environ['KCIA_FAST_FACTOR_LINEAR']=flag
            with torch.no_grad():
                times[label+'_forward_ms']=median_ms(lambda: model(x),rounds)
            def fwd_bwd():
                model.zero_grad(set_to_none=True)
                model(x).square().mean().backward()
            times[label+'_fwd_backward_ms']=median_ms(fwd_bwd,rounds)
    finally:
        os.environ.pop('KCIA_FAST_FACTOR_LINEAR',None)
    # Separate FrozenDelta instances ensure an uncached baseline is measured.
    spec=FactorDelta((dim,dim),'loha',rank,float(rank))
    parts=[torch.randn_like(p)*.04 for p in spec.parts]
    frozen=FrozenDelta(spec,parts)
    try:
        os.environ['KCIA_REMOTE_FACTOR_CACHE_MIB']='0'
        times['remote_uncached_forward_ms']=median_ms(lambda:frozen.linear_update(x),rounds)
        os.environ['KCIA_REMOTE_FACTOR_CACHE_MIB']='32'
        cached=FrozenDelta(spec,parts)
        cached.linear_update(x)
        times['remote_cached_forward_ms']=median_ms(lambda:cached.linear_update(x),rounds)
    finally:
        os.environ.pop('KCIA_REMOTE_FACTOR_CACHE_MIB',None)
    times['conv1d_forward_speedup']=round(times['v148_dense_forward_ms']/times['v149_factorized_forward_ms'],2)
    times['conv1d_fwd_backward_speedup']=round(times['v148_dense_fwd_backward_ms']/times['v149_factorized_fwd_backward_ms'],2)
    times['remote_cache_speedup']=round(times['remote_uncached_forward_ms']/times['remote_cached_forward_ms'],2)
    return dict(device='cpu', dtype='float32', dim=dim, rank=rank, tokens=tokens,
                note='single-layer local microbenchmark; not end-to-end WAN or LLM performance', **times)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--dim',type=int,default=1024)
    p.add_argument('--rank',type=int,default=8)
    p.add_argument('--tokens',type=int,default=4)
    p.add_argument('--rounds',type=int,default=12)
    args=p.parse_args()
    print(json.dumps(run(args.dim,args.rank,args.tokens,args.rounds),indent=2))
