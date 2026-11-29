"""Microbenchmarks for v150.42. Standalone: python tests/benchmark_v15042_fastpaths.py

Numbers are local CPU microbenchmarks, NOT end-to-end Qwen speedups.
"""
from __future__ import annotations

import statistics
import tempfile
import time
from pathlib import Path

import torch

from patchlib.core import _loha_hybrid_factor_product
from patchlib.layer_offload import _mapping
from patchlib.disk_adamw import DiskAdamW


def measure(fn, *, repeats=9, warmup=3):
    for _ in range(warmup):
        fn()
    samples=[]
    for _ in range(repeats):
        start=time.perf_counter()
        fn()
        samples.append(time.perf_counter()-start)
    return statistics.median(samples)*1000


def benchmark():
    torch.set_num_threads(2)
    print('CPU-only PyTorch microbenchmarks, median milliseconds (lower is better)')
    for in_features,out_features,tokens,rank in ((2048,4096,512,8),(128,150000,8,8)):
        g=torch.Generator().manual_seed(42)
        a,b,c,d=(torch.randn(dim,rank,generator=g) for dim in
                   (out_features,in_features,out_features,in_features))
        x=torch.randn(tokens,in_features,generator=g)
        old=lambda:torch.einsum('...rs,or,os->...o',
                                torch.einsum('...i,ir,is->...rs',x,b,d),a,c)
        new=lambda:_loha_hybrid_factor_product(x,[a,b,c,d],rank,rank)
        with torch.no_grad():
            before=measure(old)
            after=measure(new)
        print(f'LoHA {tokens} tokens, {in_features}->{out_features}: '
              f'einsum {before:.3f} ms, hybrid {after:.3f} ms, {before/after:.2f}x')

    with tempfile.TemporaryDirectory(prefix='kcia-speed-') as d:
        p=Path(d)/'weight.f32'
        torch.arange(65536,dtype=torch.float32).numpy().tofile(p)
        traditional=lambda:torch.from_file(str(p),shared=True,size=65536,
                                           dtype=torch.float32).view(256,256)
        retained=lambda:_mapping(p,(256,256),torch.float32,'cpu')
        before=measure(traditional,repeats=200)
        after=measure(retained,repeats=200)
        print(f'CPU mapped-weight reopen: {before*1000:.1f} us vs '
              f'cache {after*1000:.1f} us, {before/after:.2f}x')

    with tempfile.TemporaryDirectory(prefix='kcia-adam-') as d:
        # Separate optimizers with identical random gradients (no fsync in loop).
        params_a=[torch.nn.Parameter(torch.zeros(8,8)) for _ in range(40)]
        params_b=[torch.nn.Parameter(torch.zeros(8,8)) for _ in range(40)]
        a=DiskAdamW([(str(i),p) for i,p in enumerate(params_a)],Path(d)/'old')
        b=DiskAdamW([(str(i),p) for i,p in enumerate(params_b)],Path(d)/'new')
        for aa,bb in zip(params_a,params_b):
            aa.grad=torch.ones_like(aa)*0.1
            bb.grad=torch.ones_like(bb)*0.1
        def uncached(p,key):
            return tuple(torch.from_file(str(a.directory/f'{key}.{suffix}.f32'),
                          shared=True,size=p.numel(),dtype=torch.float32).view(p.shape)
                         for suffix in ('m','v'))
        a._mapped_moments=uncached
        before=measure(a.step,repeats=15,warmup=3)
        after=measure(b.step,repeats=15,warmup=3)
        print(f'Disk AdamW 40 small factors: reopen {before:.3f} ms vs '
              f'cached {after:.3f} ms, {before/after:.2f}x')


if __name__=='__main__':
    benchmark()
