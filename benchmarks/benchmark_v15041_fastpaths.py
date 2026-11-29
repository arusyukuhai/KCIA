"""Repeatable CPU-only microbenchmarks (not real Qwen/MPS/WAN throughput)."""
from __future__ import annotations
import json
import statistics
import time
from types import SimpleNamespace
import torch
from patchlib.layer_offload import _factor_linear
from patchlib.chunked_causal_v15038 import qwen35_chunked_pt_loss
import torch.nn as nn


def bench(f,repeat=15):
    for _ in range(5): f()
    durations=[]
    for _ in range(repeat):
        begin=time.perf_counter();f();durations.append((time.perf_counter()-begin)*1000)
    return round(statistics.median(durations),3)


def run():
    torch.manual_seed(33)
    torch.set_num_threads(4)
    data={}
    for n in (1,16,128,1024):
        size_in,size_out,rank=512,768,8
        x=torch.randn(n,size_in)
        a,b,c,d=[torch.randn(dim,rank) for dim in (size_out,size_in,size_out,size_in)]
        spec=SimpleNamespace(shape=(size_out,size_in),parts=(a,b,c,d),kind='loha',rank=rank,alpha=rank,dense=False)
        def original():
            middle=torch.einsum('...i,ir,is->...rs',x,b,d)
            return torch.einsum('...rs,or,os->...o',middle,a,c) * (spec.alpha/spec.rank)
        def optimized():return _factor_linear(x,spec)
        assert torch.allclose(original(),optimized(),rtol=2e-4,atol=2e-4)
        old,new=bench(original),bench(optimized)
        data[f'loha_{n}_tokens']={'legacy_einsum_ms':old,'new_ms':new,'speedup':round(old/new,3)}
    # Training benchmark with small causal-LM head and exact same model/inputs.
    class Backbone(nn.Module):
        def __init__(self,v,h):
            super().__init__();self.embed=nn.Embedding(v,h);self.proj=nn.Linear(h,h)
        def forward(self,input_ids,**_kw):return SimpleNamespace(last_hidden_state=self.proj(self.embed(input_ids)))
    class Model(nn.Module):
        def __init__(self):
            super().__init__();self.model=Backbone(65536,128);self.lm_head=nn.Linear(128,65536,bias=False)
    model=Model();ids=torch.randint(0,65536,(1,128));batch={'input_ids':ids,'labels':ids.clone()}
    # Use chunk size override for a fair A/B on a single CPU process.
    import os
    previous=os.environ.get('KCIA_CLM_HEAD_CHUNK_TOKENS')
    try:
        for chunks in (16,64):
            os.environ['KCIA_CLM_HEAD_CHUNK_TOKENS']=str(chunks)
            def task():
                model.zero_grad(set_to_none=True)
                qwen35_chunked_pt_loss(model,batch)['loss'].backward()
            data[f'clm_head_{chunks}_tokens']={'forward_backward_ms':bench(task,repeat=6)}
    finally:
        if previous is None:os.environ.pop('KCIA_CLM_HEAD_CHUNK_TOKENS',None)
        else:os.environ['KCIA_CLM_HEAD_CHUNK_TOKENS']=previous
    data['clm_head_speedup']=round(data['clm_head_16_tokens']['forward_backward_ms']/
                                   data['clm_head_64_tokens']['forward_backward_ms'],3)
    data['context']='CPU-only microbenchmark (not Qwen3.5 end-to-end, MPS, EVAL or WAN)'
    return data

if __name__=='__main__':print(json.dumps(run(),ensure_ascii=False,indent=2))
