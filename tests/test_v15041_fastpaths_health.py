"""Regression tests for faster factorized offload and honest GUI pause states."""
import time
from types import SimpleNamespace

import pytest
import torch

from patchlib.layer_offload import _factor_linear
from patchlib.training_health_v15041 import classify_training
from patchlib.live_telemetry import LocalTelemetry, recent_samples
from patchlib.chunked_causal_v15038 import _chunk_size


def _legacy(x, a, b, c, d, scale):
    mid = torch.einsum('...i,ir,is->...rs', x, b, d)
    return torch.einsum('...rs,or,os->...o', mid, a, c) * scale


def test_optimized_loha_forward_and_all_gradients_match():
    torch.manual_seed(42)
    a,b,c,d = [torch.randn(n, 8, requires_grad=True) for n in (96,80,96,80)]
    x = torch.randn(6,80,requires_grad=True)
    spec = SimpleNamespace(shape=(96,80),dense=False,kind='loha',
                           parts=(a,b,c,d),rank=8,alpha=8)
    result = _factor_linear(x,spec)
    expected = _legacy(x,a,b,c,d,1)
    assert torch.allclose(result,expected,atol=2.e-4,rtol=2.e-5)
    actual_grads = torch.autograd.grad(result.square().mean(),[x,a,b,c,d],retain_graph=True)
    expected_grads = torch.autograd.grad(expected.square().mean(),[x,a,b,c,d])
    for actual,ref in zip(actual_grads,expected_grads):
        assert torch.allclose(actual,ref,atol=3.e-4,rtol=3.e-5)


def test_large_head_avoids_expanded_factor_gemm(monkeypatch):
    import patchlib.core as core
    def forbidden(*args,**kwargs):
        raise AssertionError('never allocate expanded factor GEMM for vocabulary head')
    monkeypatch.setattr(core,'_linear_factor_product',forbidden)
    a,b,c,d = [torch.randn(n,8) for n in (150000,32,150000,32)]
    x=torch.randn(1,32)
    spec=SimpleNamespace(shape=(150000,32),dense=False,kind='loha',
                         parts=(a,b,c,d),rank=8,alpha=8)
    y=_factor_linear(x,spec)
    assert y.shape==(1,150000)
    assert torch.isfinite(y).all()


def test_chunk_auto_cpu_and_manual_override(monkeypatch):
    hidden=torch.empty(2,4,8)
    monkeypatch.delenv('KCIA_CLM_HEAD_CHUNK_TOKENS',raising=False)
    assert _chunk_size(hidden,128000)==64
    assert _chunk_size()==16
    monkeypatch.setenv('KCIA_CLM_HEAD_CHUNK_TOKENS','7')
    assert _chunk_size(hidden,128000)==7
    monkeypatch.setenv('KCIA_CLM_HEAD_CHUNK_TOKENS','99999')
    assert _chunk_size(hidden,128000)==64


def test_training_health_hold_and_recovery():
    now=time.time()
    state=lambda name,age=1,step=5:dict(state=name,wall_time_epoch=now-age,steps=step)
    common=dict(running=True,now=now)
    for kind in ('disk-pressure','rss-pressure','snapshot-sync','journal-pressure','swarm-paused','waiting'):
        health=classify_training(samples=[state(kind)],**common)
        assert health['state']==kind
        assert health['label']!='学習中'
    health=classify_training(samples=[state('training')],
                            logs='KCIA DISK PRESSURE HOLD\nKCIA DISK PRESSURE RECOVERED',**common)
    assert health['state']=='training'
    health=classify_training(samples=[state('training',age=75)],
                            logs='KCIA DISK PRESSURE HOLD',**common)
    assert health['state']=='disk-pressure'
    health=classify_training(samples=[state('training',age=75)],logs='',**common)
    assert health['state']=='unresponsive'
    assert health['alert'] is True
    health=classify_training(running=False,exit_code=137,now=now)
    assert health['state']=='failed'
    assert '137' in health['reason']
    resource=classify_training(running=False,exit_code=0,
                               logs='KCIA RSS CRITICAL: host/cgroup RAM exhausted',now=now)
    assert resource['state']=='resource-stop'
    assert classify_training(running=True,relay_only=True,now=now)['state']=='relay'


def test_training_health_stalled_without_killing_worker():
    now=time.time()
    samples=[{'steps':7,'state':'training','wall_time_epoch':now-i} for i in reversed(range(0,51,5))]
    result=classify_training(running=True,samples=samples,now=now)
    # v15043: 50 s without an optimizer update is normal for Qwen/MPS.
    assert result['state']=='long-step'
    assert not result['alert']
    assert classify_training(running=True,samples=samples[:-1]+[
        {'steps':8,'state':'training','wall_time_epoch':now}],now=now)['state']=='training'


def test_new_telemetry_hold_state_survives_archive_and_live_reader(tmp_path):
    file=tmp_path/'g.jsonl'
    tel=LocalTelemetry(file,sample_seconds=0)
    args=dict(steps=0,loss=float('nan'),emitted=0,inbound_applied=0,inbox=0,channels=0)
    for name in ('disk-pressure','journal-pressure','snapshot-sync','swarm-paused','training'):
        assert tel.record(state=name,**args)
    tel.close()
    assert [v['state'] for v in recent_samples(file)]==[
        'disk-pressure','journal-pressure','snapshot-sync','swarm-paused','training']
