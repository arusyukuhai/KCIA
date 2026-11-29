"""v150.42: hybrid LoHA, immutable mmap reuse and disk moment continuity."""
import os
import time
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from patchlib.core import _loha_hybrid_factor_product, _linear_factor_product
from patchlib.layer_offload import _factor_linear, _mapping, _cached_cpu_mapping
from patchlib.disk_adamw import DiskAdamW


@pytest.mark.parametrize('transposed', [False, True])
def test_hybrid_loha_values_and_all_gradients(transposed):
    torch.manual_seed(17)
    dims=(37, 23)
    xdim=dims[0] if transposed else dims[1]
    a,b,c,d=(torch.randn(dim,4,requires_grad=True) for dim in (*dims,*dims))
    x=torch.randn(5,xdim,requires_grad=True)
    actual=_loha_hybrid_factor_product(x,[a,b,c,d],4,6,transposed=transposed)
    refweight=(a @ b.T) * (c @ d.T)*(6/4)
    ref=torch.nn.functional.linear(x,refweight.T if transposed else refweight)
    assert torch.allclose(actual,ref,atol=2e-5,rtol=2e-5)
    grads=torch.autograd.grad(actual.square().sum(),[x,a,b,c,d],retain_graph=True)
    reference=torch.autograd.grad(ref.square().sum(),[x,a,b,c,d])
    for got,expected in zip(grads,reference):
        assert torch.allclose(got,expected,atol=4e-3,rtol=3e-5)


def test_hybrid_fallback_for_giant_input(monkeypatch):
    # Bound *input* expansion as well; never build a huge rank^2 intermediate.
    import patchlib.core as core
    called=[]
    original=core.torch.einsum
    def recording(eq,*args,**kwargs):
        called.append(eq)
        return original(eq,*args,**kwargs)
    monkeypatch.setattr(core.torch,'einsum',recording)
    rank=32
    b=torch.randn(2100,rank)
    d=torch.randn(2100,rank)
    a=torch.randn(16,rank)
    c=torch.randn(16,rank)
    x=torch.randn(2,2100)
    got=_loha_hybrid_factor_product(x,[a,b,c,d],rank,rank)
    assert got.shape==(2,16)
    assert any('...i,ir,is' in eq for eq in called)


def test_disk_offload_loha_hybrid_matches_legacy_and_grads():
    torch.manual_seed(13)
    a,b,c,d=(torch.randn(dim,8,requires_grad=True)
             for dim in (220,80,220,80))
    x=torch.randn(520,80,requires_grad=True)
    spec=SimpleNamespace(dense=False,shape=(220,80),kind='loha',rank=8,alpha=8,
                         parts=(a,b,c,d))
    got=_factor_linear(x,spec)
    z=torch.einsum('...i,ir,is->...rs',x,b,d)
    ref=torch.einsum('...rs,or,os->...o',z,a,c)
    assert torch.allclose(got,ref,rtol=1e-4,atol=1e-4)
    grads=torch.autograd.grad(got.square().mean(),[x,a,b,c,d],retain_graph=True)
    reference=torch.autograd.grad(ref.square().mean(),[x,a,b,c,d])
    for got_g,ref_g in zip(grads,reference):
        assert torch.allclose(got_g,ref_g,rtol=2e-4,atol=1e-3)


def test_cpu_mmap_reused_and_disabled(monkeypatch,tmp_path):
    _cached_cpu_mapping.cache_clear()
    filename=tmp_path/'base.f32'
    torch.arange(48,dtype=torch.float32).numpy().tofile(filename)
    monkeypatch.setenv('KCIA_CPU_MMAP_CACHE','1')
    a=_mapping(filename,(8,6),torch.float32,'cpu')
    b=_mapping(filename,(8,6),torch.float32,'cpu')
    assert a.data_ptr()==b.data_ptr()
    assert _cached_cpu_mapping.cache_info().hits>=1
    monkeypatch.setenv('KCIA_CPU_MMAP_CACHE','0')
    c=_mapping(filename,(8,6),torch.float32,'cpu')
    assert c.data_ptr()!=a.data_ptr()
    assert torch.equal(c,a)


@pytest.mark.skipif(os.name=='nt',reason='Windows refuses replacing live mmap files')
def test_cpu_mmap_invalidated_after_atomic_file_replacement(tmp_path):
    _cached_cpu_mapping.cache_clear()
    file=tmp_path/'base.bin'
    torch.ones(12,dtype=torch.float32).numpy().tofile(file)
    before=_mapping(file,(3,4),torch.float32,'cpu')
    replacement=tmp_path/'replace.bin'
    (torch.ones(12,dtype=torch.float32)*9).numpy().tofile(replacement)
    os.replace(replacement,file)
    after=_mapping(file,(3,4),torch.float32,'cpu')
    assert after.data_ptr()!=before.data_ptr()
    assert torch.all(before==1)
    assert torch.all(after==9)


def test_disk_adamw_reuses_moment_maps_and_preserves_exact_updates(tmp_path):
    torch.manual_seed(7)
    a=nn.Parameter(torch.randn(7,9))
    b=nn.Parameter(a.detach().clone())
    expected=torch.optim.AdamW([a],lr=.002,weight_decay=.05)
    disk=DiskAdamW([('model.x',b)],tmp_path/'moments',lr=.002,weight_decay=.05)
    key=disk.entries[0][2]
    prior=None
    for step in range(5):
        gradient=torch.randn_like(a)
        a.grad=gradient.clone()
        b.grad=gradient.clone()
        expected.step();disk.step()
        mapped=disk._moment_maps[key]
        if prior is not None:
            assert mapped[0].data_ptr()==prior[0].data_ptr()
            assert mapped[1].data_ptr()==prior[1].data_ptr()
        prior=mapped
        assert torch.allclose(a,b,atol=1e-6,rtol=1e-5)
    disk.flush()
    disk.clear_moment_maps()
    assert not disk._moment_maps
    resumed=DiskAdamW([('model.x',b)],tmp_path/'moments',lr=.002,
                      weight_decay=.05,resume=True)
    assert resumed.state[b]['step']==5
    g=torch.randn_like(a)
    a.grad=g.clone();b.grad=g.clone()
    expected.step();resumed.step()
    assert torch.allclose(a,b,atol=1e-6,rtol=1e-5)


def test_model_workspace_cleanup_releases_cached_mapping(tmp_path):
    from patchlib.live_linear_workspace_v59 import _release
    _cached_cpu_mapping.cache_clear()
    root=tmp_path/'scratch-foo'
    root.mkdir()
    file=root/'base.f32'
    torch.ones(48,dtype=torch.float32).numpy().tofile(file)
    _mapping(file,(8,6),torch.float32,'cpu')
    assert _cached_cpu_mapping.cache_info().currsize>0
    lease=(root/'lease').open('w')
    _release(lease,root)
    assert not root.exists()
    assert _cached_cpu_mapping.cache_info().currsize==0
