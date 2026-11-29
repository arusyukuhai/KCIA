"""v150.21: no spurious RSS shutdown from adaptive budgets or optional CPU copies."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import torch

from patchlib.participant_resources import ResourceGuard, ResourcePolicy, ResourceBudgetExceeded
from patchlib.localprogress import AsyncWorkingSaver, estimate_working_capture_bytes
from patchlib.paired_checkpoint_v75 import AsyncPairedSaver

GIB=1024**3

class FakeProcess:
    def __init__(self, gib): self.rss=int(gib*GIB)
    def memory_info(self): return SimpleNamespace(rss=self.rss)

class FakeTorch:
    def set_num_threads(self, count): self.threads=count


def _guard(monkeypatch, *, rss=1, available=8, total=16, cap=0):
    import patchlib.large_event_budget_v15020 as budget
    monkeypatch.setattr(budget,'_cgroup_available_bytes',lambda:None)
    mem=SimpleNamespace(total=int(total*GIB),available=int(available*GIB))
    proc=FakeProcess(rss)
    guard=ResourceGuard(ResourcePolicy(max_memory_gib=cap),process=proc,memory=lambda:mem)
    guard.configure(torch_module=FakeTorch())
    return guard,proc,mem


def test_automatic_budget_can_grow_only_with_actual_headroom(monkeypatch):
    guard,proc,mem=_guard(monkeypatch)
    assert guard.max_rss_bytes==7*GIB
    proc.rss=8*GIB
    # No longer stop only because the budget was calculated before HF load.
    assert guard.refresh_auto_budget()
    guard.check()
    assert guard.max_rss_bytes>8*GIB
    # If the OS has no RAM to spare, do NOT keep inflating the ceiling.
    before=guard.max_rss_bytes
    proc.rss=before+GIB
    mem.available=int(.25*GIB)
    assert not guard.refresh_auto_budget()
    with pytest.raises(ResourceBudgetExceeded,match='critically low|RSS budget'):guard.check()
    assert guard.critically_low()


def test_auto_budget_honors_cgroup_and_prevents_oom_below_explicit_cap(monkeypatch):
    import patchlib.large_event_budget_v15020 as budget
    guard,proc,mem=_guard(monkeypatch,rss=1,available=12,total=64)
    # Model host memory=64GiB, but Colab cgroup only has 2GiB free.
    monkeypatch.setattr(budget,'_cgroup_available_bytes',lambda:2*GIB)
    other=ResourceGuard(ResourcePolicy(),process=proc,memory=lambda:mem)
    other._cgroup_probe=True
    other.configure(torch_module=FakeTorch())
    assert other.max_rss_bytes==int(2.5*GIB)
    # Even a too-large explicitly set RSS cap must not permit real OOM.
    explicit=ResourceGuard(ResourcePolicy(max_memory_gib=50),process=proc,memory=lambda:mem)
    explicit._cgroup_probe=True
    explicit.configure(torch_module=FakeTorch())
    monkeypatch.setattr(budget,'_cgroup_available_bytes',lambda:32*1024**2)
    with pytest.raises(ResourceBudgetExceeded,match='critically low'):
        explicit.check()


def test_user_explicit_rss_cap_is_never_relaxed(monkeypatch):
    guard,proc,mem=_guard(monkeypatch,rss=.8,cap=2)
    proc.rss=3*GIB
    assert not guard.refresh_auto_budget()
    assert guard.max_rss_bytes==2*GIB
    with pytest.raises(ResourceBudgetExceeded):guard.check()
    assert not guard.critically_low()  # healthy host; pause instead of exit


def test_optional_cpu_checkpoint_preflight(monkeypatch):
    guard,proc,mem=_guard(monkeypatch,rss=2,cap=4)
    assert guard.allows_optional_capture(100*1024**2)
    assert not guard.allows_optional_capture(2*GIB)
    assert guard.allows_optional_capture(0)  # zero-size capture fits
    with pytest.raises(ValueError):guard.allows_optional_capture(-1)
    mem.available=int(.1*GIB)
    assert not guard.allows_optional_capture(100*1024**2)


def test_immutable_cpu_capture_does_not_copy_twice(monkeypatch):
    from patchlib.localprogress import capture_working
    class A:
        lock=threading.RLock()
        kind='loha';rank=2;alpha=1.0;layout='test'
        def __init__(self):self.p=torch.nn.Parameter(torch.tensor([3.0,4.0]))
        def trainable_parameters(self):return [self.p]
    a=A();o=torch.optim.AdamW([a.p])
    j=SimpleNamespace(genesis='test-genesis',count=lambda:0,path='/tmp/unused-v15021.db')
    with a.lock:
        target,tensors,meta,_=capture_working(j,a,o,2,journal_tip=[0,None])
    assert tensors['f.0'].data_ptr()!=a.p.data_ptr()
    a.p.data.add_(10)
    assert tensors['f.0'].tolist()==[3,4]
    assert estimate_working_capture_bytes(a,o)==8


def test_working_saver_skips_optional_capture_without_mutating_journal(monkeypatch):
    class Denied:
        def __init__(self):self.requested=[]
        def allows_optional_capture(self, size):self.requested.append(size);return False
    class A:
        lock=threading.RLock()
        def __init__(self):self.p=torch.nn.Parameter(torch.tensor([1.0,2.0]))
        def trainable_parameters(self):return [self.p]
    async def run():
        a=A();o=torch.optim.AdamW([a.p]);g=Denied()
        saver=AsyncWorkingSaver()
        j=SimpleNamespace()
        assert not await saver.checkpoint(j,a,o,4,journal_tip=[0,None],memory_guard=g)
        assert saver.task is None and saver.skipped==1 and saver.memory_deferred==1
        assert g.requested==[8]
        assert a.p.tolist()==[1.,2.]
    asyncio.run(run())


def test_paired_checkpoint_defers_under_memory_pressure():
    class Denied:
        def __init__(self):self.seen=0
        def allows_optional_capture(self,size):self.seen+=1;return False
    class A:
        lock=threading.RLock()
        def __init__(self):self.p=torch.nn.Parameter(torch.tensor([1.0]))
        def trainable_parameters(self):return [self.p]
    async def run():
        a=A();optim=torch.optim.AdamW([a.p]);critic=torch.nn.Linear(1,1)
        critic_optim=torch.optim.AdamW(critic.parameters())
        mix=SimpleNamespace(args=SimpleNamespace(critic_kind='mlp'),critic=critic,
                            critic_optim=critic_optim)
        g=Denied();saver=AsyncPairedSaver()
        assert not await saver.checkpoint(object(),a,optim,mix,0,memory_guard=g)
        assert saver.task is None and saver.skipped==1 and g.seen==1
    asyncio.run(run())
