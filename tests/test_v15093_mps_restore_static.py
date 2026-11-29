"""Regression cases for recovery policy; intentionally not executed here."""
from types import SimpleNamespace as NS
from patchlib.gpu_headroom import MIB, PTContextPressure
from patchlib.mps_capacity_hold_v15049 import MpsCapacityHold


def setup(monkeypatch, context=256, ceiling=512):
    monkeypatch.setenv('KCIA_MPS_PROACTIVE_CONTEXT','1')
    monkeypatch.setenv('KCIA_MPS_AUTO_RESTORE','1')
    monkeypatch.setenv('KCIA_MPS_AUTO_ACCUM_FALLBACK','1')
    args=NS(max_length=context,grad_accum=1,hf_task='causal-lm')
    ctl=PTContextPressure(configured_context=ceiling,configured_accum=4)
    ctl.note_failure(now=0)
    return ctl,args


def probe(ctl,args,t,space=2048,pending=None):
    return ctl.adjust(args,device='mps',pending=[0] if pending is None else pending,
                      pt_only=True,headroom=None if space is None else space*MIB,now=t)


def commits(ctl):
    for _ in range(3):ctl.note_commit()


def test_growth_needs_commits_and_cooldown(monkeypatch):
    ctl,args=setup(monkeypatch)
    for t in (10,20,120):assert probe(ctl,args,t) is None
    commits(ctl)
    assert probe(ctl,args,130)==(256,320)
    assert probe(ctl,args,140) is None
    assert args.max_length==320


def test_growth_ceiling_and_unknown_breaks_streak(monkeypatch):
    ctl,args=setup(monkeypatch,context=500)
    commits(ctl)
    assert probe(ctl,args,100) is None
    assert probe(ctl,args,110,None) is None
    assert probe(ctl,args,120) is None
    assert probe(ctl,args,130) is None
    assert probe(ctl,args,140)==(500,512)
    assert args.max_length==512


def test_numeric_fault_blocks_growth_but_not_shrink(monkeypatch):
    ctl,args=setup(monkeypatch)
    ctl.note_failure(numeric=True,now=0)
    commits(ctl)
    for t in (120,130,140):assert probe(ctl,args,t) is None
    assert probe(ctl,args,150,100) is None
    assert probe(ctl,args,160,100)==(256,192)


def test_no_growth_with_pending_or_optout(monkeypatch):
    ctl,args=setup(monkeypatch)
    commits(ctl)
    for t in (120,130,140):assert probe(ctl,args,t,pending=[1]) is None
    monkeypatch.setenv('KCIA_MPS_AUTO_RESTORE','off')
    for t in (150,160,170):assert probe(ctl,args,t) is None
    assert args.max_length==256


def test_accum_only_after_context_and_explicit_fallback(monkeypatch):
    ctl,args=setup(monkeypatch,context=512)
    commits(ctl)
    for t in (120,130,140):assert probe(ctl,args,t) is None
    kw=dict(device='mps',pending=[0],pt_only=True,now=140)
    assert ctl.restore_accum(args,**kw) is None
    ctl.note_accum_reduction()
    assert ctl.restore_accum(args,**kw)==(1,2)
    assert ctl.restore_accum(args,**kw) is None
    assert args.grad_accum==2


def test_epoch_boundary_discards_growth_evidence(monkeypatch):
    ctl,args=setup(monkeypatch)
    commits(ctl)
    assert probe(ctl,args,100) is None
    assert probe(ctl,args,110) is None
    ctl.reset_evidence(now=115)
    for t in (120,130,240):assert probe(ctl,args,t) is None
    assert args.max_length==256


def test_oom_backoff_resets_only_on_explicit_commit():
    hold=MpsCapacityHold(cooldown=30)
    hold.enter(now=0);hold.enter(now=30)
    assert hold.failures==2 and hold.next_check==90
    hold.reset_on_committed_optimizer_step()
    hold.enter(now=100)
    assert hold.failures==1 and hold.next_check==130


def test_disk_cache_admission_recovers_from_zero_start(monkeypatch):
    import torch
    from patchlib import layer_offload as off
    available=[0]
    monkeypatch.setattr(off.DiskWeightCache,'_budget',lambda self:available[0])
    monkeypatch.setattr(off,'_mapping',lambda *a:torch.ones(2,2))
    cache=off.DiskWeightCache('mps')
    assert cache.weight('unused',(2,2),torch.float32,'mps') is None
    available[0]=1024
    assert cache.weight('unused',(2,2),torch.float32,'mps') is not None
