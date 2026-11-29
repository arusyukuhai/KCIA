"""Static audit regressions; not executed as part of the release."""
from types import SimpleNamespace as NS
from patchlib.gpu_headroom import MIB,mps_headroom,PTContextPressure


def test_driver_not_tensor_allocation():
    t=NS(mps=NS(recommended_max_memory=lambda:4000*MIB,
                driver_allocated_memory=lambda:3000*MIB,
                current_allocated_memory=lambda:100*MIB))
    assert mps_headroom(t,.8)==200*MIB
    assert mps_headroom(t)==1000*MIB


def test_unknown_and_zero_are_distinct():
    assert mps_headroom(NS(mps=NS())) is None
    t=NS(mps=NS(recommended_max_memory=lambda:100*MIB,
                driver_allocated_memory=lambda:200*MIB))
    assert mps_headroom(t)==0
    assert mps_headroom(t,float('nan')) is None


def test_context_pressure_requires_two_samples_and_cooldown(monkeypatch):
    monkeypatch.setenv('KCIA_MPS_PROACTIVE_CONTEXT','1')
    ctl=PTContextPressure()
    args=NS(max_length=512,hf_task='causal-lm')
    def adjust(t,headroom=100*MIB):
        return ctl.adjust(args,device='mps',pending=[0],pt_only=True,headroom=headroom,now=t)
    assert adjust(0) is None
    assert adjust(1) is None
    assert adjust(10)==(512,384)
    assert adjust(20) is None
    assert adjust(30) is None
    assert adjust(70)==(384,288)
    assert adjust(80,None) is None
    assert adjust(90,500*MIB) is None


def test_context_never_changes_mixed_or_pending(monkeypatch):
    monkeypatch.setenv('KCIA_MPS_PROACTIVE_CONTEXT','1')
    args=NS(max_length=512,hf_task='causal-lm')
    ctl=PTContextPressure()
    for t in (0,20,40):
        assert ctl.adjust(args,device='mps',pending=[1],pt_only=True,headroom=0,now=t) is None
        assert ctl.adjust(args,device='mps',pending=[0],pt_only=False,headroom=0,now=t) is None
    assert args.max_length==512


def test_floor_and_optout(monkeypatch):
    ctl=PTContextPressure()
    args=NS(max_length=130,hf_task='causal-lm')
    def adjust(t):return ctl.adjust(args,device='mps',pending=[0],pt_only=True,headroom=0,now=t)
    monkeypatch.setenv('KCIA_MPS_PROACTIVE_CONTEXT','1')
    assert adjust(0) is None
    assert adjust(10)==(130,128)
    assert adjust(100) is None
    args.max_length=512
    monkeypatch.setenv('KCIA_MPS_PROACTIVE_CONTEXT','off')
    assert adjust(200) is None
    assert args.max_length==512


def test_cuda_telemetry_uses_selected_device():
    from patchlib.memory_runtime_v15026 import memory_snapshot
    calls=[]
    def measure(device):calls.append(device);return 42
    guard=NS(_process=None,_memory=None,max_rss_bytes=0)
    t=NS(cuda=NS(memory_allocated=measure,memory_reserved=measure))
    report=memory_snapshot(guard,torch_module=t,device='cuda:1')
    assert calls==['cuda:1','cuda:1']
    assert report['device_allocated_bytes']==42
