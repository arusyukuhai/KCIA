"""v144: invalid remote events cannot stop training; local resource limits."""
import asyncio
import math
from types import SimpleNamespace

import pytest

from patchlib.async_ingest import AsyncInboundPipeline
from patchlib.core import PatchError
from patchlib.inbound_defense import InboundQuarantine
from patchlib.participant_resources import ResourceBudgetExceeded, ResourceGuard, ResourcePolicy
from patchlib.webview_controller import WebviewController
from test_elastic import make_pair, perturb


def test_quarantine_has_bounded_memory_and_expires():
    now=[0.0]
    q=InboundQuarantine(strikes=3,ban_seconds=10,window_seconds=30,max_sources=2,clock=lambda:now[0])
    for i in range(3):q.reject('bad',PatchError('invalid signature'))
    assert q.blocked('bad')
    assert q.dropped == 1 and q.quarantined==1
    assert not q.blocked('good')
    now[0]=11
    assert not q.blocked('bad')
    q.reject('new1','bad')
    q.reject('new2','bad')
    assert len(q._sources)<=2


def test_invalid_wire_is_rejected_without_poisoning_following_valid_update(tmp_path):
    async def scenario():
        engines,_,_=make_pair(tmp_path)
        alice,bob=engines['alice'],engines['bob']
        received=[]
        async def callback(info,wire,source,fresh):
            received.append((info.origin,source,fresh))
        pipeline=AsyncInboundPipeline(bob,callback)
        try:
            perturb(alice,.1)
            good=alice.seal_local(2)
            pipeline.start()
            assert pipeline.submit('evil-relay',b'forged')
            await pipeline.drain()
            assert pipeline.quarantine.rejected==1
            assert not pipeline.task.done()
            assert not received and bob.journal.count()==0
            assert pipeline.submit('good-relay',good)
            await pipeline.drain()
            assert received==[('alice','good-relay',True)]
            assert bob.journal.count()==1
            for _ in range(2):
                assert pipeline.submit('evil-relay',b'forged')
                await pipeline.drain()
            assert pipeline.quarantine.quarantined==1
            assert pipeline.submit('evil-relay',good)
            await pipeline.drain()
            assert bob.journal.count()==1
            pipeline.check()
        finally:
            await pipeline.stop()
            for e in engines.values():e.journal.close()
    asyncio.run(scenario())


def test_authenticated_but_excessive_global_update_is_rejected_before_journal(tmp_path):
    engines,_,_=make_pair(tmp_path,kind='lora')
    try:
        alice,bob=engines['alice'],engines['bob']
        alice.max_global_delta_rms = 10.0  # Malicious signer chooses a permissive LOCAL threshold.
        perturb(alice,.8)
        wire=alice.seal_local(1)
        with pytest.raises(PatchError,match='global elastic update RMS'):
            bob._check(wire)
        assert bob.journal.count()==0
    finally:
        for e in engines.values():e.journal.close()


class FakeProc:
    def __init__(self,rss):self.rss=rss
    def memory_info(self):return SimpleNamespace(rss=self.rss)

class FakeTorch:
    def __init__(self):
        self.threads=None
        self.cuda=SimpleNamespace(set_per_process_memory_fraction=self.cuda_fraction)
        self.gpu_fraction=None
    def set_num_threads(self,n):self.threads=n
    def cuda_fraction(self,value):self.gpu_fraction=value


def test_worker_resources_auto_headroom_and_gpu_fraction():
    mem=SimpleNamespace(total=16*1024**3,available=8*1024**3)
    proc=FakeProc(1*1024**3)
    fake=FakeTorch()
    guard=ResourceGuard(ResourcePolicy(),process=proc,memory=lambda:mem)
    guard.configure(device='cuda',torch_module=fake)
    assert fake.threads==4 and fake.gpu_fraction==.8
    assert guard.max_rss_bytes==7*1024**3
    guard.check()
    proc.rss=8*1024**3
    with pytest.raises(ResourceBudgetExceeded,match='RSS budget'):
        guard.check()


def test_training_time_budget_and_invalid_config():
    p=ResourcePolicy(max_cpu_threads=2,max_training_minutes=.5)
    g=ResourceGuard(p,process=FakeProc(0),memory=lambda:SimpleNamespace(total=100,available=100))
    g.configure(device='cpu',torch_module=FakeTorch())
    g.observe_step(15)
    g.check()
    g.observe_step(16)
    # Legacy finite values are accepted but do not halt indefinite runs.
    g.check()
    assert g.training_seconds == 31
    for args in ({'max_cpu_threads':0},{'max_memory_gib':-1},{'gpu_memory_fraction':float('nan')},
                 {'max_training_minutes':float('inf')},{'max_cpu_threads':True}):
        with pytest.raises(ValueError):ResourcePolicy(**args)
    with pytest.raises(ValueError):g.observe_step(float('inf'))


def test_gui_resource_preferences_validation():
    base=dict(publish_mode='wan',local_steps=32,snapshot_priority='training',
              turn_transport='auto',relay_only=False)
    prefs={**base, **dict(resource_cpu_threads=3,resource_max_memory_gib=6,
           resource_gpu_fraction=.7,resource_train_minutes=90,
           max_global_delta_rms=.4)}
    assert WebviewController._validate_training_preferences(prefs)=={**prefs,'resource_train_minutes':0.}
    with pytest.raises(ValueError):
        WebviewController._validate_training_preferences({**prefs,'resource_cpu_threads':0})
    with pytest.raises(ValueError):
        WebviewController._validate_training_preferences({**prefs,'max_global_delta_rms':float('nan')})


def test_native_gui_launch_propagates_resource_policy(tmp_path):
    from patchlib.gui import DesktopController
    from patchlib.roomid import create_room_id
    ctl=DesktopController()
    manifest=ctl.create_manifest('org/model','main','causal-lm',[
        {'repo':'org/data','revision':'main','config':None,'split':'train',
         'columns':{'text':'text'},'weight':1.0}])
    m=ctl.save_manifest(tmp_path/'room.json',manifest)
    base=tmp_path/'genesis.fstate';base.write_bytes(b'fake')
    arguments=dict(room=create_room_id(),model='org/model',revision='main',base=base,
                   manifest=m,ws='wss://signal.kcia.tech/ws',task='causal-lm',
                   kind='loha',rank=32,journal=tmp_path/'events.sqlite3')
    cmd=ctl.build_command(**arguments,resource_cpu_threads=2,
                          resource_max_memory_gib=5.5,resource_gpu_fraction=.7,
                          resource_train_minutes=60,max_global_delta_rms=.9)
    for k,v in [('--resource-cpu-threads','2'),('--resource-max-memory-gib','5.5'),
                ('--resource-gpu-fraction','0.7'),('--resource-train-minutes','0'),
                ('--max-global-delta-rms','0.9')]:
        assert cmd[cmd.index(k)+1]==v
    with pytest.raises(ValueError):
        ctl.build_command(**arguments,resource_gpu_fraction=1.1)
