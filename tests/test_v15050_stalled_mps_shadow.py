"""v150.50 regressions: no endless false progress, no retained failed shadow."""
import asyncio
import os
from types import SimpleNamespace

import pytest

from patchlib.core import PatchError
from patchlib.epoch_shadow_cleanup_v15050 import discard_unpublished_shadow
from patchlib.mps_capacity_hold_v15049 import MpsCapacityHold
from patchlib.training_health_v15041 import classify_training


class OwnedResource:
    def __init__(self):
        self.closed=0
    def close(self):self.closed+=1


def _shadow(*,ready=False,committing=False):
    active=SimpleNamespace(epoch=0)
    router=SimpleNamespace(current=active,pending_publication=committing)
    service=SimpleNamespace(router=router,_pending_shadow=('digest','saved'),
                            shadow_ready=ready)
    archive=OwnedResource();journal=OwnedResource();optimizer=OwnedResource()
    generation=SimpleNamespace(epoch=1,journal=journal,optimizer=optimizer)
    prepared={'genesis':SimpleNamespace(generation=generation)}
    candidates={'genesis':(archive,'engine','rebaser')}
    return service,prepared,candidates,(archive,journal,optimizer)


def test_discard_poisoned_shadow_without_deleting_signed_history():
    svc,prepared,candidates,resources=_shadow()
    assert discard_unpublished_shadow(svc,prepared,candidates,reason='poisoned')==1
    assert not svc.shadow_ready and svc._pending_shadow is None
    assert prepared=={} and candidates=={}
    assert [r.closed for r in resources]==[1,1,1]


def test_never_discard_published_or_committing_epoch():
    svc,prepared,candidates,resources=_shadow(committing=True)
    with pytest.raises(PatchError,match='irreversible'):
        discard_unpublished_shadow(svc,prepared,candidates)
    assert len(prepared)==1
    assert [r.closed for r in resources]==[0,0,0]
    svc.router.pending_publication=False
    prepared['genesis'].generation=svc.router.current
    with pytest.raises(PatchError,match='active'):
        discard_unpublished_shadow(svc,prepared,candidates)


def test_ready_shadow_requires_explicit_memory_pressure():
    svc,prepared,candidates,resources=_shadow(ready=True)
    with pytest.raises(PatchError,match='ready'):
        discard_unpublished_shadow(svc,prepared,candidates)
    assert discard_unpublished_shadow(svc,prepared,candidates,
                                      allow_ready=True,reason='MPS hold')==1
    assert not svc.shadow_ready


def test_default_hold_can_probe_with_791mib_but_respects_backoff(monkeypatch):
    monkeypatch.delenv('KCIA_MPS_RESUME_HEADROOM_MIB',raising=False)
    m=1024*1024
    fake=SimpleNamespace(mps=SimpleNamespace(
        recommended_max_memory=lambda:5461*m,
        driver_allocated_memory=lambda:3577*m))
    hold=MpsCapacityHold(fraction=.8,cooldown=30)
    assert hold.minimum_mib==512
    hold.enter(now=100.)
    assert not hold.ready(fake,now=120)
    assert hold.ready(fake,now=131)
    hold.enter(now=200.)
    assert not hold.ready(fake,now=250)
    assert hold.ready(fake,now=261)
    hold.enter(now=300)
    assert not hold.ready(fake,now=390)
    assert hold.ready(fake,now=421)


def test_mps_hold_status_is_not_false_optimizer_progress():
    now=1764000000.
    samples=[{'steps':10,'state':'mps-pressure','wall_time_epoch':now}]
    logs='KCIA MPS CAPACITY STILL HELD: free_headroom_mib=791 needed_mib=512; signed events and WebRTC remain alive'
    result=classify_training(running=True,now=now,samples=samples,logs=logs)
    assert result['state']=='mps-pressure'
    assert result['alert'] and '791 MiB' in result['reason']
    assert '学習更新は停止中' in result['reason']


def test_live_rebase_default_is_large_enough_for_realistic_signed_loha_wire():
    import inspect
    from patchlib.epoch_live_rebase_v52 import StreamingCertifiedRebase
    limit=inspect.signature(StreamingCertifiedRebase.__init__).parameters[
        'max_batch_bytes'].default
    assert 94_664_677 <= limit <= 256*1024**2
