"""Regression cases for consolidated testing; not executed in this audit."""
import asyncio
import json
import threading
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from patchlib.core import PatchError
from patchlib.localprogress import restore_working, snapshot_path
from patchlib.mps_runtime_v91 import model_task


@pytest.mark.parametrize('bad_state', [
    {'o.0.step': torch.tensor(1.)},
    {'o.0.step': torch.tensor(float('nan')), 'o.0.exp_avg': torch.zeros(2), 'o.0.exp_avg_sq': torch.zeros(2)},
    {'o.0.step': torch.tensor(1.5), 'o.0.exp_avg': torch.zeros(2), 'o.0.exp_avg_sq': torch.zeros(2)},
    {'o.0.step': torch.tensor(1.), 'o.0.exp_avg': torch.zeros(2), 'o.0.exp_avg_sq': -torch.ones(2)},
    {'o.1.step': torch.tensor(1.)},
])
def test_invalid_working_optimizer_rejected_before_factor_mutation(tmp_path, bad_state):
    p = torch.nn.Parameter(torch.zeros(2))
    optimizer = torch.optim.AdamW([p])
    adapter = SimpleNamespace(layout='layout',kind='loha',rank=1,alpha=1,
                              trainable_parameters=lambda: iter([p]),lock=threading.RLock())
    journal = SimpleNamespace(path=tmp_path/'events.sqlite3',genesis='genesis')
    tip = [0,None]
    meta = dict(version=1,genesis=journal.genesis,tip=tip,steps=1,layout=adapter.layout,
                kind=adapter.kind,rank=1,alpha=1,factor_count=1)
    save_file({'f.0':torch.ones(2),**bad_state},str(snapshot_path(journal)),
              metadata={'kcia':json.dumps(meta)})
    with pytest.raises(PatchError):
        restore_working(journal,adapter,optimizer,journal_tip=tip)
    assert torch.equal(p.detach(),torch.zeros(2))
    assert not optimizer.state


@pytest.mark.parametrize('device',['cpu','mps'])
def test_cancel_waits_for_worker_completion(monkeypatch,device):
    from patchlib import mps_runtime_v91 as runtime
    monkeypatch.setattr(runtime,'synchronize_mps',lambda:None)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    def work():
        started.set()
        try:
            assert release.wait(3)
        finally:
            finished.set()
    async def scenario():
        task=asyncio.create_task(model_task(work,device=device))
        try:
            assert await asyncio.to_thread(started.wait,1)
            task.cancel()
            await asyncio.sleep(0)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()
    asyncio.run(scenario())


def test_critic_finite_reduction():
    from patchlib.local_training_v110 import _finite_gradients
    p,q=torch.nn.Parameter(torch.ones(2)),torch.nn.Parameter(torch.ones(2))
    p.grad=torch.zeros_like(p); q.grad=torch.ones_like(q)
    assert _finite_gradients([p,q])
    q.grad[0]=float('nan')
    assert not _finite_gradients([p,q])
