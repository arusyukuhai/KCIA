"""Regression cases for the v150.75 source audit (not run in this release)."""
import asyncio
from types import SimpleNamespace

import pytest
import torch

from patchlib.accumulation import commit_actor_window
from patchlib.mps_memory_v15031 import MpsPTGradientReplay


def test_partial_window_uses_actual_microbatch_mean():
    p = torch.nn.Parameter(torch.tensor([1.]))
    adapter = SimpleNamespace(trainable_parameters=lambda: iter([p]))
    optimizer = torch.optim.SGD([p], lr=1.)
    args = SimpleNamespace(grad_accum=4, mixed_actor_grad_norm=0.)
    # Two microbatches, gradients 2 and 4, divided by configured count 4.
    (p * 2 / 4).sum().backward()
    (p * 4 / 4).sum().backward()
    commit_actor_window(adapter, optimizer, args, 2)
    assert p.item() == pytest.approx(-2.)
    assert p.grad is None


def test_full_window_preserves_scale():
    p = torch.nn.Parameter(torch.tensor([1.]))
    adapter = SimpleNamespace(trainable_parameters=lambda: iter([p]))
    optimizer = torch.optim.SGD([p], lr=1.)
    p.grad = torch.tensor([2.])
    commit_actor_window(adapter, optimizer, SimpleNamespace(grad_accum=4), 4)
    assert p.item() == pytest.approx(-1.)


def test_nonfinite_window_never_updates_optimizer():
    p = torch.nn.Parameter(torch.tensor([1.]))
    adapter = SimpleNamespace(trainable_parameters=lambda: iter([p]))
    optimizer = torch.optim.AdamW([p], lr=.1)
    p.grad = torch.tensor([float('inf')])
    with pytest.raises(ValueError, match='nonfinite'):
        commit_actor_window(adapter, optimizer, SimpleNamespace(grad_accum=4), 4)
    assert p.item() == 1. and not optimizer.state


def test_replay_reset_releases_optimizer_reference():
    replay = MpsPTGradientReplay(SimpleNamespace(grad_accum=4), device='mps')
    optimizer = object()
    replay.ensure_optimizer(optimizer)
    replay.record({'input_ids': torch.ones(1, 16)})
    replay.reset()
    assert replay.optimizer_id is None and not replay.history


def test_oom_before_record_does_not_count_previous_batch_twice():
    args = SimpleNamespace(grad_accum=4, max_length=64, hf_task='causal-lm')
    replay = MpsPTGradientReplay(args, device='mps')
    opt = object()
    replay.ensure_optimizer(opt)
    replay.record({'input_ids': torch.ones(1, 64)})
    async def fail_before_record(record):
        raise RuntimeError('MPS out of memory')
    async def run():
        with pytest.raises(RuntimeError, match='MPS out of memory'):
            await replay.step(fail_before_record, model=object(), adapter=object(),
                              optimizer=opt, run_step=lambda *args: None)
    asyncio.run(run())
    assert len(replay.history) == 1 and replay.recoveries == 0


@pytest.mark.parametrize('paired', [False, True])
def test_saver_drain_waits_for_writer_on_cancellation(paired):
    from patchlib.localprogress import AsyncWorkingSaver
    from patchlib.paired_checkpoint_v75 import AsyncPairedSaver
    async def run():
        saver = AsyncPairedSaver() if paired else AsyncWorkingSaver()
        started, release = asyncio.Event(), asyncio.Event()
        async def writer():
            started.set()
            await release.wait()
        saver.task = asyncio.create_task(writer())
        await started.wait()
        drain = asyncio.create_task(saver.drain())
        await asyncio.sleep(0)
        drain.cancel()
        await asyncio.sleep(0)
        assert not drain.done() and not saver.task.cancelled()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await drain
        assert saver.task.done() and not saver.task.cancelled()
    asyncio.run(run())
