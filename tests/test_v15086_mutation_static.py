"""Failure injection cases for the v150.86 static audit (not run)."""
import asyncio
from types import SimpleNamespace
import pytest
from patchlib.elastic import ElasticEngine, EventInfo
from patchlib.async_ingest import AsyncInboundPipeline
from patchlib.mutation_guard import checked_optimizer_step, require_optimizer_healthy


class BrokenOptimizer:
    def __init__(self):
        self.calls = 0
    def step(self):
        self.calls += 1
        raise RuntimeError('injected partial update')
    def zero_grad(self, **kwargs):
        pass


def test_failed_optimizer_cannot_retry_or_capture():
    opt = BrokenOptimizer()
    with pytest.raises(RuntimeError, match='partial update'):
        checked_optimizer_step(opt)
    with pytest.raises(RuntimeError, match='reload last verified'):
        checked_optimizer_step(opt)
    assert opt.calls == 1
    with pytest.raises(RuntimeError, match='reload last verified'):
        require_optimizer_healthy(opt)


def fake_engine(append, apply):
    return SimpleNamespace(self_id='local', adapter=SimpleNamespace(model=None),
        applied=set(), journal=SimpleNamespace(append_async=append, has=lambda *a:None),
        _check=lambda wire:(EventInfo('remote',1,'digest',1), []),
        mixing_weight=lambda info:1., _apply_checked=apply)


def test_direct_ingest_cancellation_waits_for_append_and_apply():
    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        applied=[]
        async def append(*args):
            started.set(); await release.wait(); return True
        engine=fake_engine(append,lambda *args:applied.append(1))
        task=asyncio.create_task(ElasticEngine.ingest_responsive(engine,b'wire'))
        await started.wait(); task.cancel(); await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):await task
        assert applied==[1]
    asyncio.run(run())


def test_direct_ingest_after_apply_failure_is_fenced():
    async def run():
        async def append(*args):return True
        def apply(*args):raise ValueError('injected apply failure')
        engine=fake_engine(append,apply)
        with pytest.raises(RuntimeError,match='verified replay'):
            await ElasticEngine.ingest_responsive(engine,b'wire')
        assert engine._mutation_failed
        with pytest.raises(RuntimeError,match='verified replay'):
            await ElasticEngine.ingest_responsive(engine,b'wire')
    asyncio.run(run())


def test_pipeline_duplicate_append_does_not_apply():
    async def run():
        async def append(*args):return False
        async def committed(*args):receipts.append(args[-1])
        receipts=[]; applied=[]
        engine=fake_engine(append,lambda *args:applied.append(1))
        pipeline=AsyncInboundPipeline(engine,committed)
        await pipeline._ingest_one('relay',b'wire')
        assert applied==[] and receipts==[False]
    asyncio.run(run())


def test_pipeline_commit_fence_survives_cancellation():
    async def run():
        started,release=asyncio.Event(),asyncio.Event()
        applied=[]
        async def append(*args):
            started.set(); await release.wait(); return True
        async def committed(*args):pass
        pipeline=AsyncInboundPipeline(fake_engine(append,lambda *args:applied.append(1)),committed)
        task=asyncio.create_task(pipeline._ingest_one('relay',b'wire'))
        await started.wait(); task.cancel(); await asyncio.sleep(0)
        assert pipeline.commit_lock.locked() and not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):await task
        assert applied==[1] and not pipeline.commit_lock.locked()
    asyncio.run(run())
