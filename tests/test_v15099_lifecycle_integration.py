"""Cross-release lifecycle regressions, prepared for later execution."""
import asyncio
import threading
from types import SimpleNamespace
from pathlib import Path
import ast

import pytest

from patchlib.async_ingest import AsyncInboundPipeline
from patchlib.paired_checkpoint_v75 import AsyncPairedSaver


def test_force_checkpoint_cancellation_does_not_cancel_previous_writer():
    async def scenario():
        saver = AsyncPairedSaver()
        entered, release = asyncio.Event(), asyncio.Event()
        async def writer():
            entered.set()
            await release.wait()
        saver.task = asyncio.create_task(writer())
        await entered.wait()
        caller = asyncio.create_task(saver.checkpoint(None, None, None, None, 0, force=True))
        await asyncio.sleep(0)
        try:
            caller.cancel()
            await asyncio.sleep(0)
            assert not saver.task.cancelled() and not caller.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert saver.task.done() and not saver.task.cancelled()
    asyncio.run(scenario())


def test_stop_waits_for_aggregate_worker_and_releases_queue(monkeypatch):
    from patchlib import aggregate_wire
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    def unpack(*args, **kwargs):
        entered.set()
        try:
            assert release.wait(5)
            return [b'a', b'b']
        finally:
            finished.set()
    monkeypatch.setattr(aggregate_wire, 'unpack_aggregate', unpack)
    async def scenario():
        async def committed(*args):
            pass
        engine = SimpleNamespace(max_wire_bytes=1024*1024)
        pipe = AsyncInboundPipeline(engine, committed)
        pipe.start()
        assert pipe.submit('relay', aggregate_wire.MAGIC + b'x')
        try:
            assert await asyncio.to_thread(entered.wait, 2)
            assert pipe.submit('relay', b'queued')
            stopper = asyncio.create_task(pipe.stop(drain_timeout=0))
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            stopper.cancel()
            await asyncio.sleep(0)
            assert not stopper.done() and pipe.pending_bytes > 0
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await stopper
        assert finished.is_set() and pipe.pending_bytes == 0 and pipe.queue.empty()
        assert pipe.task.done()
        await pipe.queue.join()
    asyncio.run(scenario())


def test_certified_gc_uses_shared_tracker_at_boot_and_swap():
    tree = ast.parse((Path(__file__).parents[1]/'patchlib'/'elasticnet.py').read_text())
    calls = [node for node in ast.walk(tree) if isinstance(node,ast.Call)
             and isinstance(node.func,ast.Name) and node.func.id=='track_certified_gc']
    assert {node.args[1].value for node in calls} == {
        'kcia-v88-recover-certified-gc', 'kcia-v88-certified-gc'}


def test_epoch_vote_captures_path_and_closes_connection():
    tree = ast.parse((Path(__file__).parents[1]/'patchlib'/'elasticnet.py').read_text())
    vote = next(node for node in ast.walk(tree) if isinstance(node, ast.AsyncFunctionDef)
                and node.name=='compact_vote_worker')
    assert any(isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cut_path'
        for t in node.targets) for node in vote.body)
    assert any(isinstance(node,ast.Call) and isinstance(node.func,ast.Name)
               and node.func.id=='closing' for node in ast.walk(vote))
