"""Concurrency regressions prepared for later execution (no models needed)."""
import asyncio
import ast
import threading
from pathlib import Path

import pytest

from patchlib.model_lock_order import auxiliary_model_fence, await_live_eval_worker


def test_auxiliary_wait_does_not_block_event_loop():
    async def scenario():
        critic, inbound = asyncio.Lock(), asyncio.Lock()
        entered = asyncio.Event()
        async def auxiliary():
            async with auxiliary_model_fence(critic, inbound):
                entered.set()
        async with inbound:
            task = asyncio.create_task(auxiliary())
            await asyncio.sleep(0)
            assert critic.locked() and not entered.is_set()
            # Actor completion remains schedulable while auxiliary waits.
        await asyncio.wait_for(task, 1)
        assert entered.is_set() and not critic.locked() and not inbound.locked()
    asyncio.run(scenario())


def test_cancel_waiting_for_second_gate_releases_first():
    async def scenario():
        critic, inbound = asyncio.Lock(), asyncio.Lock()
        async def auxiliary():
            async with auxiliary_model_fence(critic, inbound):
                pytest.fail('entered before Actor fence released')
        async with inbound:
            task = asyncio.create_task(auxiliary())
            await asyncio.sleep(0)
            assert critic.locked()
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert not critic.locked() and inbound.locked()
    asyncio.run(scenario())


def test_repeated_eval_cancellation_retains_fences():
    async def scenario():
        critic, inbound = asyncio.Lock(), asyncio.Lock()
        started, release = asyncio.Event(), asyncio.Event()
        cancelled = threading.Event()
        async def worker():
            started.set()
            await release.wait()
            return 42
        async def evaluate():
            async with auxiliary_model_fence(critic, inbound):
                return await await_live_eval_worker(asyncio.create_task(worker()), cancelled)
        task = asyncio.create_task(evaluate())
        await started.wait()
        try:
            for _ in range(3):
                task.cancel()
                await asyncio.sleep(0)
                assert cancelled.is_set() and critic.locked() and inbound.locked()
                assert not task.done()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not critic.locked() and not inbound.locked()
    asyncio.run(scenario())


def test_live_call_sites_use_consistent_gate_order():
    tree = ast.parse((Path(__file__).parents[1] / 'patchlib' / 'elasticnet.py').read_text())
    sites = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'auxiliary_model_fence']
    assert len(sites) == 6
    assert all([a.id for a in n.args] == ['critic_step_lock', 'inbound_commit_lock'] for n in sites)
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncWith):
            names = [ast.unparse(item.context_expr) for item in node.items]
            assert names != ['inbound_commit_lock', 'critic_step_lock']
