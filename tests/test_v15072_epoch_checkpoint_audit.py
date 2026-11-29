"""Regressions for the next consolidated runtime test; not executed in audit."""
import ast
import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest

from patchlib.core import PatchError
from patchlib.epoch_hot_swap_v45 import TrainerGeneration, TrainerStepRouter


def test_same_epoch_optimizer_pointer_replacement():
    async def scenario():
        old, new = object(), object()
        g = TrainerGeneration(0, 'a'*64, 'b'*64, object(), object(), old,
                              SimpleNamespace(genesis='a'*64))
        router = TrainerStepRouter(g)
        async with router.step():
            with pytest.raises(PatchError):
                await router.replace_optimizer(old, new)
        await router.replace_optimizer(old, new)
        assert router.current.optimizer is new
        assert router.current.model is g.model
        assert router.current.journal is g.journal
        assert router.current.genesis == g.genesis
        with pytest.raises(PatchError):
            await router.replace_optimizer(old, object())
    asyncio.run(scenario())


def test_every_seal_caller_consumes_result():
    path = Path(__file__).resolve().parents[1] / 'patchlib' / 'elasticnet.py'
    tree = ast.parse(path.read_text())
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Await)
             and isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
             and node.value.func.id == 'seal_if_needed']
    assert calls
    assert all(not isinstance(parents[node], ast.Expr) for node in calls)


def test_background_working_save_capacity_hold(monkeypatch):
    from patchlib import localprogress, mps_runtime_v91
    from patchlib.disk_health_v86 import DiskPressureError
    async def capture(*args, **kwargs):
        return object()
    def fail(*args):
        raise DiskPressureError('injected reserve shortage')
    monkeypatch.setattr(mps_runtime_v91, 'model_task', capture)
    monkeypatch.setattr(localprogress, 'write_working_capture', fail)
    async def scenario():
        saver = localprogress.AsyncWorkingSaver()
        assert await saver.checkpoint(None, SimpleNamespace(model=None), None, 0)
        await saver.drain()
        saver.check()
        assert saver.skipped == 1
    asyncio.run(scenario())
