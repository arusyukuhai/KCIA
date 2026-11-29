"""Prepared startup fault-injection regressions; no model training required."""
import asyncio
from types import SimpleNamespace
import pytest

from patchlib.startup_guard import guard_startup, startup_scope


def test_startup_failure_closes_everything_in_dependency_order():
    seen=[]
    def broken():
        seen.append('optimizer')
        raise OSError('cleanup failed')
    @guard_startup
    async def init():
        scope=startup_scope()
        scope.defer('registry',lambda:seen.append('registry'),priority=-200,always=True)
        scope.defer('journal',lambda:seen.append('journal'))
        scope.defer('lease',lambda:seen.append('lease'),priority=-100)
        scope.defer('optimizer',broken)
        scope.defer('lobby',lambda:seen.append('lobby'),priority=100)
        raise ValueError('bootstrap failed')
    with pytest.raises(ValueError,match='bootstrap failed'):
        asyncio.run(init())
    assert seen==['lobby','optimizer','journal','lease','registry']


def test_runtime_handoff_only_releases_always_owned_registry():
    seen=[]
    @guard_startup
    async def init():
        scope=startup_scope()
        scope.defer('registry',lambda:seen.append('registry'),always=True)
        scope.defer('journal',lambda:seen.append('journal'))
        scope.handoff()
        seen.append('runtime cleanup')
    asyncio.run(init())
    assert seen==['runtime cleanup','registry']


def test_repeated_cancel_does_not_interrupt_startup_teardown():
    async def scenario():
        started=asyncio.Event(); cleanup_started=asyncio.Event(); release=asyncio.Event()
        seen=[]
        async def stop():
            cleanup_started.set()
            await release.wait()
            seen.append('stop')
        @guard_startup
        async def init():
            scope=startup_scope()
            scope.defer('journal',lambda:seen.append('journal'))
            scope.defer('lobby',stop,priority=100)
            started.set()
            await asyncio.Event().wait()
        task=asyncio.create_task(init())
        await started.wait(); task.cancel()
        await cleanup_started.wait(); task.cancel(); await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError): await task
        assert seen==['stop','journal']
    asyncio.run(scenario())


def test_generation_constructor_closes_failed_sqlite_connection(tmp_path,monkeypatch):
    from patchlib import online_generation as gen
    seen=[]
    def fail(*args,**kwargs): raise OSError('schema failed')
    db=SimpleNamespace(execute=fail,close=lambda:seen.append('close'))
    monkeypatch.setattr(gen.sqlite3,'connect',lambda *a,**k:db)
    with pytest.raises(OSError,match='schema failed'):
        gen.GenerationLedger(tmp_path/'g.db',room='r',peer='p',committee=['p'],
            signer=lambda *a:None,trusted={'p':lambda *a:None},genesis='a'*64)
    assert seen==['close']


def test_abort_mixer_does_not_save_unverified_critic():
    from patchlib.mixed_learning_v65 import MixedObjectiveTrainer
    mixer=object.__new__(MixedObjectiveTrainer)
    seen=[]
    mixer._closed=False
    mixer.critic=object(); mixer.critic_optim=object(); mixer.cached=None
    mixer.sft=SimpleNamespace(close=lambda:seen.append('sft'))
    mixer.ppo=SimpleNamespace(close=lambda:seen.append('ppo'))
    mixer.reward_scorer=None; mixer.tok=None; mixer._sft_pending=None
    mixer.save_critic=lambda:seen.append('save')
    mixer.close(save=False)
    assert set(seen)=={'sft','ppo'}
    assert mixer.critic is None and mixer.critic_optim is None
