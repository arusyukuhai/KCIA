"""Prepared regressions for terminal teardown; no training or RTC needed."""
import asyncio
import logging
from types import SimpleNamespace

import pytest

from patchlib.shutdown_steps import ShutdownSteps
from patchlib.mps_runtime_v91 import await_worker_boundary
from patchlib.epoch_carry_gossip_v53 import AdjacentEpochCarryGossip
from patchlib.p2p import DiskFrameReceiver
from patchlib.snapshot_live import LiveSnapshotLink


def test_shutdown_failure_does_not_skip_later_release():
    async def scenario():
        steps=ShutdownSteps(logging.getLogger(__name__))
        seen=[]
        def broken():
            raise OSError('close failed')
        await steps.run('broken',broken)
        await steps.run('next',seen.append,'closed')
        assert seen==['closed']
        with pytest.raises(RuntimeError,match='broken'):
            steps.finish(exceptional_exit=False)
        steps.finish(exceptional_exit=True)
    asyncio.run(scenario())


def test_shutdown_cancellation_waits_for_ordered_release():
    async def scenario():
        started=asyncio.Event(); release=asyncio.Event(); seen=[]
        async def cleanup():
            steps=ShutdownSteps(logging.getLogger(__name__))
            started.set()
            await steps.run('wait',release.wait)
            await steps.run('next',seen.append,'closed')
        async def owner():
            await await_worker_boundary(asyncio.create_task(cleanup()))
        task=asyncio.create_task(owner())
        await started.wait()
        task.cancel(); await asyncio.sleep(0)
        task.cancel(); await asyncio.sleep(0)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert seen==['closed']
    asyncio.run(scenario())


def test_carry_disconnect_tracks_task_tuple_until_finished(tmp_path):
    async def scenario():
        genesis='a'*64
        relay=AdjacentEpochCarryGossip(source_genesis=genesis,
            source_journal=SimpleNamespace(genesis=genesis),spool=tmp_path)
        release=asyncio.Event()
        worker=asyncio.create_task(release.wait())
        relay._fetch_tasks['peer']=(('origin',1,'b'*64),worker)
        relay.disconnect('peer')
        assert 'peer' not in relay._fetch_tasks
        assert worker in relay._retired_tasks and not worker.cancelled()
        closer=asyncio.create_task(relay.close_async())
        await asyncio.sleep(0)
        assert not closer.done()
        release.set(); await closer
        assert worker.done() and not relay._retired_tasks
    asyncio.run(scenario())


def test_disk_receiver_unlinks_even_if_handle_close_fails(tmp_path):
    receiver=DiskFrameReceiver(tmp_path,1024)
    path=tmp_path/'incomplete.part'; path.write_bytes(b'x')
    def broken(): raise OSError('close failed')
    receiver.handle=SimpleNamespace(close=broken); receiver.path=path
    with pytest.raises(OSError,match='close failed'):
        receiver.close()
    assert not path.exists() and receiver.handle is None and receiver.path is None


def test_snapshot_retire_closes_channel_after_session_error():
    link=object.__new__(LiveSnapshotLink)
    link._retired=False; link.connected=asyncio.Event(); seen=[]
    link.channel=SimpleNamespace(readyState='open',close=lambda:seen.append('closed'))
    link._cancel_workers=lambda:seen.append('cancel')
    def broken(): raise OSError('session close failed')
    link.session=SimpleNamespace(close=broken)
    with pytest.raises(OSError,match='session close failed'):
        link.retire()
    assert link._retired and link.channel is None and seen==['cancel','closed']
