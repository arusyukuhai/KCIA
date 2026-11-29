"""Prepared for consolidated runtime verification; no live network needed."""
import asyncio
import json

from patchlib.elasticnet import ElasticNode
from patchlib.p2p import PatchNode
from patchlib.snapshot_live import LiveSnapshotLink


class Channel:
    readyState='open'
    bufferedAmount=0
    label='kcia-patch'

    def __init__(self):
        self.handlers={}
        self.messages=[]

    def on(self, name):
        def register(cb):
            self.handlers[name]=cb
            return cb
        return register

    def close(self):
        self.readyState='closed'
        if 'close' in self.handlers:
            self.handlers['close']()

    def send(self, data):
        self.messages.append(data)


def node(**kw):
    return ElasticNode('ws://localhost','a'*32,origin='p'+'a'*32,
                       remote='p'+'b'*32,genesis='c'*64,unsafe=True,max_bytes=1024,**kw)


def test_first_hello_advertises_critic_and_trajectory():
    async def scenario():
        n=node(); ch=Channel(); n._attach_channel(ch)
        hello=json.loads(ch.messages[0])
        assert hello['type']=='hello' and hello['critic_v78'] and hello['trajectory_v82']
        n.retire_receive()
        await asyncio.gather(*tuple(n._old_send_tasks),return_exceptions=True)
    asyncio.run(scenario())


def test_duplicate_attach_does_not_spawn_second_pump():
    async def scenario():
        n=node(); ch=Channel(); n._attach_channel(ch)
        first=n._send_task; n._attach_channel(ch)
        assert n._send_task is first and len(ch.messages)==1
        n.retire_receive()
        await asyncio.gather(*tuple(n._old_send_tasks),return_exceptions=True)
    asyncio.run(scenario())


def test_replacement_invalidates_old_channel_and_capabilities():
    async def scenario():
        n=node(); a=Channel(); b=Channel(); n._attach_channel(a)
        n.remote_supports_critic=n.remote_supports_rollout=True
        n.remote_frontiers['old']=50
        n._attach_channel(b)
        assert a.readyState=='closed' and n.connected.is_set()
        assert not n.remote_supports_critic and not n.remote_supports_rollout
        assert not n.remote_frontiers
        a.handlers['open'](); a.handlers['close']()
        assert n._channel is b and n.connected.is_set()
        n.retire_receive()
        await asyncio.gather(*tuple(n._old_send_tasks),return_exceptions=True)
    asyncio.run(scenario())


def test_snapshot_retirement_waits_for_cancelled_worker(tmp_path):
    async def scenario():
        link=LiveSnapshotLink(tmp_path/'objects',tmp_path/'recv',2**20,lambda:None)
        entered=asyncio.Event(); release=asyncio.Event()
        async def worker():
            try:
                entered.set(); await asyncio.Future()
            except asyncio.CancelledError:
                await release.wait()
        link.verify_task=asyncio.create_task(worker())
        await entered.wait(); link.retire()
        wait=asyncio.create_task(link.wait_retired())
        await asyncio.sleep(0)
        assert not wait.done()
        late=Channel();link.attach(late)
        assert late.readyState=='closed'
        release.set();await wait
        assert not link._retired_tasks
    asyncio.run(scenario())


def test_base_node_rejects_channel_after_stop():
    n=PatchNode('ws://localhost','a'*32)
    n.stopped.set();ch=Channel();n._attach_channel(ch)
    assert ch.readyState=='closed' and n._channel is None
