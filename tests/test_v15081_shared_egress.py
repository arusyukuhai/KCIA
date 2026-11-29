"""Static audit regression cases; intentionally not executed for this release."""
import asyncio
from types import SimpleNamespace

from patchlib.adaptive_gossip import GossipBudget, MIB
from patchlib.p2p import BulkPacer, transmit, transmit_file
from patchlib.shardp2p import send_manifest
from patchlib.elasticnet import ElasticNode


class Sink:
    readyState = 'open'
    bufferedAmount = 0

    def __init__(self):
        self.frames = []

    def send(self, frame):
        self.frames.append(frame)


def test_new_env_precedes_legacy(monkeypatch):
    monkeypatch.setenv('KCIA_GOSSIP_TOTAL_MIB', '7')
    monkeypatch.delenv('KCIA_EGRESS_TOTAL_MIB', raising=False)
    assert GossipBudget().bytes_per_second == 7*MIB
    monkeypatch.setenv('KCIA_EGRESS_TOTAL_MIB', '9')
    assert GossipBudget().bytes_per_second == 9*MIB


def test_snapshot_uses_same_budget(tmp_path):
    budget = GossipBudget(32)
    node = ElasticNode('ws://localhost/ws', 'a'*32, origin='p'+'a'*32,
                       remote='p'+'b'*32, genesis='0'*64, unsafe=True,
                       gossip_budget=budget, snapshot_store=tmp_path/'objects',
                       snapshot_recv=tmp_path/'recv')
    assert node.snapshot_link.pacer.budget is budget
    assert node.snapshot_link.pacer.traffic == 'snapshot'


def test_three_streams_charge_one_budget(tmp_path):
    async def run():
        budget = GossipBudget(32)
        data = b'x'*(256*1024+17)
        path = tmp_path/'state'
        path.write_bytes(data)
        channels = [Sink() for _ in range(3)]
        def link(kind):
            return budget.link(BulkPacer(128), traffic=kind)
        await asyncio.gather(
            transmit(channels[0], data, pacer=link('gossip')),
            send_manifest(channels[1], data, pacer=link('snapshot')),
            transmit_file(channels[2], path, len(data), pacer=link('genesis')))
        assert budget.traffic_bytes == dict.fromkeys(('gossip','snapshot','genesis'),len(data))
        assert budget.charged_bytes == 3*len(data)
        assert budget.waiters == 0
        for ch in channels:
            assert b''.join(x for x in ch.frames if isinstance(x,bytes)) == data
    asyncio.run(run())


def test_cancelled_wait_keeps_bandwidth_debt():
    async def run():
        budget = GossipBudget(.25)
        a = asyncio.create_task(budget.pace(MIB//8))
        b = asyncio.create_task(budget.pace(MIB//8,traffic='snapshot'))
        await asyncio.sleep(0)
        b.cancel()
        await asyncio.gather(b,return_exceptions=True)
        assert budget.charged_bytes == MIB//4
        assert budget.traffic_bytes['snapshot'] == MIB//8
        assert budget.next_at > asyncio.get_running_loop().time()
        a.cancel()
        await asyncio.gather(a,return_exceptions=True)
        assert budget.waiters == 0
    asyncio.run(run())


def test_gossip_is_not_paused_by_active_snapshot(monkeypatch):
    from patchlib import elasticnet
    async def run():
        node = ElasticNode('ws://localhost/ws','a'*32,origin='p'+'a'*32,
                           remote='p'+'b'*32,genesis='0'*64,unsafe=True)
        node.hello_received = True
        node._channel = Sink()
        node.snapshot_link = SimpleNamespace(bulk_transfer_active=True)
        node.try_enqueue(b'payload')
        sent = asyncio.Event()
        async def capture(channel, data, **kw):
            assert not kw.get('pause_when')
            sent.set()
            return len(data)
        monkeypatch.setattr(elasticnet,'transmit',capture)
        task = asyncio.create_task(node._pump())
        try:
            await asyncio.wait_for(sent.wait(),1)
        finally:
            task.cancel()
            await asyncio.gather(task,return_exceptions=True)
    asyncio.run(run())
