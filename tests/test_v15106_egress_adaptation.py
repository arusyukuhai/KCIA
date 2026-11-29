"""Regression cases for later runtime verification; not executed in static audit."""
import asyncio
import pytest
from patchlib.adaptive_gossip import GossipBudget, MIB
from patchlib.p2p import BulkPacer, CHUNK, transmit, transmit_file
from patchlib.shardp2p import send_manifest


class BrokenSink:
    readyState = 'open'
    bufferedAmount = 0

    def __init__(self):
        self.payload = 0

    def send(self, frame):
        if isinstance(frame, bytes):
            if self.payload:
                raise ConnectionError('injected disconnect')
            self.payload += len(frame)


@pytest.mark.parametrize('traffic', ['gossip', 'snapshot', 'genesis'])
def test_partial_burst_is_charged(tmp_path, traffic):
    async def run():
        budget = GossipBudget(32)
        pacer = budget.link(BulkPacer(128), traffic=traffic)
        channel = BrokenSink()
        data = b'x' * (CHUNK * 2)
        file = tmp_path / 'state'
        file.write_bytes(data)
        with pytest.raises(ConnectionError):
            if traffic == 'gossip':
                await transmit(channel, data, pacer=pacer)
            elif traffic == 'snapshot':
                await send_manifest(channel, data, pacer=pacer)
            else:
                await transmit_file(channel, file, len(data), pacer=pacer)
        assert channel.payload == CHUNK
        assert budget.charged_bytes == CHUNK
        assert budget.traffic_bytes[traffic] == CHUNK
        assert budget.waiters == 0
    asyncio.run(run())


def test_auto_requires_distinct_peers(monkeypatch):
    monkeypatch.setenv('KCIA_EGRESS_MAX_MIB', '32')
    async def run():
        budget = GossipBudget('auto')
        congested = dict(buffered=2*MIB, waited=.1, window=MIB)
        budget.feedback('a', **congested)
        budget.reserve(16*MIB)
        budget._sample_start = asyncio.get_running_loop().time() - 2.1
        budget.feedback('a', **congested)
        assert budget.bytes_per_second == 8*MIB
        budget.feedback('a', **congested)
        budget.reserve(16*MIB)
        budget._sample_start = asyncio.get_running_loop().time() - 2.1
        budget.feedback('b', **congested)
        assert budget.bytes_per_second == 6*MIB
    asyncio.run(run())


def test_auto_recovery_and_old_debt(monkeypatch):
    monkeypatch.setenv('KCIA_EGRESS_MAX_MIB', '9')
    async def run():
        budget = GossipBudget('auto')
        healthy = dict(buffered=0, waited=0., window=MIB)
        budget.feedback('a', **healthy)
        old_deadline = budget.reserve(16*MIB)
        budget._sample_start = asyncio.get_running_loop().time() - 2.1
        budget.feedback('b', **healthy)
        assert budget.bytes_per_second == 9*MIB
        assert budget.next_at == old_deadline
        assert budget.reserve(1) > old_deadline
    asyncio.run(run())


def test_background_streams_share_ceiling(monkeypatch):
    monkeypatch.setenv('KCIA_EGRESS_MAX_MIB', '32')
    async def run():
        budget = GossipBudget('auto')
        budget.reserve(1, traffic='gossip')
        a = budget.reserve(MIB, traffic='snapshot')
        b = budget.reserve(MIB, traffic='genesis')
        assert b-a >= .249
        assert budget.charged_bytes == 2*MIB+1
        budget.last_gossip -= 3
        assert budget.reserve(MIB, traffic='snapshot') == budget.next_at
    asyncio.run(run())


def test_numeric_rate_stays_fixed():
    async def run():
        budget = GossipBudget(7)
        for peer in ['a', 'b']:
            budget.feedback(peer, buffered=2*MIB, waited=.1, window=MIB)
        assert budget.bytes_per_second == 7*MIB
        assert not budget.auto
    asyncio.run(run())
