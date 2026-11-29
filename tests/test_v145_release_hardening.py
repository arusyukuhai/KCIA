"""v145: prove malformed remote input is quarantined and guard fails closed."""
import asyncio
import logging
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from patchlib.async_ingest import AsyncInboundPipeline
from patchlib.inbound_defense import InboundQuarantine
from patchlib.participant_resources import ResourceBudgetExceeded, ResourceGuard, ResourcePolicy
from patchlib.wan_bandit import WanCostBandit as ReadableBandit
from patchlib.wan_bandit_v139 import WanCostBandit as LegacyBandit
from test_elastic import make_pair, perturb


@pytest.mark.parametrize('parser_failure', [ValueError, TypeError, OverflowError])
def test_bad_remote_envelopes_do_not_kill_inbound_worker(tmp_path, parser_failure):
    async def scenario():
        engines, _, _ = make_pair(tmp_path)
        alice, bob = engines['alice'], engines['bob']
        original_check = bob._check
        def rejecting_checker(wire):
            if wire == b'bad-wire':
                raise parser_failure('malformed remote envelope')
            return original_check(wire)
        bob._check = rejecting_checker
        received = []
        async def on_committed(info, wire, peer, fresh):
            received.append((peer, fresh))
        ingest = AsyncInboundPipeline(bob, on_committed)
        try:
            ingest.start()
            assert ingest.submit('malicious-peer', b'bad-wire')
            await ingest.drain()
            assert ingest.quarantine.rejected == 1
            assert not ingest.task.done()
            perturb(alice, .05)
            assert ingest.submit('good-peer', alice.seal_local(1))
            await ingest.drain()
            assert bob.journal.count() == 1
            assert received == [('good-peer', True)]
        finally:
            await ingest.stop()
            for engine in engines.values():
                engine.journal.close()
    asyncio.run(scenario())


def test_invalid_aggregate_cardinality_isolation(tmp_path, monkeypatch):
    import patchlib.aggregate_wire as wire_format
    async def scenario():
        engines, _, _ = make_pair(tmp_path)
        bob = engines['bob']
        ingest = AsyncInboundPipeline(bob, lambda *a: None)
        try:
            monkeypatch.setattr(wire_format, 'unpack_aggregate', lambda *a, **kw: [b'bad'])
            ingest.start()
            assert ingest.submit('evil', wire_format.MAGIC + b'fake')
            await ingest.drain()
            assert ingest.quarantine.rejected == 1
            assert not ingest.task.done()
            assert bob.journal.count() == 0
        finally:
            await ingest.stop()
            for engine in engines.values(): engine.journal.close()
    asyncio.run(scenario())


def test_unavailable_memory_monitoring_rejects_startup():
    class FakeTorch:
        def set_num_threads(self, n): pass
    for explicit in [0., 2.]:
        guard = ResourceGuard(ResourcePolicy(max_memory_gib=explicit))
        with patch.dict(sys.modules, {'psutil': None}):
            with pytest.raises(ResourceBudgetExceeded, match='psutil'):
                guard.configure(torch_module=FakeTorch())
        assert not guard.applied


def test_quarantine_rejects_malformed_policy_and_sanitizes_logs(caplog):
    for opts in [dict(max_sources=True), dict(max_sources=1.5),
                 dict(ban_seconds=float('nan')),
                 dict(window_seconds=float('inf')),
                 dict(ban_seconds=True)]:
        with pytest.raises(ValueError): InboundQuarantine(**opts)
    q = InboundQuarantine()
    with caplog.at_level(logging.WARNING):
        q.reject('evil\nINJECTED:', 'malformed\nSPOOFED LOG')
    assert 'INJECTED:' in caplog.text and 'SPOOFED LOG' in caplog.text
    assert 'evil\nINJECTED' not in caplog.text
    assert 'malformed\nSPOOFED' not in caplog.text


def test_readable_module_and_legacy_import_are_same_public_class():
    assert ReadableBandit is LegacyBandit
