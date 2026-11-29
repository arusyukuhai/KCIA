"""Static-audit regression cases; no real model or network required."""
import asyncio
import json
from types import SimpleNamespace

from patchlib.wan_bandit import WanCostBandit
from patchlib.wan_cadence_v138 import RecoverableCadenceFloor, recommend_steps


def test_floor_recovers_after_three_smaller_patches():
    floor = RecoverableCadenceFloor(32)
    assert floor.observe(256) == 256
    assert floor.observe(32) == 256
    assert floor.observe(64) == 256
    assert floor.observe(32) == 64
    assert [floor.observe(32) for _ in range(3)] == [64, 64, 32]


def test_large_patch_resets_recovery_window():
    floor = RecoverableCadenceFloor(128)
    assert floor.observe(32) == 128
    assert floor.observe(128) == 128
    assert [floor.observe(32) for _ in range(3)] == [128, 128, 32]


def test_cadence_rounding_respects_ceiling():
    assert recommend_steps(parameters=2*10**9, baseline=13, maximum=65) == 65


def test_external_floor_rounds_to_real_arm_and_releases():
    b = WanCostBandit(baseline=32, ceiling=256)
    assert b.constrain(65) == 128
    assert b.constrain(60) == 64
    assert b.constrain(32) == 32


def test_external_floor_is_not_persisted_as_preference(tmp_path):
    p = tmp_path / 'bandit.json'
    b = WanCostBandit(baseline=32, ceiling=256, path=p)
    b.constrain(128)
    b.persist()
    assert json.loads(p.read_text())['selected'] == 32
    assert WanCostBandit(baseline=32, ceiling=256, path=p).selected == 32


def test_observation_scores_old_arm_before_next_floor():
    b = WanCostBandit(baseline=32, ceiling=256)
    for i in range(32):
        b.step(5-i*.001, inbound_applied=0)
    assert b.observe(steps=32, signed_bytes=1024, inbound_applied=0, minimum=128)
    assert b.history[-1]['arm'] == 32
    assert b.selected == 128
    assert not b.observe(steps=0, signed_bytes=1024, inbound_applied=0, recipients=0, minimum=32)
    assert b.selected == 32


def test_invalid_blocks_do_not_trigger_exploration(monkeypatch):
    b = WanCostBandit(baseline=32, ceiling=256)
    b.history = [{'arm':32,'gain':0.1}] * 3
    calls = []
    monkeypatch.setattr(b, 'choose', lambda **kw: calls.append(kw))
    for _ in range(6):
        assert not b.observe(steps=32, signed_bytes=1024, inbound_applied=0)
    assert not calls


def test_pre_drain_congestion_is_visible(monkeypatch):
    from patchlib import p2p
    async def fake_wait(ch, **kwargs):
        ch.bufferedAmount = 0
    monkeypatch.setattr(p2p, 'wait_send_window', fake_wait)
    samples = []
    ch = SimpleNamespace(bufferedAmount=2*p2p.WINDOW)
    asyncio.run(p2p.paced_send_window(ch, SimpleNamespace(feedback=lambda **kw:samples.append(kw))))
    assert samples[0]['buffered'] == 2*p2p.WINDOW
