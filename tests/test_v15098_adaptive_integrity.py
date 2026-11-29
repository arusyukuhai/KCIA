"""Regression cases for context-aware WAN observations (static audit)."""
from types import SimpleNamespace
from patchlib.adaptive import DeviceProfile, initial_policy, AdaptiveController
from patchlib.wan_bandit import WanCostBandit, training_context_key


def test_peer_tier_does_not_recursively_double_interval():
    p = DeviceProfile(8, 16, 'cpu', 0, 100)
    c = AdaptiveController(p, initial_policy(p, requested_local_steps=16))
    for now in (100, 120, 140, 160):
        c.observe('slow', {'tier': 0}, now)
        assert c.tune(now=now).local_steps == 32
    assert c.tune(now=200).local_steps == 16


def _block(b, n=32):
    for i in range(n):
        b.step(5-i*.001, inbound_applied=0)
    return b.observe(steps=n, signed_bytes=1024, inbound_applied=0)


def test_context_change_discards_regression_and_invalidates_partial_block():
    b = WanCostBandit(baseline=32)
    b.set_training_context('old')
    assert _block(b)
    b.step(5., inbound_applied=0)
    b.set_training_context('new')
    assert b.samples == 0 and b.last_improvement is None
    for _ in range(31):
        b.step(4., inbound_applied=0)
    assert not b.observe(steps=32, signed_bytes=1024, inbound_applied=0)
    assert _block(b)


def test_replayed_window_does_not_count_as_trial():
    b = WanCostBandit(baseline=32)
    b.invalidate_block()
    assert not _block(b)
    assert _block(b)


def test_cache_context_roundtrip(tmp_path):
    path = tmp_path/'bandit.json'
    b = WanCostBandit(baseline=32, path=path)
    b.set_training_context('epoch-a')
    assert _block(b)
    b = WanCostBandit(baseline=32, path=path)
    b.set_training_context('epoch-a')
    assert b.samples == 1
    b.set_training_context('epoch-b')
    assert b.samples == 0 and b.wire_estimate_mib == 0


def test_context_key_tracks_settings_and_epoch():
    args = SimpleNamespace(max_length=1024, grad_accum=4, lr=.001)
    a = training_context_key(args, 'epoch-a')
    args.grad_accum = 2
    assert training_context_key(args, 'epoch-a') != a
    args.grad_accum = 4
    assert training_context_key(args, 'epoch-b') != a
    assert training_context_key(args, 'epoch-a') == a
