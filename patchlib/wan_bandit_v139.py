"""Compatibility import for existing KCIA v139-v144 experiments.

New code should import :mod:`patchlib.wan_bandit`. The implementation is
maintained in wan_bandit.py; do not duplicate the policy here.
"""
from .wan_bandit import (  # noqa: F401
    WanCostBandit, WireEgressTracker, eligible_live_push_slots,
    live_push_recipients,
)
