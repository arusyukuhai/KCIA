"""GPU-first local compute selection, with an explicit MPS emergency opt-out.

MPS can still cause native Metal/PyTorch aborts on some versions. Users may set
KCIA_DISABLE_MPS=1 or request --device cpu; neither changes signed model state.
"""
from __future__ import annotations

import os
import sys

_ENV = "KCIA_EXPERIMENTAL_MPS"
_DISABLE_ENV = "KCIA_DISABLE_MPS"
_TRUTHY = frozenset(("1", "true", "yes", "on"))
_reported = False


def is_macos() -> bool:
    return sys.platform == "darwin"


def experimental_mps() -> bool:
    return str(os.environ.get(_ENV, "")).strip().lower() in _TRUTHY


def mps_allowed() -> bool:
    if not is_macos():
        return True
    if str(os.environ.get(_DISABLE_ENV, "")).strip().lower() in _TRUTHY:
        return False
    # Respect a legacy *explicit* false value, but do not require opt-in.
    legacy = os.environ.get(_ENV)
    if legacy is not None and str(legacy).strip().lower() in ('0', 'false', 'no', 'off'):
        return False
    return True


def safe_auto_device(*, cuda: bool = False, mps: bool = False) -> str:
    if cuda:
        return "cuda"
    if mps and mps_allowed():
        return "mps"
    return "cpu"


def check_device(device, *, field: str = "device") -> None:
    name = str(device).lower()
    if (name == "mps" or name.startswith("mps:")) and not mps_allowed():
        raise RuntimeError(
            f"{field}=mps is disabled by KCIA v92 on macOS because native "
            "Metal GPU was explicitly disabled by KCIA_DISABLE_MPS or "
            "KCIA_EXPERIMENTAL_MPS=0. Use device=cpu or remove the opt-out."
        )


def guard_training_devices(args) -> None:
    for name in ("device", "reward_model_device", "critic_hf_device"):
        check_device(getattr(args, name, "cpu"), field=name)


def notify_safe_cpu() -> None:
    global _reported
    if is_macos() and not mps_allowed() and not _reported:
        _reported = True
        print("KCIA MPS OPT-OUT: automatic device=cpu on macOS. "
              "Remove KCIA_DISABLE_MPS to use GPU, or choose --device cpu.",
              file=sys.stderr, flush=True)
