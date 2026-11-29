"""Keep certified Epoch prewarm from competing with a memory-starved MPS PT step.

No epoch certificate, candidate, carry, model or journal is invalidated merely
because prewarm is postponed. The same memory guard never blocks CPU/CUDA.
"""
from __future__ import annotations


def can_allocate_mps_epoch_shadow(hold, torch_module, *, device, reserve_mib=1024):
    if not str(device).lower().startswith('mps'):
        return True
    if getattr(hold,'active',False):
        return False
    # A second independently parametrized model needs at least as much
    # Metal memory as the ACTIVE one, *plus* a substantial margin for weight
    # parametrization, temporary dequantization, and backwards graphs.
    # Using a fixed 1024-MiB headroom allowed a 0.8B Qwen shadow to load
    # beside an already 1.6-GiB actor, triggering the 57->16-token OOM spiral.
    # Fail closed when the CUDA-like accounting APIs are unavailable.
    available=hold.headroom_mib(torch_module)
    try:
        resident=int(torch_module.mps.current_allocated_memory())//(1024**2)
    except (AttributeError,TypeError,ValueError,RuntimeError):
        return False
    required=max(int(reserve_mib),resident+1024)
    return available is not None and available>=required
