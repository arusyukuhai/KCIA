"""Bounded AdamW undo and fail-closed optimizer mutation boundaries.

The caller owns the model/adapter lock. Undo covers weights and AdamW state,
not gradients, RNG, external hooks or a signed journal. A failed step always
requires recovery before training or publication, even if undo succeeds.
"""
from contextlib import contextmanager
import os


def mark_optimizer_failed(optimizer):
    if optimizer is not None:
        optimizer._kcia_mutation_failed = True


def require_optimizer_healthy(optimizer):
    if (getattr(optimizer, '_kcia_mutation_failed', False) or
            getattr(optimizer, '_poisoned', False) or
            getattr(optimizer, '_closed', False)):
        raise RuntimeError('optimizer mutation failed; reload last verified state before training or saving')


@contextmanager
def verified_restore(*optimizers):
    """Fence incomplete restore writes; clear only after all writes finish."""
    try:
        yield
        # Device copies may be asynchronous; do not clear the fence until
        # writes on the participating devices have completed.
        _synchronize((p,) for opt in optimizers if opt is not None
                     for group in getattr(opt,'param_groups',()) for p in group['params'])
    except BaseException:
        for opt in optimizers:
            mark_optimizer_failed(opt)
        raise
    else:
        for opt in optimizers:
            if opt is not None:
                opt._kcia_mutation_failed = False


def _undo_snapshot(optimizer):
    import torch
    # Exact class only: arbitrary subclasses and hooks may mutate more state.
    if type(optimizer) is not torch.optim.AdamW:
        return None
    try:
        cap = max(0, min(64, int(os.environ.get('KCIA_ADAMW_UNDO_MIB', '8')))) * 1024**2
    except ValueError:
        cap = 0
    if not cap or any(getattr(optimizer, name, None) for name in
                      ('_optimizer_step_pre_hooks', '_optimizer_step_post_hooks')):
        return None
    from torch.optim import optimizer as optimizer_module
    if any(getattr(optimizer_module, name, None) for name in
           ('_global_optimizer_pre_hooks', '_global_optimizer_post_hooks')):
        return None
    plan = []
    used = 0
    seen = set()
    for group in optimizer.param_groups:
        if group.get('differentiable') or group.get('capturable'):
            return None
        for p in group['params']:
            if p.grad is None:
                continue
            if id(p) in seen or p.layout != torch.strided or p.device.type not in ('cpu','cuda','mps'):
                return None
            seen.add(id(p))
            state = optimizer.state.get(p)
            if state is not None and set(state)-{'step','exp_avg','exp_avg_sq','max_exp_avg_sq'}:
                return None
            entries = list((state or {}).items())
            if any(not isinstance(v, torch.Tensor) or v.layout != torch.strided for _,v in entries):
                return None
            used += p.numel()*p.element_size() + sum(v.numel()*v.element_size() for _,v in entries)
            if used > cap:
                return None
            plan.append((p, state, entries))
    # No mutation until every bounded copy succeeds. Retain original tensors
    # so undo can copy in place instead of allocating replacement GPU moments.
    with torch.no_grad():
        return [(p, p.detach().to('cpu',copy=True), state,
                 [(k,v,v.detach().to('cpu',copy=True)) for k,v in entries])
                for p,state,entries in plan]


def _synchronize(snapshot):
    import torch
    devices = {p.device for p, *_ in snapshot}
    for device in devices:
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        elif device.type == 'mps':
            torch.mps.synchronize()


def _restore_undo(optimizer, snapshot):
    import torch
    with torch.no_grad():
        for p,weight,state,entries in snapshot:
            p.copy_(weight)
            if state is None:
                optimizer.state.pop(p,None)
            else:
                state.clear()
                for key,original,saved in entries:
                    original.copy_(saved)
                    state[key] = original
                optimizer.state[p] = state
        _synchronize(snapshot)


def checked_optimizer_step(optimizer):
    require_optimizer_healthy(optimizer)
    snapshot = _undo_snapshot(optimizer)
    optimizer._kcia_last_undo = 'not-needed'
    try:
        optimizer.step()
        if snapshot is not None:
            _synchronize(snapshot)
        optimizer.zero_grad(set_to_none=True)
    except BaseException:
        mark_optimizer_failed(optimizer)
        optimizer._kcia_last_undo = 'unavailable'
        if snapshot is not None:
            try:
                _restore_undo(optimizer,snapshot)
                optimizer._kcia_last_undo = 'restored'
            except BaseException:
                optimizer._kcia_last_undo = 'failed'
        raise
    finally:
        # Avoid keeping CPU undo tensors in the failing frame's traceback.
        snapshot = None
