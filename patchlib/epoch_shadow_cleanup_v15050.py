"""Release ONLY a failed, not-yet-published certified epoch shadow.

The active trainer, source journal, signed Epoch certificate, checkpoint,
carry archive files and network ownership are never mutated or deleted.
Closing an unused successor adapter and scratch optimizer is safe only before
any swap/fence/publication; an irreversible handoff must always fail closed.
"""
from __future__ import annotations

import gc

from .core import PatchError


def discard_unpublished_shadow(service, prepared, candidates, *, reason='', allow_ready=False):
    """Forget failed prospective model refs; leave durable carry files intact.

    Called when the async prepare task is DONE, not concurrently with a
    background prewarm. The caller is responsible for async task lifecycle.
    """
    if service is None:
        return 0
    router=service.router
    if router.pending_publication:
        raise PatchError('cannot abandon shadow during irreversible epoch publication')
    if getattr(service,'shadow_ready',False) and not allow_ready:
        raise PatchError('cannot abandon a ready shadow without a switch decision')
    # First validate ALL candidates, before clearing any service pointers.
    # This makes an accidental active-generation reference strictly fail closed.
    for item in prepared.values():
        generation=item.generation
        if generation is router.current or generation.epoch <= router.current.epoch:
            raise PatchError('refusing to discard an active/published generation')
    service._pending_shadow=None
    service.shadow_ready=False
    count=0
    for genesis, item in list(prepared.items()):
        generation=item.generation
        # Clear the stale candidate references before any file handles close;
        # a clean reload can replay *durably archived* carry exactly once.
        prepared.pop(genesis,None)
        components=candidates.pop(genesis,None)
        if components is not None:
            archive=components[0]
            if hasattr(archive,'close'):
                archive.close()
        journal=getattr(generation,'journal',None)
        if journal is not None:
            journal.close()
        optimizer=getattr(generation,'optimizer',None)
        if optimizer is not None and hasattr(optimizer,'close'):
            optimizer.close()
        # Models/optimizers are no longer owned by caches, but local bindings
        # are released at function return. No model.forward() ever runs here.
        count+=1
    gc.collect()
    return count
