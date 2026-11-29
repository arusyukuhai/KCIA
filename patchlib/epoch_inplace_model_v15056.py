"""Destructive single-resident import of a verified certified checkpoint.

Caller MUST have already set TrainerStepRouter._fatal, frozen ALL source writers,
archived the precise signed suffix and durably attested its source rowid.
On failure, the caller MUST terminate the worker and rebuild its old effective
state from original immutable genesis + old signed event journal. No rollback
is possible once any effective weight is overwritten in place.
"""
from __future__ import annotations

import asyncio
import torch

from .core import PatchError
from .shards import apply_sharded_effective_state
from .continual import enable_anchors


def replace_certified_model_in_place(old, new, prepared, archive, *,
                                     max_state_bytes):
    """Overwrite ONE model and install fresh anchors, with NO SQLite work.

    Execute on the dedicated MPS thread. The caller creates its next engine on
    the EventJournal owner thread and subsequently replays signed carries by
    separately scheduling each GPU delta apply on the MPS thread.
    """
    if (old.model is not new.model or old.adapter is not new.adapter or
            old.optimizer is new.optimizer or old.journal is new.journal or
            archive.target_genesis != new.genesis or archive.source_genesis != old.genesis or
            archive.certified_manifest != new.checkpoint_hash):
        raise PatchError('in-place generation identity / certified snapshot mismatch')
    if archive._replayed:
        raise PatchError('cannot apply a carry archive twice to the same model')
    with old.adapter.lock:
        old.optimizer.zero_grad(set_to_none=True)
        old_state=getattr(old.optimizer,'state',None)
        if old_state is not None:
            if not hasattr(old_state,'clear'):
                raise PatchError('old optimizer moments cannot be retired safely')
            old_state.clear()
        new.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            apply_sharded_effective_state(
                new.model,new.adapter,prepared.manifest,prepared.store,
                model_id=new.adapter.model_id,revision=new.adapter.revision,
                max_state_bytes=max_state_bytes)
            # The former anchor is registered on the very same nn.Module.
            # Replacing it here never creates a second model, and avoids
            # importing old generation-specific local factors as new moments.
            for group in new.adapter.groups:
                if not hasattr(group.overlay,'anchor'):
                    raise PatchError('missing predecessor Continual anchor')
                delattr(group.overlay,'anchor')
            enable_anchors(new.adapter)
    return True


async def replay_certified_carry_on_model_worker(archive,engine,*,apply_async):
    """SQLite iteration on its owner thread; model writes only via apply_async.

    `apply_async(info,prepared)` must perform one signed model delta inside
    the dedicated device worker and await its completion. The source archive
    has been durably verified under the frozen old writer barrier. Model
    replay is NOT atomic: any failure poisons the in-memory runtime and the
    caller's TrainerStepRouter must remain fatal until clean restart.
    """
    if not callable(apply_async):
        raise ValueError('missing serialized model worker')
    if archive._replayed or archive._poisoned:
        raise PatchError('carry already replayed or poisoned')
    archive._validate_engine(engine)
    archive._replayed=True
    count=0
    try:
        # events() opens SQLite cursors on the calling/main thread only.
        # It never crosses an await boundary in a different OS thread.
        for wire in archive.journal.events():
            # Signed schema and finite RMS verification are CPU-only. They
            # never read SQLite or mutate the effective model.
            info,prepared=await asyncio.to_thread(archive._check,engine,wire)
            await apply_async(info,prepared)
            count+=1
    except BaseException:
        archive._replayed=False
        archive._poisoned=True
        raise
    archive._replayed_count=count
    return count
