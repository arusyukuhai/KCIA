"""Actor optimizer boundary shared by elastic and standalone training.

Call with the adapter lock held. Backward scales each microbatch by the
configured accumulation count, so an early flush must normalize by the actual
number of completed microbatches. Failed optimizer steps are not replayable.
"""
from __future__ import annotations

import torch


def commit_actor_window(adapter, optimizer, args, completed: int):
    from .mutation_guard import checked_optimizer_step, require_optimizer_healthy
    require_optimizer_healthy(optimizer)
    configured = args.grad_accum
    if (type(completed) is not int or type(configured) is not int or
            not 1 <= completed <= configured):
        raise ValueError('invalid completed gradient accumulation window')
    from .mixed_learning_v65 import clip_actor_grads
    with torch.no_grad():
        if completed != configured:
            scale = configured / completed
            for param in adapter.trainable_parameters():
                if param.grad is not None:
                    param.grad.mul_(scale)
        # Clipping validates finiteness when enabled; otherwise explicitly
        # validate accumulated gradients before the first optimizer mutation.
        if float(getattr(args, 'mixed_actor_grad_norm', 0.)) == 0.:
            from .local_training_v110 import _finite_gradients
            if not _finite_gradients(adapter.trainable_parameters()):
                raise ValueError('nonfinite accumulated Actor gradients; refusing optimizer update')
        else:
            clip_actor_grads(adapter, args)
        checked_optimizer_step(optimizer)
