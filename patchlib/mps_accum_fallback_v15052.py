"""Last-resort local MPS training policy: shorten gradient accumulation.

A single Qwen backward sometimes fits, but the next microbatch within an
accumulation window OOMs while gradients remain allocated. Lowering the
*local-only* accumulation count from 4 to 1 may permit optimizer progress.
The current incomplete window MUST already have been entirely discarded and
all gradients zeroed by the PT replay controller. No AdamW or signed event
state is reset here. This trades effective batch size for GPU headroom.
"""
from __future__ import annotations

import os


def lower_mps_accum_after_exhausted_oom(args, *, pending, discarded):
    if (pending != [0] or type(discarded) is not int or discarded<0):
        raise ValueError('MPS accumulation change requires zero uncommitted gradients')
    if os.environ.get('KCIA_MPS_AUTO_ACCUM_FALLBACK','1')=='0':
        return None
    if getattr(args,'hf_task',None)!='causal-lm' or getattr(args,'device',None) not in ('mps','auto'):
        return None
    old=getattr(args,'grad_accum',0)
    if type(old) is not int or old<2:
        return None
    # No data-schema or optimizer migration: run_step divides loss by
    # args.grad_accum, and optimizer.step() is scheduled at the new boundary.
    args.grad_accum=1
    return (old,1)
