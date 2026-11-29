"""Request-local GRPO prefix reuse; never share mutable cache across answers.

Only standard attention DynamicCache and legacy K/V tuples may be forked.
Hybrid/recurrent/custom layouts use a fresh prefix after the first answer.
"""
from __future__ import annotations

import copy
import os
import torch
from torch.nn import functional as F
from .mixed_kernels_v110 import _cached_step_logits, _rollout_logits
from .live_eval_cache import (
    available_memory_bytes, estimate_cache_bytes, recoverable_cache_error,
    release_allocator_cache,
)


def enabled():
    return os.environ.get('KCIA_GRPO_SHARED_PREFILL', 'auto').lower() not in ('0', 'off', 'false')


def _standard_kv_pair(pair):
    return (type(pair) is tuple and len(pair) == 2 and
            all(type(t) is torch.Tensor and t.ndim == 4 and t.shape[0] == 1
                and not t.requires_grad for t in pair))


def _fork_kind(past):
    if type(past) is tuple and past and all(_standard_kv_pair(p) for p in past):
        return 'legacy'
    # No dependency on transformers for custom/toy actors. Reject subclasses,
    # hybrid/recurrent/static/sliding/offloaded cache implementations.
    if type(past).__module__ != 'transformers.cache_utils' or type(past).__name__ != 'DynamicCache':
        return None
    if getattr(past, 'offloading', False):
        return None
    layers = getattr(past, 'layers', None)
    if layers is not None:
        if not layers or any(type(layer).__module__ != 'transformers.cache_utils' or
                             type(layer).__name__ != 'DynamicLayer' or
                             not _standard_kv_pair((getattr(layer, 'keys', None),
                                                    getattr(layer, 'values', None)))
                             for layer in layers):
            return None
    else:
        keys, values = getattr(past, 'key_cache', None), getattr(past, 'value_cache', None)
        if type(keys) is not list or type(values) is not list or not keys or len(keys) != len(values):
            return None
        if not all(_standard_kv_pair(pair) for pair in zip(keys, values)):
            return None
    return 'dynamic'


def _clone_past(past, kind):
    if kind == 'legacy':
        return tuple(tuple(t.clone() for t in pair) for pair in past)
    return copy.deepcopy(past)


class SharedPrefill:
    """Keep just one immutable baseline and at most one private branch.

    Caller holds the actor lock, in eval/no_grad, until all rollouts end.
    The initial distribution is independent of each sampled continuation.
    """
    def __init__(self, model, prompt, args, budget):
        self.state = {'active': None, 'past': None}
        self.device = prompt.device
        self.estimate = None
        self.kind = None
        self.uncached = False
        if budget <= 1:
            self.state['active'] = False
            logits = _rollout_logits(model, prompt, args)
        else:
            logits = _cached_step_logits(model, prompt, args, self.state)
        # log_softmax allocates a single vocab row, not a view of prompt logits.
        self.logp = F.log_softmax(logits[:, 0], dim=-1)
        del logits
        self.uncached = not self.state['active']
        if self.state['active'] and budget > 1:
            self.kind = _fork_kind(self.state['past'])
            config = getattr(model, 'config', None)
            if self.kind and config is not None:
                self.estimate = estimate_cache_bytes(config, prompt.shape[1], budget)
            if self.estimate is None:
                self.kind = None
        if budget <= 1:
            self.state.clear()

    def branch(self, *, last=False):
        if not self.state.get('active'):
            # If the first prefill was uncached, avoid retrying an unavailable
            # cache for every branch. Otherwise recompute prefix+sample once.
            return {'active': False if self.uncached else None, 'past': None}
        if not last and self.kind:
            # Existing baseline is already included in measured allocations;
            # admit an additional full branch only with conservative headroom.
            available = available_memory_bytes(self.device)
            if available is not None and self.estimate <= min(
                    available // 4, max(0, available - 256 * 1024**2)):
                try:
                    return {'active': True, 'past': _clone_past(self.state['past'], self.kind),
                            'last_len': self.state['last_len']}
                except Exception as exc:
                    if not (recoverable_cache_error(exc) or isinstance(exc, (TypeError, copy.Error))):
                        raise
                # The failed copy's traceback has unwound before cleanup.
                release_allocator_cache(self.device)
        # Transfer ownership, do not mutate a prefix that another answer needs.
        # Unsupported or low-memory caches can still accelerate one answer.
        state, self.state = self.state, {}
        self.kind = None
        return state
