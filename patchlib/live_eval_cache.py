"""Conservative, request-local generation cache policy for resident evaluation.

Never use disk/offloaded caches or modify the trainer's model configuration.
The estimate is an admission heuristic, not an allocator guarantee.
"""
from __future__ import annotations

import os
import inspect

MIB = 1024 ** 2


def _positive(config, name):
    value = getattr(config, name, None)
    return value if type(value) is int and value > 0 else None


def estimate_cache_bytes(config, prompt_tokens, output_tokens):
    """Upper estimate for ordinary attention and Qwen-style hybrid state.

    Assume FP32, all layers have attention, and include recurrent state for
    hybrid layers as well. Unknown layouts fall back to uncached generation.
    Encoder-decoder and non-attention state-space models are not estimated.
    """
    if getattr(config, 'is_encoder_decoder', False):
        return None
    config = getattr(config, 'text_config', None) or config
    layers = _positive(config, 'num_hidden_layers') or _positive(config, 'n_layer')
    heads = _positive(config, 'num_attention_heads') or _positive(config, 'n_head')
    hidden = _positive(config, 'hidden_size') or _positive(config, 'n_embd')
    if not layers or not heads or not hidden:
        return None
    kv_heads = _positive(config, 'num_key_value_heads') or heads
    head_dim = _positive(config, 'head_dim') or (hidden // heads if hidden % heads == 0 else None)
    if not head_dim or kv_heads > heads:
        return None
    if getattr(config, 'model_type', '') in ('mamba', 'mamba2', 'rwkv', 'jamba', 'zamba', 'zamba2'):
        return None
    # Extra allowance for temporary concatenation/growth of a dynamic cache.
    attention = 2 * layers * kv_heads * head_dim * (prompt_tokens + output_tokens) * 4
    state = 0
    types = getattr(config, 'layer_types', None) or ()
    if any(t not in ('full_attention', 'sliding_attention', 'attention', 'linear_attention') for t in types):
        return None
    if 'linear_attention' in types or getattr(config, 'linear_num_value_heads', None):
        keys = _positive(config, 'linear_num_key_heads')
        values = _positive(config, 'linear_num_value_heads')
        kd = _positive(config, 'linear_key_head_dim')
        vd = _positive(config, 'linear_value_head_dim')
        kernel = _positive(config, 'linear_conv_kernel_dim')
        if not all((keys, values, kd, vd, kernel)):
            return None
        state = layers * (values * kd * vd + (2 * keys * kd + values * vd) * kernel) * 4
    return 2 * (attention + state)


def available_memory_bytes(device):
    """Use the tighter RAM and accelerator headroom; unknown means no cache."""
    import torch
    try:
        import psutil
        from .large_event_budget_v15020 import _cgroup_available_bytes
        ram = int(psutil.virtual_memory().available)
        cgroup = _cgroup_available_bytes()
        if cgroup is not None:
            ram = min(ram, cgroup)
        device = torch.device(device)
        if device.type == 'mps':
            from .gpu_headroom import mps_headroom
            gpu = mps_headroom(torch,.8)
            return None if gpu is None else max(0,min(ram,gpu))
        if device.type == 'cuda':
            free, total = torch.cuda.mem_get_info(device)
            reserved = torch.cuda.memory_reserved(device)
            return max(0, min(ram, int(free), int(total * .8) - int(reserved)))
        if device.type == 'cpu':
            return max(0, ram)
    except (ImportError, AttributeError, RuntimeError, OSError, ValueError, TypeError):
        pass
    return None


def advertises_cache(model):
    config = model.config
    return hasattr(config, 'use_cache') or hasattr(getattr(config, 'text_config', None), 'use_cache')


def last_logit_options(model, task):
    """Greedy generation needs only the last position's vocabulary logits."""
    if task != 'causal-lm':
        return {}
    try:
        parameters = inspect.signature(model.forward).parameters
        for name in ('logits_to_keep', 'num_logits_to_keep'):
            if name in parameters and parameters[name].kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY):
                return {name: 1}
    except (TypeError, ValueError):
        pass
    return {}


def cache_policy(model, device, task, prompt_tokens, output_tokens):
    if os.environ.get('KCIA_LIVE_EVAL_CACHE', 'auto').lower() in ('0', 'off', 'false'):
        return False, 'disabled', None
    if task != 'causal-lm' or output_tokens < 2 or not advertises_cache(model):
        return False, 'unsupported', None
    generation_config = getattr(model, 'generation_config', None)
    if getattr(generation_config, 'cache_implementation', None) not in (None, 'dynamic'):
        return False, 'non_dynamic_cache', None
    if getattr(generation_config, 'cache_config', None) is not None:
        return False, 'custom_cache_config', None
    estimate = estimate_cache_bytes(model.config, prompt_tokens, output_tokens)
    if estimate is None:
        return False, 'unknown_layout', None
    available = available_memory_bytes(device)
    if available is None or estimate > min(available // 4, max(0, available - 256 * MIB)):
        return False, 'memory_budget', estimate
    return True, 'auto', estimate


def recoverable_cache_error(exc):
    """Only retry allocation errors and explicitly cache-related incompatibility."""
    import torch
    if isinstance(exc, (MemoryError, torch.OutOfMemoryError)):
        return True
    message = str(exc).lower()
    if isinstance(exc, RuntimeError) and ('out of memory' in message or 'cannot allocate memory' in message):
        return True
    if isinstance(exc, (TypeError, ValueError, NotImplementedError, AttributeError, RuntimeError)):
        return any(term in message for term in ('past_key_values', 'cache_position', 'dynamiccache', 'dynamic cache', 'use_cache', 'cache_implementation'))
    return False


def release_allocator_cache(device):
    """Best effort after the failed generate frame has already unwound."""
    import torch
    try:
        kind = torch.device(device).type
        if kind == 'mps':
            torch.mps.empty_cache()
        elif kind == 'cuda':
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
    except (AttributeError, RuntimeError, ValueError):
        pass
