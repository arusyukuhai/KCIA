"""Deterministic, bounded extra adapter targets for non-Transformer/HF blocks.

The existing ``auto`` layout is immutable for older signed P2P rooms.  New
rooms opt in to ``architecture``: preserve auto's 2-D policy, additionally
cover carefully identified Mamba state-space parameters and packed Qwen MoE
experts.  Selection uses only local built-in config/parameter names/shapes;
no remote Python execution, model-name guesses or runtime benchmarking.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from torch import nn

MAMBA_TYPES = frozenset({'mamba', 'mamba2'})
_MAMBA_STATES = frozenset({'A_log', 'D', 'dt_bias'})
_EXPERT_NAMES = frozenset({'weight', 'gate_up_proj', 'down_proj', 'up_proj', 'gate_proj',
                            'w1', 'w2', 'w3'})
_SSM_PATH = re.compile(r'(?:^|\.)(?:mixer|ssm|state_space|mamba)(?:\.|$)', re.I)
_GDN_PATH = re.compile(r'(?:^|\.)(?:linear_attn|gated_delta_net|gated_deltanet)(?:\.|$)', re.I)
_EXPERT_PATH = re.compile(r'(?:^|\.)(?:experts?|experts_list)(?:\.|$)', re.I)


@dataclass(frozen=True)
class SpecialTarget:
    kind: str
    rank: int
    alpha: float
    reason: str


def model_type(model: nn.Module) -> str:
    config = getattr(model, 'config', None)
    value = getattr(config, 'model_type', '')
    return value.strip().lower().replace('-', '_') if isinstance(value, str) else ''


def special_target(model_kind: str, aliases: tuple[str, ...], shape: tuple[int, ...],
                   *, requested_kind: str, room_rank: int, wide_rank: int,
                   dense_limit: int = 1_048_576) -> SpecialTarget | None:
    """New non-2D targets, or None. Never allocate huge dense fallbacks.

    Every peer makes the same choice from pinned HF model weights and shared
    room rank, so the existing signed layout hash remains authoritative.
    """
    if model_kind in MAMBA_TYPES or model_kind.startswith(('qwen3_next', 'qwen3_5')):
        for full_name in aliases:
            parent, _, pname = full_name.rpartition('.')
            if not (_SSM_PATH.search(parent) if model_kind in MAMBA_TYPES else _GDN_PATH.search(parent)):
                continue
            if pname in _MAMBA_STATES and len(shape) in (1, 2):
                if len(shape) == 1 and math.prod(shape) <= dense_limit:
                    return SpecialTarget(requested_kind, room_rank, float(room_rank), 'ssm-state')
                if len(shape) == 2:
                    if min(shape) >= room_rank:
                        return SpecialTarget(requested_kind, room_rank, float(room_rank), 'ssm-state-matrix')
                    # Original Mamba A_log can be [intermediate, state_size],
                    # with state_size much smaller than the shared rank.
                    # Keep it low-rank, rather than allocate a huge dense delta.
                    return SpecialTarget('lora', min(min(shape), wide_rank),
                                         float(min(min(shape), wide_rank)), 'ssm-state-narrow')
            if (len(shape) == 2 and pname == 'weight' and parent.endswith('.conv1d')):
                rank = min(min(shape), wide_rank)
                return SpecialTarget('lora', rank, float(rank), 'gdn-convolution-matrix')
            if (len(shape) == 3 and pname == 'weight' and parent.endswith('.conv1d')
                    and math.prod(shape) <= dense_limit):
                # Mamba depthwise kernels are generally [channels, 1, kernel].
                # A small dense delta preserves kernel expressivity; avoid CP
                # rank=1 limiting temporal kernels to a separable single term.
                return SpecialTarget(requested_kind, room_rank, float(room_rank), 'ssm-convolution')
            if (len(shape) == 1 and pname == 'bias' and parent.endswith('.conv1d')
                    and math.prod(shape) <= dense_limit):
                return SpecialTarget(requested_kind, room_rank, float(room_rank), 'ssm-convolution-bias')

    # Qwen3-MoE, Qwen3-Next etc. can store expert weights as one 3/4-D
    # tensor rather than a ModuleList of ordinary Linear layers.
    if model_kind.startswith('qwen') and len(shape) in (3, 4) and all(shape):
        for full_name in aliases:
            parent, _, pname = full_name.rpartition('.')
            if _EXPERT_PATH.search(parent) and (pname in _EXPERT_NAMES or pname.isdigit()):
                if min(shape) >= room_rank:
                    return SpecialTarget(requested_kind, room_rank, float(room_rank), 'packed-experts')
                # When number-of-experts < room rank, a full dense fallback
                # could exceed gigabytes.  A small CP-LoRA works for N-D.
                rank = min(min(shape), wide_rank)
                return SpecialTarget('lora', rank, float(rank), 'packed-experts-narrow')
    return None


def describe_coverage(model_kind: str, scope: str, groups, *, max_unadapted: int = 12):
    """JSON-safe summary for preflight diagnostics; never claim certification."""
    dims: dict[str, int] = {}
    ssm = 0
    experts = 0
    for g in groups:
        dim = str(len(g.shape))
        dims[dim] = dims.get(dim, 0) + 1
        if any(_SSM_PATH.search(a.rpartition('.')[0]) or _GDN_PATH.search(a.rpartition('.')[0]) for a in g.aliases):
            if len(g.shape) != 2:
                ssm += 1
        if len(g.shape) >= 3 and any(_EXPERT_PATH.search(a.rpartition('.')[0]) for a in g.aliases):
            experts += 1
    notes = []
    if model_kind in MAMBA_TYPES and not ssm:
        notes.append('No Mamba state/conv tensors were adapted; verify actual Mamba implementation and training-preflight')
    if model_kind.startswith(('qwen3_next', 'qwen3_5')) and not any(
            len(g.shape) != 2 and any(_GDN_PATH.search(a.rpartition('.')[0]) for a in g.aliases)
            for g in groups):
        notes.append('No Gated DeltaNet state/conv tensors found; check linear-attention kernel and training-preflight')
    if model_kind.startswith('qwen') and 'moe' in model_kind and not experts:
        notes.append('No packed Qwen expert tensors found; ModuleList Linear experts may still be covered by 2-D targets')
    if not model_kind:
        notes.append('Missing built-in config.model_type; only generic tensor selection is verified')
    return {'model_type':model_kind or 'unknown', 'target_scope':scope,
            'tensor_order_counts':dims, 'ssm_nonmatrix':ssm,
            'packed_experts':experts, 'notes':notes[:max_unadapted],
            'certified':False}


def resolve_live_target_scope(requested: str | None, manifest: dict | None = None,
                              *, existing: bool = False, room_only: bool = True) -> str:
    """Default NEW live rooms to Architecture, without reinterpreting old rooms.

    Existing pinned descriptors take precedence. Older descriptors that omit
    adapter/target_scope were created with the original 2-D auto layout.
    An explicit mismatching CLI scope must fail before model/journal mutation.
    """
    from .core import PatchError

    if not room_only:
        return requested if requested is not None else 'auto'
    pinned = None
    if isinstance(manifest, dict) and 'adapter' in manifest:
        pinned = manifest['adapter'].get('target_scope', 'auto')
    elif existing:
        pinned = 'auto'
    if pinned is not None:
        if requested is not None and requested != pinned:
            raise PatchError('target-scope differs from immutable room manifest; '
                             'create a NEW room to change adapter layout')
        return pinned
    return requested if requested is not None else 'architecture'
