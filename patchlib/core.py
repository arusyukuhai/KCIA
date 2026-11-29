"""Universal tensor LoRA / LoHA with exact additive multi-peer overlays.

This adapter operates on ordinary PyTorch Parameters, rather than selected
Linear/Embedding/Conv module types. For tensors of order >=2 where every
axis >= rank, we use a rank-r CP expansion (matrix LoRA for order 2). For
LoHA, two CP expansions are multiplied elementwise. Other tensors use a
full dense trainable delta by design.

No unpickling, dynamic code execution, or arbitrary model hooks are used.
"""
from __future__ import annotations

import hashlib
import os
import weakref
import json
import math
import re
import struct
import threading
from types import MethodType
from dataclasses import dataclass
from typing import Any
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn.utils import parametrize
from safetensors.torch import load as safe_load, save as safe_save
from .architecture_targets import model_type, special_target, describe_coverage

MAGIC = b"FPAT1"
MAX_META = 8 * 1024 * 1024
# Legacy default for standalone APIs; live workers use a RAM-aware negotiated budget.
# No fixed 512-MiB rejection remains in the signed patch codec.
MAX_PATCH = None
PEER_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# The cached Khatri-Rao factors are an optional acceleration for immutable
# remote/anchor deltas.  A single process-wide budget prevents multiplying
# memory use by (layers * peers), especially on consumer GPUs.
_FROZEN_CACHE_LOCK = threading.Lock()
_FROZEN_CACHE_BUILD_LOCK = threading.Lock()
_FROZEN_CACHE_BYTES = 0


def _frozen_cache_limit() -> int:
    try:
        mib = float(os.environ.get('KCIA_REMOTE_FACTOR_CACHE_MIB', '32'))
    except ValueError:
        return 0
    return int(mib * 1024 * 1024) if math.isfinite(mib) and 0 <= mib <= 1024 else 0


def _release_frozen_cache(amount: int) -> None:
    global _FROZEN_CACHE_BYTES
    with _FROZEN_CACHE_LOCK:
        _FROZEN_CACHE_BYTES = max(0, _FROZEN_CACHE_BYTES - amount)


def _reserve_frozen_cache(amount: int) -> bool:
    global _FROZEN_CACHE_BYTES
    with _FROZEN_CACHE_LOCK:
        if amount <= 0 or _FROZEN_CACHE_BYTES + amount > _frozen_cache_limit():
            return False
        _FROZEN_CACHE_BYTES += amount
        return True


def _loha_expanded(parts: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    a, b, c, d = parts
    return ((a.unsqueeze(2) * c.unsqueeze(1)).flatten(1),
            (b.unsqueeze(2) * d.unsqueeze(1)).flatten(1))


class PatchError(ValueError):
    pass


def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _cp(factors: list[torch.Tensor]) -> torch.Tensor:
    # For matrix weights the dense update is the usual A @ B.
    if len(factors) == 2:
        return factors[0] @ factors[1].T
    # CP expansion, supporting higher-order weights without an einsum-index cap.
    x = factors[0]
    for axis, f in enumerate(factors[1:], start=1):
        x = x.unsqueeze(-2) * f.reshape(*([1] * axis), *f.shape)
    return x.sum(dim=-1)


def _loha_hybrid_factor_product(x: torch.Tensor, parts: list[torch.Tensor],
                                rank: int, alpha: float, *,
                                transposed: bool = False) -> torch.Tensor:
    """Bounded LoHA path: a small GEMM on the input, no output Khatri-Rao.

    The output might be a 250k-word vocabulary; expanding its rank**2
    factors would allocate tens of MiB.  Expanding only the input factors
    stays small for regular hidden sizes and reduces einsum scheduling cost.
    Very wide input dimensions retain the fully factored two-einsum path.
    """
    from torch.nn import functional as F
    a, b, c, d = parts
    if transposed:
        a, b, c, d = b, a, d, c
    projected_bytes = b.shape[0] * rank * rank * b.element_size()
    if projected_bytes <= 8 * 1024 ** 2:
        rhs = (b.unsqueeze(2) * d.unsqueeze(1)).flatten(1)
        projected = F.linear(x, rhs.T).reshape(*x.shape[:-1], rank, rank)
    else:
        projected = torch.einsum('...i,ir,is->...rs', x, b, d)
    y = torch.einsum('...rs,or,os->...o', projected, a, c)
    scale = alpha / rank
    return y if scale == 1 else y * scale


def _linear_factor_product(x: torch.Tensor, parts: list[torch.Tensor],
                           kind: str, rank: int, alpha: float, *,
                           transposed: bool = False) -> torch.Tensor:
    """Apply a 2-D LoRA/LoHA update without constructing its dense W matrix.

    LoHA: (A B.T) * (C D.T) == (A[:,i]*C[:,j]) (B[:,i]*D[:,j]).T.
    Kept strictly float32 to avoid changing mixed-precision rounding semantics.
    """
    from torch.nn import functional as F
    if kind == 'lora':
        left, right = parts
    else:
        # For vocabulary-sized LoHA matrices, creating a full output
        # Khatri-Rao is slower and can OOM on MPS.  This path supports
        # both trainable and immutable factors without changing their layout.
        # Either side can be vocabulary-sized (including transposed Conv1D).
        expanded_bytes = (parts[0].shape[0] + parts[1].shape[0]) * rank * rank * parts[0].element_size()
        if expanded_bytes > 32 * 1024 ** 2:
            return _loha_hybrid_factor_product(
                x, parts, rank, alpha, transposed=transposed)
        left, right = _loha_expanded(parts)
    if transposed:
        left, right = right, left
    output = F.linear(F.linear(x, right.T), left)
    scale = alpha / rank
    return output if scale == 1 else output * scale


def _embedding_factor_product(indices: torch.Tensor, parts: list[torch.Tensor],
                              kind: str, rank: int, alpha: float, *,
                              padding_idx: int | None = None,
                              scale_grad_by_freq: bool = False,
                              sparse: bool = False) -> torch.Tensor:
    """Compute indexed rows of a low-rank delta without expanding the vocab.

    For LoHA, gather A,C *before* the rank-squared Khatri-Rao expansion:
    otherwise a 250k-vocab x rank**2 intermediate consumes unnecessary GPU
    memory even though only a few hundred token rows are needed.
    """
    from torch.nn import functional as F
    if kind == 'lora':
        gathered = F.embedding(indices, parts[0], padding_idx, None, 2.0,
                               scale_grad_by_freq, sparse)
        right = parts[1]
    else:
        gathered_a = F.embedding(indices, parts[0], padding_idx, None, 2.0,
                                 scale_grad_by_freq, sparse)
        gathered_c = F.embedding(indices, parts[2], padding_idx, None, 2.0,
                                 scale_grad_by_freq, sparse)
        # Two rank-r GEMMs can be substantially cheaper than the rank-r²
        # expansion, provided the two token-by-hidden outputs do not dwarf
        # the expansion buffers. Preserve the old low-precision/autocast
        # operation order and the existing padding/frequency gradient rules.
        tokens, width = indices.numel(), parts[1].shape[0]
        direct = (rank >= 2 and parts[0].dtype in (torch.float32, torch.float64)
                  and not torch.is_autocast_enabled()
                  and not (parts[0].device.type in ('cpu', 'cuda') and
                           torch.is_autocast_enabled(parts[0].device.type))
                  and 2 * tokens * width <= (tokens + width) * rank * rank)
        if direct:
            output = F.linear(gathered_a, parts[1]) * F.linear(gathered_c, parts[3])
        else:
            gathered = (gathered_a.unsqueeze(-1) * gathered_c.unsqueeze(-2)).flatten(-2)
            right = (parts[1].unsqueeze(2) * parts[3].unsqueeze(1)).flatten(1)
            output = F.linear(gathered, right)
    if kind == 'lora':
        output = F.linear(gathered, right)
    scale = alpha / rank
    if scale != 1:
        output = output * scale
    if padding_idx is not None:
        # Normal Embedding ignores padding rows in the backward pass for ALL
        # factors; detaching just the selected outputs preserves that rule.
        # F.embedding accepts negative padding indices and normalizes them.
        pad = padding_idx if padding_idx >= 0 else parts[0].shape[0] + padding_idx
        output = torch.where((indices == pad).unsqueeze(-1),
                             output.detach(), output)
    return output


def _fast_linear_forward(module: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """Fast path only for ordinary, unmodified nn.Linear instances.

    The registered parametrization remains authoritative for any other access
    to .weight and for checkpoint/serialization; no signed layout changes.
    """
    from torch.nn import functional as F
    if not hasattr(module, 'parametrizations') or 'weight' not in module.parametrizations:
        # After merge_into_base the normal, unparametrized weight is restored.
        return F.linear(x, module.weight, module.bias)
    plist = module.parametrizations.weight
    overlay = plist[0]
    base = plist.original
    if overlay.fast_linear_eligible(x, base):
        update = overlay.apply_linear(x)
        return F.linear(x, base, module.bias) + update
    # Very large language-model heads (often tied to the embedding matrix)
    # cannot afford a dense float32 adapter delta. Use a factor-only update
    # even if the usual FLOPs heuristic prefers the dense matrix or the
    # checkpoint uses a lower-precision base dtype.
    threshold_mib = max(1., float(os.environ.get('KCIA_LARGE_WEIGHT_FACTOR_MIB', '64')))
    if (os.environ.get('KCIA_FAST_FACTOR_LINEAR', '1') != '0'
            and base.ndim == 2 and x.ndim >= 1 and x.shape[-1] == base.shape[1]
            and base.numel() * base.element_size() >= threshold_mib * 1024 ** 2
            and x.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and base.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and x.device == base.device
            and all(not piece.dense and len(piece.shape) == 2
                    for piece in [overlay.local, *overlay.remotes.values(),
                                  *([overlay.anchor] if hasattr(overlay, 'anchor') else [])])):
        # The base GEMM uses the original dtype/autocast; factor arithmetic is
        # kept FP32 as in delta(), and only its small output is converted.
        base_output = F.linear(x, base, module.bias)
        update = overlay.apply_linear(x.float()).to(base_output.dtype)
        return base_output + update
    return F.linear(x, module.weight, module.bias)


def _fast_embedding_forward(module: nn.Embedding, input: torch.Tensor) -> torch.Tensor:
    """Gather only requested LoRA/LoHA rows, never materialize a vocab x hidden delta.

    The unchanged original base weight is used for the actual embedding gather.
    This is especially important for Qwen's very large vocabulary.  Both the
    anchored local difference and remote factors are applied in token space.
    """
    from torch.nn import functional as F
    if not hasattr(module, 'parametrizations') or 'weight' not in module.parametrizations:
        return F.embedding(input, module.weight, module.padding_idx, module.max_norm,
                           module.norm_type, module.scale_grad_by_freq, module.sparse)
    plist = module.parametrizations.weight
    overlay, base = plist[0], plist.original
    # max_norm renormalizes full weight *in place*, which cannot be reproduced
    # by gathering the base and factors separately. Keep the original semantics.
    if (module.max_norm is not None or module.scale_grad_by_freq or module.sparse
            or base.ndim != 2):
        return F.embedding(input, module.weight, module.padding_idx, module.max_norm,
                           module.norm_type, module.scale_grad_by_freq, module.sparse)
    base_output = F.embedding(input, base, module.padding_idx, None,
                              module.norm_type, module.scale_grad_by_freq, module.sparse)
    return base_output + overlay.apply_embedding(input, padding_idx=module.padding_idx,
                                                  scale_grad_by_freq=module.scale_grad_by_freq,
                                                  sparse=module.sparse).to(dtype=base_output.dtype)


def _fast_conv1d_forward(module: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """GPT-2/HF Conv1D orientation: W is [input, output], not [output, input].

    Preserve the original addmm+bias+view semantics and use the factorized
    update only for supported fp32 shapes. No dependency on transformers at
    import time; only exact trusted Conv1D modules receive this override.
    """
    shape = x.size()[:-1] + (module.nf,)
    flattened = x.view(-1, x.size(-1))
    if not hasattr(module, 'parametrizations') or 'weight' not in module.parametrizations:
        return torch.addmm(module.bias, flattened, module.weight).view(shape)
    plist = module.parametrizations.weight
    overlay, base = plist[0], plist.original
    if overlay.fast_linear_eligible(flattened, base, transposed=True):
        base_output = torch.addmm(module.bias, flattened, base)
        return (base_output + overlay.apply_linear(flattened, transposed=True)).view(shape)
    return torch.addmm(module.bias, flattened, module.weight).view(shape)



class FactorDelta(nn.Module):
    """Trainable factors. Base tensors are never modified by this class."""
    def __init__(self, shape: tuple[int, ...], kind: str, rank: int, alpha: float,
                 init_style: str = 'balanced'):
        super().__init__()
        if kind not in ("lora", "loha") or rank <= 0 or alpha <= 0:
            raise ValueError("kind must be lora/loha; rank and alpha must be positive")
        self.shape = tuple(int(x) for x in shape)
        if init_style not in ('legacy','balanced'):
            raise ValueError('invalid factor initialization')
        self.init_style = init_style
        self.kind, self.rank, self.alpha = kind, rank, float(alpha)
        self.dense = len(shape) < 2 or min(shape) < rank
        self.parts = nn.ParameterList()
        if self.dense:
            # Explicitly retain full-shape parameters when any dimension < rank.
            self.parts.append(nn.Parameter(torch.zeros(shape, dtype=torch.float32)))
        else:
            groups = 1 if kind == "lora" else 2
            for group in range(groups):
                for axis, dimension in enumerate(shape):
                    x = torch.empty(dimension, rank, dtype=torch.float32)
                    # Initialize one factor in the only trainable LoRA branch at 0.
                    # LoHA: its *second* CP branch has one zero factor; the first
                    # CP branch is nonzero, preventing the dead-gradient pitfall.
                    if (kind == "lora" and axis == len(shape)-1) or (kind == "loha" and group == 1 and axis == len(shape)-1):
                        nn.init.zeros_(x)
                    elif init_style == 'balanced' and len(shape)==2 and kind=='lora':
                        nn.init.normal_(x,mean=0,std=(1. / math.sqrt(shape[1]) if axis==0 else 1.))
                    elif init_style == 'balanced' and len(shape) == 2 and kind == 'loha':
                        # The first CP product has RMS~1; the *other* product
                        # is exactly zero at step zero but has a nonzero
                        # derivative wrt its last factor. Legacy std=.02 in
                        # BOTH branches made the LoHa startup gradient tiny.
                        std = rank ** (-.25) if group == 0 else rank ** (-.5)
                        nn.init.normal_(x, mean=0, std=std)
                    else:
                        nn.init.normal_(x, mean=0, std=0.2 if len(shape) > 2 else 0.02)
                    self.parts.append(nn.Parameter(x))

    def expected_shapes(self) -> list[tuple[int, ...]]:
        if self.dense:
            return [self.shape]
        return [(d, self.rank) for _ in range(1 if self.kind == 'lora' else 2) for d in self.shape]

    def delta(self) -> torch.Tensor:
        if self.dense:
            return self.parts[0]
        n = len(self.shape)
        a = _cp(list(self.parts[:n]))
        if self.kind == 'loha':
            a = a * _cp(list(self.parts[n:]))
        return a * (self.alpha / self.rank)

    def embedding_update(self, indices: torch.Tensor, *, padding_idx: int | None = None,
                         scale_grad_by_freq: bool = False, sparse: bool = False) -> torch.Tensor:
        """Evaluate just the selected embedding rows with differentiable factors.

        Supports LoHA's rank-squared expansion but not a vocab-sized delta.
        The dense fallback is gathered rather than multiplied.
        """
        from torch.nn import functional as F
        if self.dense or len(self.shape) != 2:
            return F.embedding(indices, self.delta(), padding_idx, None, 2.0,
                               scale_grad_by_freq, sparse)
        return _embedding_factor_product(indices, list(self.parts), self.kind,
                                         self.rank, self.alpha,
                                         padding_idx=padding_idx,
                                         scale_grad_by_freq=scale_grad_by_freq,
                                         sparse=sparse)

    def linear_update(self, x: torch.Tensor, *, transposed: bool = False) -> torch.Tensor:
        if self.dense or len(self.shape) != 2:
            weight = self.delta()
            return torch.nn.functional.linear(x, weight.T if transposed else weight)
        return _linear_factor_product(x, list(self.parts), self.kind,
                                      self.rank, self.alpha, transposed=transposed)


class FrozenDelta(nn.Module):
    """An untrusted remote patch converted to immutable, validated buffers."""
    def __init__(self, spec: FactorDelta, tensors: list[torch.Tensor]):
        super().__init__()
        self.shape, self.kind = spec.shape, spec.kind
        # Signed incoming factors can have a different physical rank; use that
        # actual factor width for the delta scale, never the receiver's rank.
        self.rank = spec.rank if spec.dense else int(tensors[0].shape[-1])
        self.alpha, self.dense = spec.alpha, spec.dense
        for i, tensor in enumerate(tensors):
            self.register_buffer(f"part{i}", tensor.detach().to(dtype=torch.float32).clone(), persistent=False)
        self.nparts = len(tensors)
        # Derived buffers are disposable and not serialized. Anchors use this
        # same class but are refreshed in place after each local commit.
        self.register_buffer('_expanded_left', None, persistent=False)
        self.register_buffer('_expanded_right', None, persistent=False)
        self._expanded_sources = ()
        self._expanded_versions = ()

    def _clear_expanded_cache(self):
        self._expanded_left = self._expanded_right = None
        self._expanded_sources = self._expanded_versions = ()

    def _apply(self, fn, recurse=True):
        # Device/dtype conversion must not transform derived buffers in place
        # or retain reservations sized for the old dtype.
        with _FROZEN_CACHE_BUILD_LOCK:
            self._clear_expanded_cache()
        return super()._apply(fn, recurse=recurse)

    def _cached_expansion(self, parts):
        # Tensor identity AND mutation counters matter: anchors use copy_ and
        # Resume/Module._apply can replace their registered buffers. Inference
        # tensors have no mutation counter, so never persist their expansion.
        try:
            versions = tuple(p._version for p in parts)
        except RuntimeError:
            versions = None
        def matches(left, right):
            return (versions is not None and left is not None and right is not None
                    and versions == self._expanded_versions
                    and len(self._expanded_sources) == len(parts)
                    and all(ref() is part for ref, part in zip(self._expanded_sources, parts)))

        # Cache hits do not wait for another layer's expansion to finish.
        # Mutations are serialized by the adapter's existing model lock.
        left, right = self._expanded_left, self._expanded_right
        if matches(left, right):
            return left, right
        with _FROZEN_CACHE_BUILD_LOCK:
            left, right = self._expanded_left, self._expanded_right
            if matches(left, right):
                return left, right
            self._clear_expanded_cache()
            del left, right
            if versions is None:
                return None, None
            left_bytes = self.shape[0] * self.rank**2 * parts[0].element_size()
            right_bytes = self.shape[1] * self.rank**2 * parts[1].element_size()
            size = left_bytes + right_bytes
            if not _reserve_frozen_cache(size):
                return None, None
            # A cache first populated in Live Eval must remain usable by
            # autograd later. Do not create persistent inference tensors.
            finalizers = []
            registered = 0
            try:
                with torch.inference_mode(False), torch.no_grad():
                    left, right = _loha_expanded(parts)
                # Charge live cached tensor objects, not the module's entire
                # lifetime; replacement can release the old generation.
                for value, amount in ((left, left_bytes), (right, right_bytes)):
                    finalizers.append(weakref.finalize(value, _release_frozen_cache, amount))
                    registered += amount
                self._expanded_sources = tuple(weakref.ref(p) for p in parts)
                self._expanded_versions = versions
                self._expanded_left, self._expanded_right = left, right
            except BaseException:
                self._clear_expanded_cache()
                for finalize in finalizers:
                    finalize()
                _release_frozen_cache(size - registered)
                raise
            return left, right

    def delta(self):
        parts = [getattr(self, f"part{i}") for i in range(self.nparts)]
        if self.dense:
            return parts[0]
        n = len(self.shape)
        a = _cp(parts[:n])
        if self.kind == "loha":
            a = a * _cp(parts[n:])
        return a * (self.alpha / self.rank)

    def embedding_update(self, indices: torch.Tensor, *, padding_idx: int | None = None,
                         scale_grad_by_freq: bool = False, sparse: bool = False) -> torch.Tensor:
        from torch.nn import functional as F
        parts = [getattr(self, f"part{i}") for i in range(self.nparts)]
        if self.dense or len(self.shape) != 2:
            return F.embedding(indices, self.delta(), padding_idx, None, 2.0,
                               scale_grad_by_freq, sparse)
        return _embedding_factor_product(indices, parts, self.kind,
                                         self.rank, self.alpha,
                                         padding_idx=padding_idx,
                                         scale_grad_by_freq=scale_grad_by_freq,
                                         sparse=sparse)

    def linear_update(self, x: torch.Tensor, *, transposed: bool = False) -> torch.Tensor:
        from torch.nn import functional as F
        if self.dense or len(self.shape) != 2:
            weight = self.delta()
            return F.linear(x, weight.T if transposed else weight)
        parts = [getattr(self, f"part{i}") for i in range(self.nparts)]
        if self.kind == 'lora':
            return _linear_factor_product(x, parts, self.kind, self.rank,
                                          self.alpha, transposed=transposed)
        left, right = self._cached_expansion(parts)
        if left is None or right is None:
            # The shared build lock is never held during ordinary GEMMs.
            return _linear_factor_product(x, parts, self.kind, self.rank,
                                          self.alpha, transposed=transposed)
        if transposed:
            left, right = right, left
        output = F.linear(F.linear(x, right.T), left)
        scale = self.alpha / self.rank
        return output if scale == 1 else output * scale



class Overlay(nn.Module):
    def __init__(self, local: FactorDelta):
        super().__init__()
        self.local = local
        self.remotes = nn.ModuleDict()
        self._peer_ids: dict[str, str] = {}

    def install(self, peer_id: str, parts: list[torch.Tensor]) -> None:
        key = hashlib.sha256(peer_id.encode()).hexdigest()
        self.remotes[key] = FrozenDelta(self.local, parts).to(self.local.parts[0].device)
        self._peer_ids[peer_id] = key

    def remove(self, peer_id: str) -> None:
        key = self._peer_ids.pop(peer_id, None)
        if key is not None and key in self.remotes:
            del self.remotes[key]

    def forward(self, base: torch.Tensor) -> torch.Tensor:
        # Crucially average the *updates*, NOT the LoRA/LoHA factor matrices.
        delta = self.local.delta()
        # Continual elastic mode keeps optimizer/factors across commits. A frozen
        # low-rank anchor is subtracted so previously committed local factors
        # cannot be counted twice. Legacy overlays have no anchor.
        if hasattr(self, 'anchor'):
            delta = delta - self.anchor.delta()
        for remote in self.remotes.values():
            delta = delta + remote.delta()
        if self.remotes:
            delta = delta / (1 + len(self.remotes))
        return base + delta.to(dtype=base.dtype)

    def apply_embedding(self, indices: torch.Tensor, *, padding_idx: int | None = None,
                        scale_grad_by_freq: bool = False, sparse: bool = False) -> torch.Tensor:
        """Match Overlay.forward's anchored + averaged updates without dense weights."""
        kwargs = dict(padding_idx=padding_idx,
                      scale_grad_by_freq=scale_grad_by_freq, sparse=sparse)
        update = self.local.embedding_update(indices, **kwargs)
        if hasattr(self, 'anchor'):
            update = update - self.anchor.embedding_update(indices, **kwargs)
        for remote in self.remotes.values():
            update = update + remote.embedding_update(indices, **kwargs)
        return update / (1 + len(self.remotes)) if self.remotes else update

    def fast_linear_eligible(self, x: torch.Tensor, base: torch.Tensor, *,
                             transposed: bool = False) -> bool:
        # Mixed precision autocast changes the rounding order of (W + delta),
        # so leave that path exactly as the original parametrization implemented.
        if (x.ndim < 1 or base.ndim != 2 or x.dtype != torch.float32 or
                base.dtype != torch.float32 or
                x.shape[-1] != base.shape[0 if transposed else 1]):
            return False
        if os.environ.get('KCIA_FAST_FACTOR_LINEAR', '1') == '0':
            return False
        if torch.is_autocast_enabled():
            return False
        if x.device.type in ('cuda', 'cpu') and torch.is_autocast_enabled(x.device.type):
            return False
        pieces = [self.local, *self.remotes.values()]
        if hasattr(self, 'anchor'):
            pieces.append(self.anchor)
        # For many tokens, dense GEMM reuses each weight and can outperform
        # the r^2 expansion. Avoid that especially for heterogeneous ranks.
        tokens = x.numel() // base.shape[0 if transposed else 1]
        work = sum((p.rank ** 2 if p.kind == 'loha' else p.rank) *
                   (base.shape[0] + base.shape[1]) for p in pieces)
        return bool(work and tokens * work <= 2 * base.numel() * len(pieces))

    def apply_linear(self, x: torch.Tensor, *, transposed: bool = False) -> torch.Tensor:
        # Match Overlay.forward's additive anchoring and peer averaging.
        update = self.local.linear_update(x, transposed=transposed)
        if hasattr(self, 'anchor'):
            update = update - self.anchor.linear_update(x, transposed=transposed)
        for remote in self.remotes.values():
            update = update + remote.linear_update(x, transposed=transposed)
        return update / (1 + len(self.remotes)) if self.remotes else update


@dataclass
class Group:
    canonical: str
    aliases: tuple[str, ...]
    shape: tuple[int, ...]
    overlay: Overlay


class UniversalAdapter:
    def __init__(self, model: nn.Module, model_id: str, revision: str, *,
                 kind: str = 'loha', rank: int = 16, alpha: float | None = None,
                 max_peers: int = 8, target_scope: str = 'all',
                 init_style: str = 'balanced', wide_lora_rank: int = 4,
                 local_rank: int | None = None):
        if not isinstance(wide_lora_rank,int) or not 1 <= wide_lora_rank <= 16:
            raise ValueError('wide_lora_rank must be between 1 and 16')
        self.wide_lora_rank=wide_lora_rank
        if rank <= 0 or max_peers < 1:
            raise ValueError('rank and max_peers must be positive')
        if kind not in ('lora', 'loha'):
            raise ValueError('kind must be lora or loha')
        self.model, self.model_id, self.revision = model, model_id, revision
        self.kind, self.rank = kind, rank
        # The signed room rank is an immutable MAXIMUM, not a physical allocation.
        # All members must run heterogeneous-rank aware clients before sharing
        # updates from lower-ranked peers.
        self.local_rank = rank if local_rank is None else local_rank
        if (type(self.local_rank) is not int or not 1 <= self.local_rank <= rank or
                (kind != 'loha' and self.local_rank != rank)):
            raise ValueError('local_rank must be in 1..room rank for LoHA only')
        self.alpha = float(rank if alpha is None else alpha)
        if target_scope not in ('all','gpt_neo_linear','gpt_neo_full','auto','linear','universal','architecture'):
            raise ValueError('unsupported target_scope')
        self.target_scope = target_scope
        self.init_style = init_style
        self.max_peers = max_peers
        self.lock = threading.RLock()
        self.architecture_type = model_type(model)
        self.groups: list[Group] = []
        self.remote_versions: dict[str, int] = {}
        self._attach()
        if self.target_scope in ('gpt_neo_linear','gpt_neo_full','auto','linear','universal','architecture'):
            # Filtering adapter targets is NOT enough: excluded pretrained
            # parameters must be frozen too. Otherwise autograd still computes
            # embedding/LM head/LayerNorm gradients (and optimizer scope is
            # misleading), wasting memory and potentially leaking grads.
            trainable_ids={id(param) for g in self.groups for param in g.overlay.local.parts}
            for param in self.model.parameters():
                if id(param) not in trainable_ids:
                    param.requires_grad_(False)
        if not self.groups:
            raise ValueError(
                'No compatible trainable LoRA/LoHA targets for this architecture '
                f'(scope={self.target_scope!r}, rank={self.rank}, wide_lora_rank={self.wide_lora_rank}). '
                'For narrow matrices use a smaller SHARED --rank/--wide-lora-rank '
                'in a NEW P2P room. For custom convolution/N-D tensors, '
                'explicitly select --target-scope universal after a successful '
                'training-preflight; never change a running room adapter layout.')
        self.layout = self._layout_digest()
        self.coverage = describe_coverage(self.architecture_type, self.target_scope, self.groups)
        self.local_training_rank = self.local_rank

    def set_local_training_rank(self, rank: int) -> None:
        # Changing factor shapes after allocating optimizer/anchor/working
        # snapshots would corrupt signed history. Require a fresh peer.
        if rank != self.local_rank:
            raise ValueError('physical LoHA rank is pinned at adapter construction')

    def _attach(self):
        """Bind each original Parameter exactly once, including all tied aliases.

        `auto` is architecture-neutral: embeddings and output heads use a small
        LoRA, as do strongly rectangular 2-D projections; other linear/2-D
        weights use the requested LoHa. Names and get_output_embeddings() are
        used as hints, but rank selection is always recorded in the layout.
        """
        owners: dict[int, list[tuple[str, nn.Module, str, nn.Parameter]]] = {}
        # Universal mode preserves names of shared module aliases. Legacy
        # modes retain their original signed layout digests.
        bound_fields = set()
        iterator = (self.model.named_modules(remove_duplicate=False) if
                    self.target_scope == 'universal' else self.model.named_modules())
        for module_path, module in iterator:
            for pname, param in list(module.named_parameters(recurse=False)):
                if not isinstance(param, nn.Parameter) or not param.is_floating_point() or param.is_sparse:
                    continue
                fullname = (module_path + '.' + pname).lstrip('.')
                owners.setdefault(id(param), []).append((fullname, module, pname, param))

        output_id = None
        get_output = getattr(self.model, 'get_output_embeddings', None)
        if callable(get_output):
            try:
                output = get_output()
                if isinstance(output, nn.Module):
                    weight = getattr(output, 'weight', None)
                    if isinstance(weight, nn.Parameter):
                        output_id = id(weight)
            except (AttributeError, NotImplementedError):
                pass

        for entries in owners.values():
            name, _, _, param = entries[0]
            aliases = tuple(item[0] for item in entries)
            shape = tuple(param.shape)
            if self.target_scope == 'universal':
                # Any ordinary differentiable floating Parameter may be
                # targeted, including custom MoE/router, 1-D or N-D kernels.
                if not shape or any(dim <= 0 for dim in shape):
                    continue
                if param.dtype not in (torch.float16, torch.float32, torch.float64, torch.bfloat16):
                    raise PatchError(f'{name}: unsupported floating dtype {param.dtype}; '
                                     'dequantize with a trusted backend before attaching')
                if (len(shape)<2 or min(shape)<self.rank) and math.prod(shape)>1_048_576:
                    raise PatchError(f'{name}: dense adapter fallback exceeds 1,048,576 elements; '
                                     'reduce rank or use a custom factor backend')
                wide = False
            elif self.target_scope in ('gpt_neo_linear', 'gpt_neo_full'):
                linear = any(
                    pname == 'weight' and isinstance(module, nn.Linear)
                    and re.fullmatch(r'transformer\.h\.\d+\.(?:attn\.attention\.(?:q_proj|k_proj|v_proj|out_proj)|mlp\.(?:c_fc|c_proj))', path.rpartition('.')[0])
                    for path, module, pname, _ in entries
                )
                embedding = any(
                    pname == 'weight' and isinstance(module, nn.Embedding)
                    and path in ('transformer.wte.weight', 'transformer.wpe.weight')
                    for path, module, pname, _ in entries
                )
                head = any(path == 'lm_head.weight' and isinstance(module, nn.Linear)
                           for path, module, pname, _ in entries)
                if not (linear or (self.target_scope == 'gpt_neo_full' and (embedding or head))):
                    continue
                if len(shape) != 2 or min(shape) < self.rank:
                    continue
                wide = (self.target_scope == 'gpt_neo_full' and self.kind == 'loha'
                        and (embedding or head))
            elif self.target_scope == 'linear':
                # Architecture-neutral LoRA-Muon / projection-only policy.
                # Do not accidentally train LayerNorms, embeddings, heads or
                # unused router tensors; never create a dense fallback.
                if (len(shape)!=2 or min(shape)<self.rank or
                    any(pname=='weight' and isinstance(module,(nn.Embedding,nn.EmbeddingBag)) for _,module,pname,_ in entries) or
                    output_id == id(param) or
                    not any(pname=='weight' and
                            (isinstance(module,nn.Linear) or type(module).__name__=='Conv1D')
                            for _,module,pname,_ in entries)):
                    continue
                wide=False
            elif self.target_scope in ('auto', 'architecture'):
                # Skip biases, norms and arbitrary dense 1-D parameters. Pick
                # any 2-D weight (not only GPT-Neo paths), including GPT-2's
                # Conv1D and custom HF modules. Small matrices cannot support
                # the requested factor rank and are skipped, not made dense.
                special = (special_target(self.architecture_type, aliases, shape,
                                          requested_kind=self.kind, room_rank=self.rank,
                                          wide_rank=self.wide_lora_rank)
                           if self.target_scope == 'architecture' else None)
                if special is None and (len(shape) != 2 or not any(pname == 'weight' for _, _, pname, _ in entries)):
                    continue
                is_embedding = any(
                    pname == 'weight' and isinstance(module, (nn.Embedding, nn.EmbeddingBag))
                    for _, module, pname, _ in entries
                )
                is_output = output_id == id(param)
                is_head = any(
                    pname == 'weight' and path.rsplit('.', 1)[0].rsplit('.', 1)[-1].lower()
                    in ('lm_head', 'embed_out', 'output_projection',
                        'output_layer', 'language_model_head', 'classifier', 'score')
                    for path, _, pname, _ in entries
                )
                # Linear projections whose major dimension is >=8x the minor
                # dimension have much larger LoHa wire factors than LoRA.
                # Even unusual dimensions (min < LoHa rank) can be LoRA if
                # min >= low-rank LoRA size.
                rectangular = min(shape) > 0 and max(shape) >= 8 * min(shape)
                wide = (self.kind == 'loha' and
                        (is_embedding or is_output or is_head or rectangular))
                required_rank = self.wide_lora_rank if wide else self.rank
                if special is None and min(shape) < required_rank:
                    continue
            else:
                wide = False  # Explicit `all` is backward-compatible.
            if param.device.type == 'meta':
                raise ValueError(f'Meta-device param {name} must be materialized first')
            group_kind = 'lora' if wide else self.kind
            group_rank = self.wide_lora_rank if wide else self.rank
            group_alpha = float(group_rank) if wide else self.alpha
            if self.target_scope == 'architecture' and special is not None:
                group_kind, group_rank, group_alpha = special.kind, special.rank, special.alpha
                if special.kind == self.kind and special.rank == self.rank:
                    group_alpha = self.alpha
            # Keep the dense fallback decision canonical: when a small tensor
            # did not support the shared rank, all peers must use dense.
            physical_rank = (self.local_rank if group_kind == 'loha' and
                             shape and min(shape) >= group_rank else group_rank)
            overlay = Overlay(FactorDelta(shape, group_kind, physical_rank, group_alpha,
                                          init_style=self.init_style)).to(device=param.device)
            param.requires_grad_(False)
            # Some weight-tied models expose the same Parameter through several
            # modules. Register the exact same Overlay on ALL aliases.
            for _, module, pname, _ in entries:
                if self.target_scope == 'universal' and (id(module),pname) in bound_fields:
                    continue
                bound_fields.add((id(module),pname))
                # PyTorch ordinarily calls Overlay.forward *once* when
                # registering a parametrization to validate its shape. For a
                # Qwen-sized embedding this eagerly allocates ~1 GiB just to
                # check a shape already guaranteed by FactorDelta. Skip that
                # destructive materialization on trusted built-in 2-D layers.
                trusted_large_weight = (pname == 'weight' and len(shape) == 2
                    and type(module) in (nn.Embedding, nn.Linear)
                    and param.numel() * param.element_size() >= 64 * 1024 ** 2)
                parametrize.register_parametrization(module, pname, overlay,
                    unsafe=(bool(getattr(self.model,'_kcia_streaming_base_info',None))
                            or trusted_large_weight))
                # Only regular nn.Linear, not HF subclasses with custom forward.
                # PyTorch mutates the class after register_parametrization.
                if (pname == 'weight' and not getattr(self.model, '_kcia_streaming_base_info', None)
                        and module.__class__.__name__ == 'ParametrizedLinear'
                        and module.__class__.__mro__[1] is nn.Linear
                        and 'forward' not in module.__dict__):
                    module.forward = MethodType(_fast_linear_forward, module)
                elif (pname == 'weight' and not getattr(self.model, '_kcia_streaming_base_info', None)
                      and module.__class__.__name__ == 'ParametrizedEmbedding'
                      and module.__class__.__mro__[1] is nn.Embedding
                      and getattr(module, 'max_norm', None) is None
                      and not getattr(module, 'scale_grad_by_freq', False)
                      and not getattr(module, 'sparse', False)
                      and 'forward' not in module.__dict__):
                    # Qwen, Llama and GPT embeddings must not expand giant
                    # rank-4/8 deltas into full vocabulary matrices.
                    module.forward = MethodType(_fast_embedding_forward, module)
                elif (pname == 'weight' and not getattr(self.model, '_kcia_streaming_base_info', None)
                      and module.__class__.__name__ == 'ParametrizedConv1D'
                      and module.__class__.__mro__[1].__name__ == 'Conv1D'
                      and module.__class__.__mro__[1].__module__ == 'transformers.pytorch_utils'
                      and getattr(module, 'nf', None) == shape[1]
                      and getattr(module, 'bias', None) is not None
                      and 'forward' not in module.__dict__):
                    # HF GPT-2 projection kernels store weights as [in, out].
                    # No new adapter layout, wire format or checkpoint state.
                    module.forward = MethodType(_fast_conv1d_forward, module)
            self.groups.append(Group(name, aliases, shape, overlay))
        self.groups.sort(key=lambda x: x.canonical)

    def _layout_digest(self):
        schema = [[x.canonical, list(x.aliases), list(x.shape),
                   x.overlay.local.kind,
                   self.rank if x.overlay.local.kind == 'loha' and not x.overlay.local.dense else x.overlay.local.rank,
                   x.overlay.local.alpha]
                  for x in self.groups]
        return hashlib.sha256(_canonical_json(schema)).hexdigest()

    def trainable_parameters(self):
        seen = set()
        for g in self.groups:
            for param in g.overlay.local.parameters():
                if id(param) not in seen:
                    seen.add(id(param))
                    yield param

    def counts(self) -> dict[str, int]:
        params = sum(math.prod(g.shape) for g in self.groups)
        patch = sum(sum(math.prod(shape) for shape in g.overlay.local.expected_shapes()) for g in self.groups)
        return {"original": params, "patch": patch, "groups": len(self.groups),
                "dense_fallback": sum(g.overlay.local.dense for g in self.groups),
                "wide_lora_groups": sum(g.overlay.local.kind=='lora' for g in self.groups),
                "wide_lora_rank": self.wide_lora_rank}

    def _metadata(self, peer_id: str, seq: int) -> dict[str, Any]:
        return {"format": 1, "model_id": self.model_id, "revision": self.revision,
                **({"rank_protocol": "heterogeneous-loha-v1"} if self.local_rank != self.rank else {}),
                "layout": self.layout, "kind": self.kind, "rank": self.rank,
                "alpha": self.alpha, "peer_id": peer_id, "seq": seq,
                "targets": [{"name": g.canonical, "aliases": list(g.aliases),
                             "shape": list(g.shape), "dense": g.overlay.local.dense,
                             "kind":g.overlay.local.kind, "rank":g.overlay.local.rank,
                             "alpha":g.overlay.local.alpha}
                            for g in self.groups]}

    def export(self, peer_id: str, seq: int = 0, dtype: str = 'float32', *,
               extra_meta: dict[str, Any] | None = None,
               selected_targets: tuple[int, ...] | None = None) -> bytes:
        if not PEER_ID.fullmatch(peer_id) or seq < 0:
            raise PatchError('invalid peer ID / sequence number')
        if dtype not in ('float32', 'float16'):
            raise PatchError('dtype must be float32 or float16')
        if selected_targets is not None:
            if (not isinstance(selected_targets, tuple) or
                not selected_targets or selected_targets != tuple(sorted(set(selected_targets))) or
                any(type(i) is not int or i < 0 or i >= len(self.groups)
                    for i in selected_targets) or len(selected_targets) == len(self.groups)):
                raise PatchError('invalid sparse signed target selection')
        with self.lock:
            weights = {}
            for idx, group in enumerate(self.groups):
                if selected_targets is not None and idx not in selected_targets:
                    continue
                for j, param in enumerate(group.overlay.local.parts):
                    x = param.detach().cpu().contiguous()
                    weights[f'p{idx}.f{j}'] = x.to(getattr(torch, dtype))
            meta = self._metadata(peer_id, seq)
            if selected_targets is not None:
                meta['sparse_targets'] = list(selected_targets)
            if extra_meta:
                if set(extra_meta) & set(meta):
                    raise PatchError('extra metadata must not override patch identity')
                meta.update(extra_meta)
            return encode_patch(meta, weights)

    def _validate(self, meta: dict[str, Any], weights: dict[str, torch.Tensor], *,
                  local_only: bool = False) -> list[list[torch.Tensor]]:
        """Validate either legacy full-rank or signed heterogeneous LoHA wire.

        Never pad incoming low-rank tensors: they are authenticated under their
        actual shapes, so wire bytes and replay buffers scale with sender rank.
        """
        reference = self._metadata(meta.get('peer_id', ''), meta.get('seq', -1))
        for key in ('format','model_id','revision','layout','kind','rank','alpha'):
            if meta.get(key) != reference[key]:
                raise PatchError(f'patch incompatible: {key}')
        if type(meta.get('seq')) is not int or meta['seq'] < 0:
            raise PatchError('invalid patch sequence')
        if not isinstance(meta.get('peer_id'),str) or not PEER_ID.fullmatch(meta['peer_id']):
            raise PatchError('invalid patch peer ID')
        incoming = meta.get('targets')
        canonical = reference['targets']
        if not isinstance(incoming,list) or len(incoming) != len(canonical):
            raise PatchError('invalid patch targets count')
        protocol = meta.get('rank_protocol')
        if protocol not in (None, 'heterogeneous-loha-v1'):
            raise PatchError('unsupported rank protocol')
        selected=meta.get('sparse_targets')
        if selected is not None:
            if (local_only or not isinstance(selected,list) or not selected or
                len(selected) >= len(self.groups) or
                any(type(i) is not int or i < 0 or i >= len(self.groups) for i in selected) or
                selected != sorted(set(selected))):
                raise PatchError('invalid sparse target metadata or local checkpoint')
            selected=set(selected)
        all_parts,expected=[],set()
        for i, (g, target, orig) in enumerate(zip(self.groups,incoming,canonical)):
            if not isinstance(target,dict) or set(target)!=set(orig):
                raise PatchError('invalid signed target metadata')
            for key in ('name','aliases','shape','dense','kind','alpha'):
                if target.get(key)!=orig[key]:
                    raise PatchError(f'patch incompatible target {i}: {key}')
            signed_rank = target.get('rank')
            if type(signed_rank) is not int or signed_rank < 1:
                raise PatchError('invalid signed factor rank')
            local=g.overlay.local
            if local.kind != 'loha' or local.dense:
                if signed_rank != local.rank:
                    raise PatchError('non-LoHA/dense target rank cannot vary')
            elif signed_rank > self.rank:
                raise PatchError('invalid signed factor rank')
            elif signed_rank != local.rank and protocol is None and signed_rank != self.rank:
                raise PatchError('low-rank patch requires heterogeneous protocol')
            if local.kind=='loha' and signed_rank != self.rank and protocol is None:
                raise PatchError('missing heterogeneous rank protocol')
            if local_only and signed_rank != local.rank:
                raise PatchError('local checkpoint rank differs from pinned physical rank')
            if target['dense']:
                shapes=[g.shape]
            else:
                shapes=[(d,signed_rank) for _ in range(1 if local.kind=='lora' else 2) for d in g.shape]
            parts=[]
            if selected is not None and i not in selected:
                all_parts.append(parts)
                continue  # authenticated sparse zero update, no dense zero tensors
            for j,shape in enumerate(shapes):
                key=f'p{i}.f{j}'
                expected.add(key)
                if key not in weights:raise PatchError(f'missing tensor {key}')
                t=weights[key]
                if tuple(t.shape)!=tuple(shape) or t.dtype not in (torch.float16,torch.float32,torch.bfloat16):
                    raise PatchError(f'invalid shape/dtype: {key}')
                if not torch.isfinite(t).all().item():
                    raise PatchError(f'nonfinite values: {key}')
                parts.append(t)
            all_parts.append(parts)
        if set(weights) != expected:
            raise PatchError('unexpected/missing tensors')
        return all_parts

    def load_local(self, data: bytes, expected_peer: str | None = None) -> str:
        """Resume editable local factors (do not count the checkpoint as a remote)."""
        meta, weights = decode_patch(data)
        if expected_peer is not None and meta.get('peer_id') != expected_peer:
            raise PatchError('local checkpoint sender mismatch')
        with self.lock, torch.no_grad():
            parts = self._validate(meta, weights, local_only=True)
            for g, group_parts in zip(self.groups, parts):
                for param, tensor in zip(g.overlay.local.parts, group_parts):
                    param.copy_(tensor.to(param.device, dtype=param.dtype))
            return meta['peer_id']

    @staticmethod
    def _incoming_spec(local, ps):
        return SimpleNamespace(shape=local.shape, kind=local.kind,
            rank=local.rank if local.dense else ps[0].shape[-1],
            alpha=local.alpha, dense=local.dense)

    def import_remote(self, data: bytes, expected_peer: str | None = None) -> str:
        meta, weights = decode_patch(data)
        if 'sparse_targets' in meta:
            raise PatchError('sparse additive update cannot become a remote overlay')
        if expected_peer is not None and meta.get('peer_id') != expected_peer:
            raise PatchError('sender identity mismatch')
        with self.lock:
            parts = self._validate(meta, weights)
            peer_id, seq = meta['peer_id'], meta['seq']
            if seq <= self.remote_versions.get(peer_id, -1):
                raise PatchError('replayed or stale patch')
            if peer_id not in self.remote_versions and len(self.remote_versions) >= self.max_peers:
                raise PatchError('too many remote peers')
            # Validation and allocations all complete before swapping live state.
            prepared = [FrozenDelta(self._incoming_spec(g.overlay.local, ps), ps).to(g.overlay.local.parts[0].device)
                        for g, ps in zip(self.groups, parts)]
            key = hashlib.sha256(peer_id.encode()).hexdigest()
            for g, remote in zip(self.groups, prepared):
                g.overlay.remotes[key] = remote
                g.overlay._peer_ids[peer_id] = key
            self.remote_versions[peer_id] = seq
            return peer_id

    def remove_remote(self, peer_id: str):
        with self.lock:
            for g in self.groups:
                g.overlay.remove(peer_id)
            self.remote_versions.pop(peer_id, None)

    def merge_into_base(self) -> None:
        """Merge the current ensemble into the original weights and detach adapters.

        This is irreversible in-place, may need full tensor memory, and is
        intended for exporting a standalone ordinary model after training.
        """
        with self.lock, torch.no_grad():
            for g in self.groups:
                for alias in g.aliases:
                    mod_path, _, attr = alias.rpartition('.')
                    module = self.model.get_submodule(mod_path)
                    # Beware: tied weights require merging exactly once.
                    if alias == g.canonical:
                        p = module.parametrizations[attr].original
                        delta = g.overlay.local.delta()
                        for peer_delta in g.overlay.remotes.values():
                            delta = delta + peer_delta.delta()
                        p.add_((delta / (1 + len(g.overlay.remotes))).to(p.dtype))
                    parametrize.remove_parametrizations(module, attr, leave_parametrized=False)
                    if (attr == 'weight' and
                            getattr(getattr(module, 'forward', None), '__func__', None)
                            in (_fast_linear_forward, _fast_conv1d_forward, _fast_embedding_forward)):
                        # Avoid leaving stale instance methods in exported models.
                        del module.forward


def encode_patch(meta: dict[str, Any], tensors: dict[str, torch.Tensor]) -> bytes:
    header = _canonical_json(meta)
    if len(header) > MAX_META:
        raise PatchError('oversized patch metadata')
    payload = safe_save({k: v.detach().cpu().contiguous() for k, v in tensors.items()})
    data = MAGIC + struct.pack('!I', len(header)) + header + payload
    return data


def decode_patch(data: bytes, max_bytes: int | None = MAX_PATCH) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    if ((max_bytes is not None and len(data) > max_bytes) or
            len(data) < len(MAGIC) + 4 or not data.startswith(MAGIC)):
        raise PatchError('invalid or oversized patch')
    hlen = struct.unpack('!I', data[len(MAGIC):len(MAGIC)+4])[0]
    if hlen > MAX_META or len(data) <= len(MAGIC)+4+hlen:
        raise PatchError('invalid metadata length')
    try:
        meta = json.loads(data[len(MAGIC)+4:len(MAGIC)+4+hlen])
        if not isinstance(meta, dict):
            raise PatchError('metadata must be object')
        tensors = safe_load(data[len(MAGIC)+4+hlen:])
    except (ValueError, RuntimeError, TypeError) as e:
        raise PatchError(f'patch decoding failed: {e}') from e
    return meta, tensors
