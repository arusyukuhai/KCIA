"""Memory-bounded Qwen3.5 PT loss without a full sequence x vocabulary logit tensor.

For known *text-only* Qwen3.5 CausalLM, run the HF base model with its
standard attention/cache arguments and compute the exact shifted CLM loss in
small, individually checkpointed output-head chunks. The head's full vocab
projection is recomputed during backward rather than retained for every token.

Only PT-only default-loss batches are eligible. Evaluation, SFT/PPO, custom
input maps and other architectures continue using the original model.forward.
The base, trainable factors, signed patch layout, and optimizer are untouched.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def eligible(model, args, batch, *, mixed: bool = False) -> bool:
    config = getattr(model, 'config', None)
    model_type = str(getattr(config, 'model_type', '')).lower().replace('-', '_')
    if (mixed or model_type != 'qwen3_5_text' or
            getattr(args, 'hf_task', None) != 'causal-lm' or
            getattr(args, 'loss_policy', 'auto') not in ('auto', 'provided') or
            getattr(args, 'input_map', None) not in (None, '') or
            not getattr(model, 'training', False)):
        return False
    if (not callable(getattr(model, 'model', None)) or
            not callable(getattr(model, 'lm_head', None)) or
            not isinstance(batch.get('input_ids'), torch.Tensor) or
            not isinstance(batch.get('labels'), torch.Tensor) or
            set(batch) - {'input_ids','attention_mask','labels','position_ids'}):
        return False
    # The overhead of chunk checkpointing is worthwhile for large vocabularies.
    head=getattr(model, 'lm_head')
    return int(getattr(head,'out_features',0)) >= 65536


def _chunk_size(hidden=None, vocab_size=None):
    explicit=os.environ.get('KCIA_CLM_HEAD_CHUNK_TOKENS')
    if explicit is not None:
        try:n=int(explicit)
        except (ValueError,OverflowError):n=16
        return max(1,min(64,n))
    if hidden is None:
        return 16  # preserve the legacy helper behavior
    device=hidden.device.type
    if device=='cpu':
        return 64
    if device=='cuda':
        try:free=int(torch.cuda.mem_get_info(hidden.device)[0])
        except (RuntimeError,AssertionError):return 16
    elif device=='mps':
        try:
            free=max(0,int(torch.mps.recommended_max_memory())-
                     int(torch.mps.driver_allocated_memory()))
        except (RuntimeError,AttributeError):return 16
    else:
        return 16
    # A chunk needs logits, fp32 loss inputs and backward temporaries.
    # Reserve at least 1.5 GiB for Qwen's hybrid backbone and autograd.
    # MPS's unified-memory pressure can change between chunks: stay at 16
    # unless genuinely abundant allocator headroom is observed.
    if device=='mps' and free<2560*1024**2:
        # Do not trade away the hard-won Qwen3.5 stability on small Macs.
        return 16
    remaining=free-(2048 if device=='mps' else 1536)*1024**2
    bytes_per_token=max(1,int(vocab_size or 0))*4*6
    if remaining < 32*bytes_per_token:
        return 16
    if remaining < 64*bytes_per_token:
        return 32
    return 64


def qwen35_chunked_pt_loss(model, batch, *, compute_accuracy=False):
    """Return loss-only mapping accepted by ``training_loss``.

    This matches standard shifted autoregressive CE with ignore_index=-100;
    the forward does NOT materialize [batch, context, vocab] logits.
    """
    labels=batch['labels']
    ids=batch['input_ids']
    if ids.ndim!=2 or labels.shape!=ids.shape or ids.size(1)<2:
        raise ValueError('chunked causal LM requires [batch, sequence>=2] IDs and labels')
    valid=(labels[:,1:] != -100).sum()
    if not bool(valid.item()):
        raise ValueError('chunked causal LM has no next-token labels')
    # Preserve original HF Qwen3.5 model computation, including its hybrid
    # linear attention and gradient checkpointing. The base model is invoked
    # as a MODULE so pretrained hooks and adapters remain active.
    base_kw={'input_ids':ids, 'use_cache':False, 'return_dict':True}
    for key in ('attention_mask','position_ids'):
        if key in batch:
            base_kw[key]=batch[key]
    output=model.model(**base_kw)
    hidden=output.last_hidden_state if hasattr(output,'last_hidden_state') else output[0]
    if hidden.ndim!=3 or hidden.shape[:2]!=ids.shape:
        raise ValueError('unexpected Qwen3.5 hidden-state layout')
    # The reference Gated DeltaNet path on MPS can yield nonfinite activations
    # for particular sequences even when the frozen base and adapter are finite.
    # Catch this *before* constructing a long checkpointed output-head graph.
    from .model_contract_v64 import ModelContractError
    if not bool(torch.isfinite(hidden.detach()).all().item()):
        raise ModelContractError(
            f'nonfinite Qwen3.5 base hidden states: '
            f'context={ids.shape[1]} dtype={hidden.dtype} '
            'stage=hybrid-backbone; no optimizer update')
    h=hidden[:,:-1,:].reshape(-1,hidden.size(-1))
    targets=labels[:,1:].reshape(-1).long()
    # Keep one chunk's logits alive at most, *including during backward*.
    # Non-reentrant checkpointing supports frozen bases + low-rank adapters.
    def chunk_loss(x, y):
        logits=model.lm_head(x)
        ce=F.cross_entropy(logits.float(), y, ignore_index=-100, reduction='sum')
        if not compute_accuracy:
            return ce
        with torch.no_grad():
            correct=((logits.detach().argmax(-1)==y) & (y!=-100)).sum()
        return ce,correct
    total=None
    correct_total=None
    size=_chunk_size(hidden,getattr(model.lm_head,'out_features',0))
    for start in range(0,targets.numel(),size):
        x=h[start:start+size]
        y=targets[start:start+size]
        value=checkpoint(chunk_loss,x,y,use_reentrant=False)
        if compute_accuracy:
            value,correct=value
            correct_total=correct if correct_total is None else correct_total+correct
        total=value if total is None else total+value
    result={'loss':total/valid.to(total.dtype), 'logits':None}
    if not bool(torch.isfinite(result['loss'].detach()).item()):
        raise ModelContractError(
            f'nonfinite Qwen3.5 chunked CLM head: '
            f'context={ids.shape[1]} dtype={hidden.dtype} '
            'stage=lm-head-cross-entropy; no optimizer update')
    if compute_accuracy:
        result['kcia_token_accuracy']=float((correct_total/valid).detach().cpu())
    return result
