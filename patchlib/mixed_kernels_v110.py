"""Pure/low-state tokenizer, causal-logit and PPO/SFT math helpers.

No dataset/network ownership, optimizer commits or signed protocol mutations.
"""
from __future__ import annotations
import inspect
import math
import torch
from torch import nn
from torch.nn import functional as F
from .mixed_errors_v110 import MixedLearningError
from .model_contract_v64 import invoke_model, _loss_or_logits


def _normalize_advantages(advantages, mode):
    """RMS scaling preserves the sign of a single short rollout's return.

    Zero-centering just 1-8 tokens from ONE trajectory can erase a genuine
    positive policy gradient. Legacy is kept for signed-room compatibility.
    """
    if mode == 'legacy':
        if advantages.numel() > 1 and advantages.std(unbiased=False) > 1e-6:
            advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-6)
    elif mode == 'rms':
        advantages = advantages / advantages.square().mean().sqrt().clamp_min(1e-5)
    elif mode != 'none':
        raise MixedLearningError('unsupported advantage normalization mode')
    return advantages.clamp(-10, 10)


def clip_actor_grads(adapter, args):
    """Opt-in global clipping AFTER PT+SFT+PPO gradient accumulation.

    Shared actor weights are updated only when all contributing objectives are
    accumulated, so clipping each loss separately would alter the mixture.
    """
    bound=float(getattr(args,'mixed_actor_grad_norm',0.))
    if bound==0:
        return None
    if not math.isfinite(bound) or not 0 < bound <= 100:
        raise MixedLearningError('mixed_actor_grad_norm must be finite and in (0,100]')
    return torch.nn.utils.clip_grad_norm_(list(adapter.trainable_parameters()),bound,error_if_nonfinite=True)


def _response_mean_logp(logits, ids, prompt_len):
    """Length-normalized log-probability of response tokens only (SimPO)."""
    if logits is None or not isinstance(logits, torch.Tensor) or logits.ndim != 3 or logits.shape[:2] != ids.shape:
        raise MixedLearningError('SFT preference training requires causal logits [1, seq, vocab]')
    if prompt_len < 1 or prompt_len >= ids.shape[1]:
        raise MixedLearningError('preference completion is empty')
    scores = F.log_softmax(logits[:, prompt_len-1:-1, :].float(), dim=-1)
    targets = ids[:, prompt_len:].unsqueeze(-1)
    return scores.gather(-1, targets).squeeze(-1).mean()


def _tokens(tokenizer, text):
    if not isinstance(text,str) or not text or len(text)>16384:
        raise MixedLearningError('prompt/response/reference must be nonempty UTF-8 text <=16Ki chars')
    # Transformers warns on encoding texts longer than tokenizer.model_max_length
    # *before* KCIA can split them into safe causal windows. Encoding the
    # complete response is intentional; only model forwards are context bound.
    try:
        ids=tokenizer.encode(text, add_special_tokens=False, verbose=False)
    except TypeError as exc:
        if 'verbose' not in str(exc):
            raise
        ids=tokenizer.encode(text, add_special_tokens=False)
    if not ids or not all(isinstance(i,int) and i>=0 for i in ids):
        raise MixedLearningError('tokenizer returned no valid token IDs')
    return list(ids)


def _logits(model, ids, args, *, start=None, length=None):
    seq=ids.shape[1]
    if start is not None and (not isinstance(start,int) or start<0 or
            not isinstance(length,int) or length<1 or start+length>seq):
        raise MixedLearningError('invalid PPO logits selection')
    batch={'input_ids':ids,'attention_mask':torch.ones_like(ids)}
    # Explicit HF suffix-logit ABI: keep the suffix beginning at the first
    # supervised position, including any trailing positions the API requires.
    # Preserve the full input/context and use the original path for custom maps.
    keep=seq
    if start is not None and not getattr(args,'input_map',None):
        from .live_eval_cache import last_logit_options
        options=last_logit_options(model,'causal-lm')
        if options:
            keep=seq-start
            batch.update({name:keep for name in options})
        try:
            params=inspect.signature(model.forward).parameters
        except (TypeError,ValueError):
            params={}
        if 'use_cache' in params:
            batch['use_cache']=False
    outputs=invoke_model(model,batch,input_map=getattr(args,'input_map',None))
    _,logits=_loss_or_logits(outputs)
    if (not isinstance(logits,torch.Tensor) or logits.ndim!=3 or
            logits.shape[0]!=ids.shape[0] or logits.shape[1] not in (seq,keep)):
        raise MixedLearningError('PPO requires causal logits [batch, tokens, vocab]')
    if start is not None:
        offset=start-(seq-logits.shape[1])
        logits=logits[:,offset:offset+length,:]
    if not torch.isfinite(logits).all():
        raise MixedLearningError('nonfinite PPO logits')
    return logits.float()


def _rollout_logits(model, ids, args):
    """Request one vocabulary row when the model explicitly supports it."""
    if not getattr(args, 'input_map', ''):
        from .live_eval_cache import last_logit_options
        options = last_logit_options(model, 'causal-lm')
        try:
            params = inspect.signature(model.forward).parameters
        except (TypeError, ValueError):
            params = {}
        if options or 'use_cache' in params:
            if 'use_cache' in params:
                options['use_cache'] = False
            _, logits = _loss_or_logits(model(input_ids=ids, attention_mask=torch.ones_like(ids), **options))
            if not isinstance(logits, torch.Tensor) or logits.ndim != 3 or logits.shape[0] != 1 or logits.shape[1] not in (1, ids.shape[1]):
                raise MixedLearningError('invalid last-token rollout logits')
            last = logits[:, -1:, :]
            if not bool(torch.isfinite(last).all()):
                raise MixedLearningError('nonfinite rollout logits')
            return last.float()
    return _logits(model, ids, args, start=ids.shape[1]-1, length=1)


def _cached_step_logits(model, ids, args, cache_state):
    """Request-local cache; recover allocation/ABI errors by recomputing prefix.

    No sampled token or old log probability is discarded on cache fallback.
    Never hide unrelated errors or change the differentiable actor forward.
    """
    from .live_eval_cache import (last_logit_options, estimate_cache_bytes,
        available_memory_bytes, recoverable_cache_error, release_allocator_cache)
    if cache_state['active'] is False:
        return _rollout_logits(model, ids, args)
    if cache_state['active'] is None:
        try:
            params=inspect.signature(model.forward).parameters
        except (ValueError,TypeError):
            params={}
        if (getattr(args,'ppo_kv_cache','auto')=='off' or getattr(args,'input_map','') or
                not {'past_key_values','use_cache'}.issubset(params)):
            cache_state['active']=False
            return _rollout_logits(model, ids, args)
        generation_config=getattr(model,'generation_config',None)
        if (getattr(generation_config,'cache_implementation',None) not in (None,'dynamic') or
                getattr(generation_config,'cache_config',None) is not None):
            cache_state['active']=False
            return _rollout_logits(model,ids,args)
        config = getattr(model, 'config', None)
        if config is not None:
            estimate = estimate_cache_bytes(config, ids.shape[1], int(getattr(args, 'ppo_max_tokens', 128)))
            available = available_memory_bytes(ids.device)
            if estimate is None or available is None or estimate > min(available // 4, max(0, available - 256 * 1024**2)):
                cache_state['active']=False
                return _rollout_logits(model, ids, args)
    elif ids.shape[1] != cache_state.get('last_len', -1)+1:
        raise MixedLearningError('PPO KV cache prefix length changed unexpectedly')
    try:
        return _rollout_cached_forward(model, ids, cache_state, last_logit_options(model, 'causal-lm'))
    except Exception as exc:
        if not recoverable_cache_error(exc):
            raise
    # The exception frame (and any partially allocated cache) is gone here.
    cache_state.clear()
    cache_state.update(active=False, past=None)
    release_allocator_cache(ids.device)
    return _rollout_logits(model, ids, args)


def _rollout_cached_forward(model, ids, cache_state, options):
    if cache_state['active'] is None:
        data={'input_ids':ids,'attention_mask':torch.ones_like(ids),'use_cache':True}
    else:
        data={'input_ids':ids[:,-1:], 'attention_mask':torch.ones_like(ids),
              'past_key_values':cache_state['past'], 'use_cache':True}
    result=model(**data, **options)
    _,logits=_loss_or_logits(result)
    allowed = (1, data['input_ids'].shape[1]) if options else (data['input_ids'].shape[1],)
    if (not isinstance(logits,torch.Tensor) or logits.ndim!=3 or
            logits.shape[0]!=1 or logits.shape[-1]<2 or logits.shape[1] not in allowed):
        raise MixedLearningError('PPO cached actor returned invalid logits')
    past=(result.get('past_key_values') if isinstance(result,dict)
          else getattr(result,'past_key_values',None))
    if past is None:
        if cache_state['active']:
            raise RuntimeError('PPO actor stopped returning past_key_values')
        cache_state['active']=False
    else:
        cache_state['active']=True
        cache_state['past']=past
        cache_state['last_len']=ids.shape[1]
    last=logits[:,-1:,:]
    if not bool(torch.isfinite(last).all()):
        raise MixedLearningError('nonfinite PPO generation logits')
    return last.float()


def _features(logits, *, offset, logp=None, entropy=None):
    """Small bounded, detached critic features: no unbounded vocab-size head."""
    detached=logits.detach().float()
    logp=F.log_softmax(detached,dim=-1) if logp is None else logp.detach()
    if entropy is None:
        entropy=-(logp.exp()*logp).sum(-1)
    else:
        entropy=entropy.detach()
    top2=detached.topk(k=min(2,detached.shape[-1]),dim=-1).values
    margin=(top2[...,0]-top2[...,-1]).clamp(0,30)
    normalized=-(logp.max(-1).values).clamp(0,30)
    steps=torch.arange(offset,offset+detached.size(1),device=detached.device,dtype=torch.float32)
    progress=(steps/512).clamp(0,1).unsqueeze(0).expand_as(entropy)
    return torch.stack((entropy.clamp(0,30)/30,margin/30,normalized/30,progress),dim=-1)


class LocalValueHead(nn.Module):
    def __init__(self, kind='mlp', hidden=32):
        super().__init__()
        if kind not in ('mlp','linear') or type(hidden) is not int or not 8 <= hidden <= 512:
            raise MixedLearningError('Critic architecture must be mlp/linear with 8..512 hidden units')
        self.net=(nn.Sequential(nn.Linear(4,hidden),nn.Tanh(),nn.Linear(hidden,1))
                  if kind=='mlp' else nn.Sequential(nn.Linear(4,1)))
    def forward(self,x):
        return self.net(x).squeeze(-1)


def effective_context_length(args, tokenizer, model):
    """Keep mixed-objective token windows within the real model context.

    HF tokenizers may expose a practically infinite sentinel when the limit is
    unknown. Never treat that sentinel as a model context constraint.
    """
    requested=int(getattr(args, 'max_length', 1024))
    limits=[requested]
    token_limit=getattr(tokenizer, 'model_max_length', None)
    if type(token_limit) is int and 2 <= token_limit <= 1_000_000:
        limits.append(token_limit)
    candidates=(model, getattr(model, 'base_model', None), getattr(model, 'model', None))
    for candidate in candidates:
        if candidate is None:
            continue
        config=getattr(candidate, 'config', None)
        if config is None:
            continue
        for key in ('max_position_embeddings', 'n_positions', 'n_ctx'):
            limit=getattr(config,key,None)
            if type(limit) is int and 2 <= limit <= 1_000_000:
                limits.append(limit)
    effective=min(limits)
    if effective < 8:
        raise MixedLearningError('SFT/PPO model context is shorter than 8 tokens')
    return effective


def _sft_window(prompt, response, offset, max_tokens):
    """Return (context, newly supervised tokens, next offset).

    An output token is never dropped or supervised twice. Context is allowed
    to overlap; only the new response suffix contributes to masked causal CE.
    Reserve a prefix token because causal LM predicts token t from token t-1.
    """
    if not 0 <= offset < len(response):
        raise MixedLearningError('invalid SFT response cursor')
    if offset==0 and len(prompt)+len(response)<=max_tokens:
        context=prompt
        chunk=response
    elif offset==0 and len(response)<max_tokens:
        context=prompt[-(max_tokens-len(response)):]
        chunk=response
    else:
        context_len=min(max_tokens-1,max(1,min(256,max_tokens//4)))
        # Build only the bounded causal prefix, even for multi-thousand-token
        # prompts and completions.
        if offset>=context_len:
            context=response[offset-context_len:offset]
        else:
            context=(prompt[-(context_len-offset):]+response[:offset])[-context_len:]
        chunk=response[offset:offset+max_tokens-len(context)]
    if not context or not chunk or len(context)+len(chunk)>max_tokens:
        raise MixedLearningError('SFT window construction failed to preserve supervision')
    return context,chunk,offset+len(chunk)



def move_optimizer_moments_to_device(optimizer):
    """Restore the two AdamW moment tensors to each parameter's device.

    A CPU checkpoint can resume on MPS/CUDA; the optimizer owns its moments,
    never the signed actor protocol. Do not move unrelated state fields.
    """
    for parameter, state in optimizer.state.items():
        for key in ('exp_avg', 'exp_avg_sq'):
            if key in state:
                state[key] = state[key].to(parameter.device)
