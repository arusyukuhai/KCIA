"""Local *training* metrics for KCIA PT/SFT/PPO. Not validation scores.

Nothing here changes model weights, the signed learning protocol, or the
optimizer. This module deliberately does not infer an accuracy for an HF
reward scorer, because scores without ground-truth targets are not accuracy.
"""
from __future__ import annotations

import math


def token_top1(logits, labels, *, causal: bool = True):
    """Masked top-1 over supervised positions; return None when undefined.

    Causal LM: compare positions t logits to labels at t+1 (ignoring -100).
    Sequence classification: compare logits argmax to class labels.
    Never compute token top-1 on regression / incompatible output heads.
    """
    import torch

    if not isinstance(logits, torch.Tensor) or not isinstance(labels, torch.Tensor):
        return None
    with torch.no_grad():
        if causal:
            if not (logits.ndim == 3 and labels.ndim == 2 and
                    logits.shape[:2] == labels.shape and logits.shape[1] > 1):
                return None
            predicted = logits[:, :-1, :].argmax(-1)
            truth = labels[:, 1:]
        else:
            if not (logits.ndim == 2 and labels.ndim == 1 and
                    logits.shape[0] == labels.shape[0]):
                return None
            predicted, truth = logits.argmax(-1), labels
        valid = truth != -100
        total = int(valid.sum().item())
        if total == 0:
            return None
        ratio = float(((predicted == truth) & valid).sum().item()) / total
        return ratio if math.isfinite(ratio) else None


def reference_token_match(tokens, reference):
    """Positional overlap/max(lengths), not validation or semantic accuracy.

    A rollout with a learned HF reward model has no reference and therefore
    no meaningful reference-match score. Different lengths count as errors.
    """
    if reference is None:
        return None
    length = max(len(tokens), len(reference))
    if length == 0:
        return None
    return sum(int(a == b) for a, b in zip(tokens, reference)) / length


def finite_metric(value, *, minimum=None, maximum=None):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    if minimum is not None and number < minimum:
        return None
    if maximum is not None and number > maximum:
        return None
    return number


OBJECTIVE_LOSSES = ('pt_loss','sft_loss','ppo_actor_loss','grpo_actor_loss')
OBJECTIVE_NAMES = ('pt','sft','ppo','grpo')
OBJECTIVE_FIELDS = (*OBJECTIVE_LOSSES, *(name+'_batches' for name in OBJECTIVE_NAMES),
                    *(name+'_configured' for name in OBJECTIVE_NAMES), 'grpo_flat_reward_streak')

def note_objectives(args, observed):
    """Record completed local objective computations, not optimizer commits.

    Replayed microbatches count as computations; GRPO flat groups count even
    when no relative gradient is available. Publish a fresh snapshot atomically.
    """
    prior = getattr(args, '_objective_observations', {})
    next_sample = dict(prior)
    for name, key in zip(OBJECTIVE_NAMES, OBJECTIVE_LOSSES):
        if key in observed:
            value = finite_metric(observed[key])
            if value is not None:
                next_sample[key] = value
                next_sample[name+'_batches'] = prior.get(name+'_batches', 0) + 1
    args._objective_observations = next_sample

def objective_snapshot(args):
    """Configuration derives from effective Trainer arguments, never room defaults."""
    from .hf_mixed_datasets_v68 import source_selected
    sft = source_selected(args, 'sft') and float(getattr(args,'sft_weight',0.)) > 0
    rl = source_selected(args, 'ppo') and float(getattr(args,'ppo_weight',0.)) > 0
    grpo = rl and getattr(args,'rl_algorithm','ppo') == 'grpo'
    configured = (float(getattr(args,'pt_weight',1.)) > 0, sft, rl and not grpo, grpo)
    prior = getattr(args,'_objective_observations',{})
    result = {}
    for name, key, active in zip(OBJECTIVE_NAMES, OBJECTIVE_LOSSES, configured):
        result[name+'_configured'] = int(active)
        result[name+'_batches'] = prior.get(name+'_batches',0) if active else 0
        result[key] = prior.get(key) if active else None
    if grpo:
        result['grpo_flat_reward_streak'] = (getattr(args,'_v65_ppo_metrics',None) or {}).get('flat_reward_streak')
    return result
