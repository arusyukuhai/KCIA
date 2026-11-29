"""Local fresh-group GRPO (no reference model, beta=0). No extra model or critic.
Called only inside the Actor lock. All group rollouts use the same policy;
backpropagate one completion at a time to bound activation memory.
"""
from __future__ import annotations
import torch
from torch.nn import functional as F
from .mixed_errors_v110 import MixedLearningError
from .mixed_kernels_v110 import _tokens, _logits, _cached_step_logits, effective_context_length


def active(args):
    return getattr(args, 'rl_algorithm', 'ppo') == 'grpo'


def group_advantages(rewards):
    r = torch.as_tensor(rewards, dtype=torch.float32)
    if r.ndim != 1 or r.numel() < 2 or not torch.isfinite(r).all():
        raise MixedLearningError('GRPO requires at least two finite rewards')
    return (r - r.mean()) / (r.std(unbiased=False) + 1e-6)


def clipped_loss(logp, old_logp, advantage, clip):
    diff = logp - old_logp
    if not bool(torch.isfinite(diff).all()) or bool((diff.detach().abs() > 20).any()):
        raise MixedLearningError('GRPO policy ratio invalid; discard group')
    ratio = diff.exp()
    return -torch.minimum(ratio * advantage, ratio.clamp(1-clip, 1+clip) * advantage).mean()


def reference_reward(tokenizer, tokens, reference, mode, *, reference_cache=None):
    # Compare decoded visible text for exact answers; ignore terminal tokens.
    text = tokenizer.decode(tokens, skip_special_tokens=True).strip()
    if mode == 'exact':
        return float(text == reference.strip())
    if not text:
        return 0.0
    actual = _tokens(tokenizer, text)
    if reference_cache is None:
        expected = _tokens(tokenizer, reference.strip())
    else:
        if not reference_cache:
            reference_cache.extend(_tokens(tokenizer, reference.strip()))
        expected = reference_cache
    return sum(a == b for a,b in zip(actual, expected)) / max(len(actual),len(expected))


def backward_group(mixer, model, device, scale):
    args, tok = mixer.args, mixer.tok
    row = mixer.ppo.next()
    if not isinstance(row.get('prompt'),str) or not isinstance(row.get('reference'),str) or not row['reference'].strip():
        raise MixedLearningError('GRPO needs prompt and nonblank reference text')
    prompt = _tokens(tok, row['prompt'])
    cap = effective_context_length(args,tok,model)
    budget = min(int(args.ppo_max_tokens), max(1,cap//2))
    prompt = prompt[-(cap-budget):]
    stop_ids = set()
    from .eval_chat import eos_ids
    stop_ids.update(eos_ids(tok,model,chat=False))
    modes = [(m,m.training) for m in model.modules()]
    group = []
    try:
        model.eval()
        with torch.no_grad():
            prompt_tensor = torch.tensor(prompt, dtype=torch.long, device=device)
            from .mps_acceleration_v108 import sample_next
            from .grpo_prefill import SharedPrefill, enabled
            group_size = int(getattr(args, 'grpo_group_size', 4))
            shared = SharedPrefill(model, prompt_tensor.unsqueeze(0), args, budget) if enabled() else None
            reference_cache = []
            for answer_index in range(group_size):
                ids = torch.empty((1, len(prompt)+budget), dtype=torch.long, device=device)
                ids[0,:len(prompt)] = prompt_tensor
                used = len(prompt)
                old = torch.empty(budget, dtype=torch.float32, device=device)
                completion = []
                cache = None if shared is not None else {'active': None, 'past': None}
                for step in range(budget):
                    if step == 0 and shared is not None:
                        lp = shared.logp
                    else:
                        if cache is None:
                            cache = shared.branch(last=answer_index == group_size - 1)
                        logits = _cached_step_logits(model,ids[:,:used],args,cache)
                        lp = F.log_softmax(logits[:,0],dim=-1)
                        del logits
                    sample,_ = sample_next(lp,backend=device)
                    token = int(sample.item())
                    completion.append(token)
                    old[step] = lp[0,token]
                    # Keep only the selected scalar in the preallocated buffer.
                    del lp, sample
                    ids[0,used] = token
                    used += 1
                    if token in stop_ids: break
                # Only bounded token IDs and scalar probabilities survive each rollout.
                group.append((ids[:,:used],old[:len(completion)],completion,reference_reward(tok,completion,row['reference'],args.ppo_reward,reference_cache=reference_cache)))
                del cache
            del shared  # Never retain a prefix cache during differentiable forwards.
        rewards = [item[3] for item in group]
        advantages = group_advantages(rewards)
        total = 0.0
        # Equal reward groups have no relative signal; don't manufacture one.
        if bool(advantages.abs().any()):
            for (ids,old,completion,_),adv in zip(group,advantages.tolist()):
                if adv == 0: continue
                n = len(completion)
                from .anna import capture
                with capture(model,args,{'input_ids':ids}) as anna:
                    logits = _logits(model,ids,args,start=len(prompt)-1,length=n)
                chosen = F.log_softmax(logits,dim=-1).gather(-1,ids[:,len(prompt):].unsqueeze(-1)).reshape(-1)
                loss = clipped_loss(chosen,old,adv,float(args.ppo_clip))
                loss = anna.add_to(loss)
                if not bool(torch.isfinite(loss.detach())):
                    raise MixedLearningError('nonfinite GRPO loss')
                (loss * float(scale) / len(group)).backward()
                total += float(loss.detach()) / len(group)
                del logits, chosen, loss
        mixer.counts['ppo'] += 1  # historical telemetry RL slot
        mixer._zero_reward_streak = getattr(mixer, '_zero_reward_streak', 0) + 1 if not any(rewards) else 0
        mixer._grpo_flat_streak = getattr(mixer, '_grpo_flat_streak', 0) + 1 if not bool(advantages.abs().any()) else 0
        if mixer._grpo_flat_streak in (10, 50, 100):
            print(f'KCIA GRPO WARNING: {mixer._grpo_flat_streak} consecutive equal-reward groups; no relative learning signal. Check reward/data and generation length.', flush=True)
        metrics = {'algorithm':'grpo','reward':sum(rewards)/len(rewards),
                   'reward_std':float(torch.tensor(rewards).std(unbiased=False)),
                   'group_size':len(group),'rollouts':len(group),'zero_reward_streak':mixer._zero_reward_streak,'flat_reward_streak':mixer._grpo_flat_streak,'actor_loss':total}
        print('KCIA GRPO group=%d reward=%.5g std=%.5g' % (len(group),metrics['reward'],metrics['reward_std']),flush=True)
        return total,metrics
    finally:
        for module,training in modes: module.training=training
