"""Local Activation Nearest-Neighbour Alignment, adapted for causal LM tokens.

Algorithm: https://github.com/the-puzzler/ANNA (independent implementation).
No persistent hooks, network payload, optimizer state or extra model forwards.
"""
from contextlib import contextmanager
import math
import os
import torch
from torch import nn


def nearest_loss(rows, k):
    """FP32 batch standardization + L2 normalization + detached kNN.

    Squared distance via the Gram matrix avoids [tokens,k,hidden] storage.
    Both anchor and neighbour receive gradients; only selection is detached.
    """
    with torch.autocast(device_type=rows.device.type, enabled=False):
        x = rows.float()
        centered = x - x.mean(dim=0, keepdim=True)
        z = centered * (centered.square().mean(dim=0, keepdim=True) + 1e-5).rsqrt()
        z = z / z.square().sum(dim=-1, keepdim=True).clamp_min(1e-12).sqrt()
        gram = z @ z.T
        with torch.no_grad():
            # Use true Euclidean distances, including zero normalized rows.
            norms = gram.diagonal()
            distances = norms[:, None] + norms[None, :] - 2 * gram
            distances.fill_diagonal_(float('inf'))
            index = distances.topk(min(k, rows.shape[0]-1), largest=False).indices
        norms = gram.diagonal()
        return (norms[:, None] + norms[index] - 2 * gram.gather(1, index)).clamp_min(0).mean()


def _blocks(model):
    # Only recognizable transformer stacks; do not guess at arbitrary modules.
    # Prefer decoder stacks for encoder-decoder models (currently causal only).
    candidates = [(name, module) for name, module in model.named_modules()
                  if isinstance(module, nn.ModuleList) and len(module)
                  and name.rsplit('.', 1)[-1] in ('layers', 'h', 'blocks', 'block')]
    if not candidates:
        return ()
    _, stack = max(candidates, key=lambda item: ('decoder' in item[0], len(item[1]), -len(item[0])))
    return tuple(stack)


class Capture:
    def __init__(self, coefficient):
        self.coefficient = coefficient
        self.losses = []

    def add_to(self, loss):
        if not self.losses:
            return loss
        aux = torch.stack([v.to(loss.device) for v in self.losses]).mean()
        self.losses.clear()
        if not bool(torch.isfinite(aux.detach())):
            raise ValueError('nonfinite ANNA objective; refusing optimizer update')
        return loss + self.coefficient * aux


@contextmanager
def capture(model, args, batch):
    """Capture selected block residual outputs only during an objective forward.

    Hooks are removed before backward (including checkpoint recomputation).
    No-grad / reentrant inner forwards cannot contribute a detached loss.
    """
    coefficient = float(getattr(args, 'anna_weight', 0.05))
    if not math.isfinite(coefficient) or not 0 <= coefficient <= 1:
        raise ValueError('ANNA weight must be finite and in [0, 1]')
    collector = Capture(coefficient)
    if (not coefficient or getattr(args, 'no_anna', False)
            or os.environ.get('KCIA_ANNA', '1').lower() in ('0', 'off', 'false', 'no')
            or not torch.is_grad_enabled()
            or getattr(args, 'hf_task', 'causal-lm') != 'causal-lm'
            or getattr(args, '_metric_step', 0) % 4 != 0):
        yield collector
        return
    ids = batch.get('input_ids')
    mask = batch.get('attention_mask')
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ids.numel() < 3:
        yield collector
        return
    if mask is not None and (not isinstance(mask, torch.Tensor) or mask.shape != ids.shape):
        yield collector
        return
    blocks = _blocks(model)
    if not blocks:
        yield collector
        return
    count = min(4, max(1, math.ceil(len(blocks) / 4)))
    chosen = ([len(blocks)-1] if count == 1 else
              [round(i*(len(blocks)-1)/(count-1)) for i in range(count)])
    # Avoid allocating a mask-derived hidden tensor for the whole sequence.
    with torch.no_grad():
        valid = (torch.arange(ids.numel(), device=ids.device) if mask is None else
                 (mask.reshape(-1) != 0).nonzero(as_tuple=True)[0])
        n = min(128, valid.numel())
        if n >= 3:
            index = valid[torch.arange(n, device=valid.device)*valid.numel()//n]
    if n < 3:
        yield collector
        return
    handles = []
    captured = []
    retained_bytes = 0
    def hook_for(k):
        def hook(_module, _inputs, output):
            nonlocal retained_bytes
            hidden = output[0] if isinstance(output, (tuple, list)) and output else output
            if (not torch.is_grad_enabled() or not isinstance(hidden, torch.Tensor)
                    or not hidden.requires_grad or not hidden.is_floating_point()
                    or hidden.ndim != 3 or hidden.shape[:2] != ids.shape):
                return
            # No tensor operations inside a checkpointed block: the hook
            # is not present during recomputation. Compute the loss outside.
            size = hidden.numel() * hidden.element_size()
            if retained_bytes + size > 64 * 1024**2:
                return
            retained_bytes += size
            captured.append((hidden, k))
        return hook
    try:
        for layer in chosen:
            k = round(32 * (4 / 32)**(layer / max(1, len(blocks)-1)))
            handles.append(blocks[layer].register_forward_hook(hook_for(k)))
        yield collector
    finally:
        for handle in handles:
            handle.remove()
    # Outside checkpointed forwards; retain only the selected rows in the
    # auxiliary graph. Full selected block outputs live until this point.
    for hidden, k in captured:
        flat = index.to(hidden.device)
        rows = hidden[flat // ids.shape[1], flat % ids.shape[1]]
        collector.losses.append(nearest_loss(rows, min(k, n-1)))
    captured.clear()
    if collector.losses and not getattr(args, '_anna_announced', False):
        print(f'KCIA ANNA active: weight={coefficient:g} cadence=4 '
              f'layers={len(collector.losses)} sampled_tokens={n}', flush=True)
        args._anna_announced = True
