"""MPS microbatch OOM recovery for PT-only training.

Never advance an optimizer with a partially failed backward.  When an MPS
allocation fails, clear only UNCOMMITTED gradients and replay all of the
pending CPU microbatches at a shorter token context.  Neither signed journal
entries nor immutable model weights are touched here.

Mixed PPO/SFT has step-local side effects and is intentionally NOT replayed.
"""
from __future__ import annotations

import gc

_MIB = 1024**2


def is_mps_oom(exc: BaseException) -> bool:
    message = str(exc).lower()
    return isinstance(exc, RuntimeError) and ('mps' in message and 'out of memory' in message)


def is_qwen35_nonfinite(exc: BaseException, model, args) -> bool:
    """Retry only nonfinite numeric faults from Qwen3.5 PT, never arbitrary input errors."""
    from .model_contract_v64 import ModelContractError
    from .mixed_policy_v110 import enabled as mixed_enabled
    return (isinstance(exc, ModelContractError)
            and 'nonfinite' in str(exc).lower()
            and str(getattr(getattr(model, 'config', None), 'model_type', '')).lower() == 'qwen3_5_text'
            and str(getattr(args, 'hf_task', '')) == 'causal-lm'
            and not mixed_enabled(args))


def cap_text_batch(batch, length: int, task: str):
    """Truncate only text sequence axes; never modify masks or labels in-place."""
    if task not in ('causal-lm', 'masked-lm', 'seq2seq-lm', 'sequence-classification'):
        return batch
    try:
        import torch
    except ImportError:
        return batch
    fields = frozenset(('input_ids', 'attention_mask', 'token_type_ids',
                        'position_ids', 'labels', 'decoder_input_ids',
                        'decoder_attention_mask'))
    return {key: (value[..., :length].contiguous()
                  if key in fields and isinstance(value, torch.Tensor)
                  and value.ndim == 2 and value.shape[-1] > length else value)
            for key, value in batch.items()}


class MpsPTGradientReplay:
    """Bounded replay of a single, uncommitted gradient accumulation window."""

    def __init__(self, args, *, device='cpu'):
        self.args = args
        from .mixed_policy_v110 import enabled as mixed_enabled
        # CLI weight defaults are nonzero even when no SFT/PPO source is
        # configured. Determine MIXED mode from actual sources, not weights.
        self.enabled = str(device).startswith('mps') and not mixed_enabled(args)
        self.history = []
        self.optimizer_id = None
        self.recoveries = 0
        self.last_failure_kind = None
        # Most recent context that completed a full forward+backward on this
        # loaded actor. Keep this through gradient-window resets, so a
        # transient Epoch shadow OOM cannot permanently ratchet a working
        # Qwen room down to 16 tokens and induce numerical instability.
        self.last_good_context = None

    def reset(self):
        self.history.clear()
        self.optimizer_id = None  # do not retain retired optimizer/moments

    def ensure_optimizer(self, optimizer):
        if self.optimizer_id is not optimizer:
            self.reset()
            self.optimizer_id = optimizer

    def record(self, batch):
        # Dataset batches are created on CPU; dict copies avoid retaining GPU
        # computational graphs or references to a mutable iterator buffer.
        if len(self.history) >= int(self.args.grad_accum):
            raise RuntimeError('MPS replay exceeded one gradient accumulation window')
        self.history.append(dict(batch))

    async def step(self, make_step, *, model, adapter, optimizer, run_step):
        """make_step(callback) fetches one batch and runs one training step."""
        self.last_failure_kind = None
        self.ensure_optimizer(optimizer)
        if not self.enabled:
            self.reset()
            return await make_step(None)
        previous_count = len(self.history)
        try:
            loss = await make_step(self.record)
            self.last_good_context = int(self.args.max_length)
            return loss
        except (RuntimeError, ValueError) as exc:
            numeric=is_qwen35_nonfinite(exc,model,self.args)
            if not (is_mps_oom(exc) or numeric) or len(self.history) != previous_count + 1:
                # Never retry unrelated errors or failures before recording
                # the current microbatch: replaying only the previous window
                # would falsely count a new successful backward.
                raise
            # IMPORTANT: never pass the exception into recovery. Its traceback
            # retains the failed model.forward's frames and MPS tensors. A live
            # traceback defeats empty_cache() and poisons every retry, even for
            # a 2-KiB allocation. Exiting except also clears sys.exception().
            failure_message = str(exc)[:1024]
            failure_kind = 'nonfinite' if numeric else 'oom'
            self.last_failure_kind = failure_kind
            if numeric:
                print('KCIA QWEN NONFINITE DETECTED '
                      f'reason={failure_message.replace(chr(10), " ")} '
                      f'replay_microbatches={len(self.history)} '
                      'signed_events=unchanged',flush=True)
        return await self._recover(failure_message, model, adapter, optimizer,
                                   run_step, failure_kind=failure_kind)

    async def _recover(self, first_failure, model, adapter, optimizer, run_step, *, failure_kind='oom'):
        from .mps_runtime_v91 import model_task
        from .local_training_v110 import torch
        # Ensure failed forward graphs/async worker tasks have no live traceback.
        # This is also required before the FIRST smaller-context replay.
        # Do not restore previously accumulated GPU grads: replay their CPU
        # inputs from the start of this optimizer accumulation window instead.
        # This works only for PT-only training, without per-step Critic updates.
        current = min(int(getattr(self.args, 'max_length', 128)),
                      max((int(batch['input_ids'].shape[-1])
                           for batch in self.history if 'input_ids' in batch), default=0))
        from .mps_capacity_hold_v15049 import MpsOOMExhausted, MpsNumericExhausted
        minimum = 16

        def clear_uncommitted():
            with adapter.lock:
                optimizer.zero_grad(set_to_none=True)
            # Exhausted paths also enter a headroom-based hold. Release the
            # allocator cache before polling it, not only before retries.
            gc.collect()
            if hasattr(torch.mps, 'empty_cache'):
                try:
                    torch.mps.empty_cache()
                except RuntimeError as exc:
                    if not is_mps_oom(exc):
                        raise

        if current <= minimum:
            await model_task(clear_uncommitted, device='mps', model=model)
            cls = MpsOOMExhausted if failure_kind == 'oom' else MpsNumericExhausted
            raise cls(f'{failure_kind} with a <=16-token batch; cannot safely '
                      'reduce context further. Try CPU or a smaller model. '
                      f'First error: {first_failure}') from None
        for attempt in range(1, 6):
            next_length = max(minimum, (current * 3) // 4)
            if next_length >= current:
                break
            # First clean partial backward gradients on the dedicated MPS
            # worker. Never commit the failed step, and never touch journal.
            def clean_failed_step():
                clear_uncommitted()
                # Report active allocations AFTER GC. A GPU still near its
                # high watermark here is insufficient headroom, not a failure
                # of text truncation. Values are observations, not estimates.
                try:
                    if torch.backends.mps.is_available():
                        allocated=torch.mps.current_allocated_memory() / _MIB
                        driver=torch.mps.driver_allocated_memory() / _MIB
                        print('KCIA MPS OOM POST-CLEAN '
                              f'allocated_mib={allocated:.0f} '
                              f'driver_mib={driver:.0f}',flush=True)
                except (RuntimeError, AttributeError):
                    pass
            await model_task(clean_failed_step, device='mps', model=model)
            self.args.max_length = min(int(self.args.max_length), next_length)
            if failure_kind == 'nonfinite':
                print(f'KCIA QWEN NONFINITE REPLAY attempt={attempt} '
                      f'context_tokens={current}->{next_length} '
                      f'replay_microbatches={len(self.history)} '
                      'uncommitted_gradients=recomputed signed_events=unchanged',flush=True)
            else:
                print(f'KCIA MPS OOM RECOVERY attempt={attempt} '
                  f'replay_microbatches={len(self.history)} '
                  f'context_tokens={current}->{next_length} '
                  'uncommitted_gradients=recomputed signed_events=unchanged',flush=True)
            try:
                loss = None
                for batch in self.history:
                    limited = cap_text_batch(batch, next_length,
                                             str(getattr(self.args, 'hf_task', 'causal-lm')))
                    loss = await model_task(run_step, model, adapter, optimizer,
                                            limited, self.args, device='mps', model=model)
                # The replay just ran with a shortened microbatch; report
                # THAT length, not the pre-OOM prefetched batch's dimensions.
                last=cap_text_batch(self.history[-1], next_length,
                                    str(getattr(self.args,'hf_task','causal-lm')))
                ids=last.get('input_ids')
                if ids is not None and getattr(ids,'ndim',0)==2:
                    self.args._kcia_last_batch_tokens=int(ids.shape[-1])
                    mask=last.get('attention_mask')
                    self.args._kcia_last_valid_tokens=(int(mask.sum().item())
                        if mask is not None and getattr(mask,'shape',None)==ids.shape
                        else None)
                self.recoveries += 1
                self.last_good_context = next_length
                print(f'KCIA {"QWEN NONFINITE" if failure_kind=="nonfinite" else "MPS OOM"} RECOVERED context_tokens={next_length} '
                      f'completed_microbatches={len(self.history)}',flush=True)
                return loss
            except (RuntimeError, ValueError) as exc:
                if not (is_mps_oom(exc) or is_qwen35_nonfinite(exc,model,self.args)):
                    raise
                # Do not keep the failed forward's traceback/GPU graph alive.
                failure_kind=('nonfinite' if is_qwen35_nonfinite(exc,model,self.args)
                              else 'oom')
                if failure_kind=='nonfinite':
                    self.last_failure_kind='nonfinite'
                current = next_length
                if current <= minimum:
                    break
        # Prevent another accidental optimizer.step() with corrupted partial
        # gradients even if the caller catches this fatal error.
        await model_task(clear_uncommitted,device='mps',model=model)
        label=('nonfinite Qwen3.5 PT loss/gradients' if failure_kind=='nonfinite'
               else 'MPS OOM')
        cls = MpsOOMExhausted if failure_kind == 'oom' else MpsNumericExhausted
        raise cls(f'{label} persists even after PT microbatch replay '
                  'at reduced context. No signed update was emitted; '
                  'use a smaller model, CPU, or free unified memory. '
                  f'First error: {first_failure}') from None

    def recover_context_after_transient_oom(self, *, headroom_mib, minimum_headroom_mib=1024):
        """Restore a PROVEN prior Qwen context when measured Metal space returns.

        Never exceed the max context previously used for a successful full
        forward/backward, and never restore solely on a wall-clock timer.
        Persisting the 16-token fallback indefinitely makes Qwen numerical
        failures far more likely even after the competing model is released.
        """
        previous = self.last_good_context
        if (not self.enabled or previous is None or
                headroom_mib is None or headroom_mib < minimum_headroom_mib or
                type(previous) is not int or previous < 2):
            return None
        old=int(self.args.max_length)
        if previous <= old:
            return None
        self.args.max_length=previous
        return old,previous
