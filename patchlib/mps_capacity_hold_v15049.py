"""Explicit, nonfatal MPS capacity hold after an exhausted PT replay.

This cannot manufacture GPU memory. It prevents terminating the networking
process or accidentally stepping AdamW with an incomplete accumulation window.
It also makes lack of hardware headroom visible instead of retrying endlessly.
"""
from __future__ import annotations

import os
import time

_MIB = 1024 ** 2


class MpsOOMExhausted(RuntimeError):
    """Only an *exhausted* MPS PT OOM, never an arbitrary RuntimeError."""

class MpsNumericExhausted(RuntimeError):
    """A Qwen PT nonfinite gradient/loss persisted at minimum safe context.

    Unlike OOM, more Metal headroom alone cannot fix bad model numerics.
    Only PT replay raises this; schema and arbitrary training errors remain fatal.
    """


class MpsNumericsHold:
    """Bounded retry of NEXT data batch after corrupt window is discarded.

    A failed microbatch is never signed, and a different source sample is
    used on the next attempt. Persistent instability backs off rather than
    creating a noisy forever-loop. A good committed optimizer window resets
    the consecutive failure count.
    """
    def __init__(self, *, cooldown=30., maximum=1800.):
        self.cooldown=max(1.,float(cooldown))
        self.maximum=max(self.cooldown,float(maximum))
        self.active=False
        self.failures=0
        self.next_check=0.
        self.last_report=0.

    def enter(self, *, now=None):
        now=time.monotonic() if now is None else float(now)
        self.failures+=1
        self.active=True
        self.next_check=now+min(self.maximum,self.cooldown*2**min(self.failures-1,10))
        self.last_report=now

    def ready(self, *, now=None):
        if not self.active:return True
        now=time.monotonic() if now is None else float(now)
        if now<self.next_check:return False
        self.active=False
        return True

    def reset_on_committed_optimizer_step(self):
        self.failures=0
        self.active=False
        self.next_check=0.



def discard_uncommitted_window(local_steps: int, pending: list[int], replay) -> tuple[int,int]:
    """Discard already-cleared gradients' counters (nothing was signed).

    MpsPTGradientReplay clears optimizer grads before raising. The successful
    microbatches in the same accumulation window must therefore NOT advance
    future AdamW steps / signed local publication counters. Committed earlier
    microbatches (pending == 0 after optimizer.step) remain untouched.
    """
    if len(pending) != 1 or not isinstance(pending[0], int) or pending[0] < 0:
        raise ValueError('invalid gradient accumulation state')
    if type(local_steps) is not int or local_steps < pending[0]:
        raise ValueError('cannot rewind an impossible accumulation window')
    discarded = pending[0]
    pending[0] = 0
    replay.reset()
    return local_steps - discarded, discarded


def rewind_discarded_telemetry_steps(total_steps, dropped):
    """Do not report unsaved backward-only microbatches as training progress.

    Telemetry is local and disposable; signed events are independent.  This is
    deliberately not a journal-sequence operation.
    """
    if (type(total_steps) is not int or type(dropped) is not int or
            dropped<0 or total_steps<dropped):
        raise ValueError('impossible telemetry rollback')
    return total_steps-dropped


def handle_uncommitted_mps_failure(error, local_steps, pending, replay,
                                   oom_hold, numeric_hold):
    """Roll back an entire uncommitted gradient window and select safe hold.

    MUST be called only after the replay layer zeroed all gradients.  No
    signed event or optimizer state is touched.  Unexpected errors propagate
    rather than converting arbitrary runtime failures into silent pauses.
    """
    if not isinstance(error,(MpsOOMExhausted,MpsNumericExhausted)):
        raise TypeError('unexpected PT replay failure')
    local_steps,dropped=discard_uncommitted_window(local_steps,pending,replay)
    if isinstance(error,MpsNumericExhausted):
        numeric_hold.enter()
        return local_steps,dropped,'numeric-pressure'
    oom_hold.enter()
    return local_steps,dropped,'mps-pressure'


class MpsCapacityHold:
    def __init__(self, *, fraction=.8, resume_headroom_mib=None, cooldown=30.):
        self.fraction = max(.1,min(1.,float(fraction)))
        if resume_headroom_mib is None:
            try:resume_headroom_mib = int(os.environ.get('KCIA_MPS_RESUME_HEADROOM_MIB','512'))
            except ValueError:resume_headroom_mib = 512
        self.minimum_mib=max(256,min(8192,int(resume_headroom_mib)))
        self.cooldown=max(1.,float(cooldown))
        self.active=False
        self.next_check=0.
        self.failures=0
        self.last_available_mib=None
        self.last_report=0.

    def enter(self, *, now=None):
        now=time.monotonic() if now is None else now
        self.failures+=1
        self.active=True
        # Persistent OOM needs time for external memory to become free.
        # Exponential backoff prevents a repeated 57-token replay storm.
        self.next_check=now+min(1800.,self.cooldown*2**min(self.failures-1,6))
        self.last_report=now

    def headroom_mib(self, torch_module):
        from .gpu_headroom import mps_headroom
        value=mps_headroom(torch_module,self.fraction)
        return None if value is None else value//_MIB

    def ready(self, torch_module, *, now=None):
        if not self.active:return True
        now=time.monotonic() if now is None else now
        self.last_available_mib=self.headroom_mib(torch_module)
        if (now < self.next_check or self.last_available_mib is None or
                self.last_available_mib < self.minimum_mib):
            return False
        self.active=False
        return True

    def reset_on_committed_optimizer_step(self):
        # Backoff measures consecutive exhausted windows, not lifetime OOMs.
        self.failures=0
        self.active=False
        self.next_check=0.
