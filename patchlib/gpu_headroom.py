"""Conservative allocation admission and local PT-only context adaptation."""
from __future__ import annotations
import math
import os
import time

MIB=1024**2


def mps_headroom(torch_module, fraction=1.):
    """Metal driver usage includes cached blocks, unlike tensor allocations."""
    try:
        recommended=int(torch_module.mps.recommended_max_memory())
        driver=int(torch_module.mps.driver_allocated_memory())
        if recommended <= 0 or driver < 0 or not math.isfinite(fraction) or not 0 < fraction <= 1:
            return None
        return max(0,int(recommended*fraction)-driver)
    except (AttributeError,RuntimeError,TypeError,ValueError,OSError,OverflowError):
        return None


class PTContextPressure:
    """Adapt local causal PT only at an empty accumulation boundary.

    Growth is deliberately slower than shrinkage: require three high-space
    observations, three committed full windows and a longer cooldown. Never
    reinterpret a numerical failure as a memory shortage. No room policy or
    optimizer moments are modified.
    """
    def __init__(self, *, minimum=128, reserve_mib=384, interval=10., cooldown=60.,
                 configured_context=None, configured_accum=None):
        self.minimum=minimum
        self.reserve=reserve_mib*MIB
        self.interval=interval
        self.cooldown=cooldown
        self.growth_cooldown=max(120.,2*cooldown)
        self.growth_reserve=max(1024*MIB,3*self.reserve)
        self.configured_context=configured_context
        self.configured_accum=configured_accum
        self.last_probe=float('-inf')
        self.last_change=float('-inf')
        self.low=0
        self.high=0
        self.commits=0
        self.numeric_blocked=False
        self.accum_reduced=False

    def reset_evidence(self, *, now=None):
        self.low=self.high=self.commits=0
        self.last_change=time.monotonic() if now is None else now

    def note_failure(self, *, numeric=False, now=None):
        self.reset_evidence(now=now)
        # Numerical instability is not fixed by free Metal memory. Require a
        # fresh trainer session before automatically probing larger settings.
        self.numeric_blocked |= bool(numeric)

    def note_accum_reduction(self):
        self.accum_reduced=True

    def note_commit(self):
        self.commits=min(3,self.commits+1)

    def eligible(self,args,*,device,pending,pt_only):
        return (os.environ.get('KCIA_MPS_PROACTIVE_CONTEXT','1').lower() not in ('0','off','false')
                and str(device).startswith('mps') and pt_only
                and getattr(args,'hf_task',None)=='causal-lm' and pending==[0])

    def can_grow(self, now):
        return (not self.numeric_blocked and self.high>=3 and self.commits>=3
                and now-self.last_change>=self.growth_cooldown
                and os.environ.get('KCIA_MPS_AUTO_RESTORE','1').lower() not in ('0','off','false'))

    def adjust(self,args,*,device,pending,pt_only,headroom,now=None):
        if not self.eligible(args,device=device,pending=pending,pt_only=pt_only):
            self.low=self.high=0
            return None
        now=time.monotonic() if now is None else now
        if now-self.last_probe<self.interval:return None
        self.last_probe=now
        old=getattr(args,'max_length',None)
        if type(old) is not int or old<2:
            self.low=self.high=0
            return None
        if self.configured_context is None:self.configured_context=old
        if headroom is None:
            self.low=self.high=0
            return None
        if headroom<self.reserve:
            self.high=0
            if old<=self.minimum:
                self.low=0
                return None
            self.low+=1
            if self.low<2 or now-self.last_change<self.cooldown:return None
            new=max(self.minimum,old*3//4)
        else:
            self.low=0
            self.high=min(3,self.high+1) if headroom>=self.growth_reserve else 0
            if not self.can_grow(now) or old>=self.configured_context:return None
            new=min(self.configured_context,old+max(1,old//4))
        args.max_length=new
        self.reset_evidence(now=now)
        return old,new

    def restore_accum(self,args,*,device,pending,pt_only,now):
        # Only a fresh high-space observation can authorize a probe. Restore
        # context first; never raise context and accumulation at the same time.
        if (not self.eligible(args,device=device,pending=pending,pt_only=pt_only)
                or now!=self.last_probe or not self.can_grow(now)
                or not self.accum_reduced or type(self.configured_accum) is not int
                or getattr(args,'max_length',None)!=self.configured_context
                or os.environ.get('KCIA_MPS_AUTO_ACCUM_FALLBACK','1').lower() in ('0','off','false')):
            return None
        old=getattr(args,'grad_accum',None)
        if type(old) is not int or not 1<=old<self.configured_accum:return None
        args.grad_accum=old+1
        self.reset_evidence(now=now)
        return old,old+1
