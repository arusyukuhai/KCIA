"""Storage budget controller for signed updates and conservative online GC.

No cleanup of signed events, snapshots, live epoch or working optimizer state.
The budget check is a planning heuristic, not a filesystem reservation: all
signed appends still use their existing exact-size transactional preflight.
"""
from __future__ import annotations

import asyncio
import time

from .disk_health_v86 import free_bytes
from .online_storage_gc_v15057 import MIB, sweep


class StorageBudgetManager:
    def __init__(self, journal, *, canonical_journal=None, reserve_mib=512, estimated_signed_bytes=96*MIB,
                 cooldown_seconds=90, min_age_seconds=24*3600):
        self.journal=journal
        self.canonical_journal=(canonical_journal if canonical_journal is not None
                                else getattr(journal,'path',journal))
        self.reserve_mib=max(0,int(reserve_mib))
        self.predicted_signed_bytes=max(8*MIB,min(256*MIB,int(estimated_signed_bytes)))
        self.cooldown_seconds=max(30,int(cooldown_seconds))
        self.min_age_seconds=max(3600,int(min_age_seconds))
        self.last_attempt=0.
        self.last_result=None

    def observe_signed_wire(self,n):
        if type(n) is int and 0<n<1024*MIB:
            self.predicted_signed_bytes=max(8*MIB,min(256*MIB,
                max(n,self.predicted_signed_bytes*7//8)))

    def pressure(self, *, extra=0):
        free=free_bytes(getattr(self.journal,'path',self.journal))
        # Reserve + forecasted next signed frame + SQLite/WAL headroom.
        need=self.reserve_mib*MIB + self.predicted_signed_bytes + 16*MIB + max(0,extra)
        return {'free_bytes':free,'target_bytes':need,'shortfall_bytes':max(0,need-free)}

    async def recover(self, *, force=False):
        status=self.pressure()
        if not force and status['shortfall_bytes']==0:return {'status':'healthy',**status}
        now=time.monotonic()
        if now-self.last_attempt < self.cooldown_seconds:
            return {'status':'cooldown',**status}
        self.last_attempt=now
        try:
            # Hashing thousands of GUI objects must NEVER block WebRTC timers.
            result=await asyncio.to_thread(sweep,self.canonical_journal,min_age_seconds=self.min_age_seconds,
                                            max_files=128,max_bytes=128*MIB)
        except (ValueError,OSError,RuntimeError) as exc:
            result={'status':'deferred','reason':str(exc)[:220]}
        self.last_result=result
        return {**result,**self.pressure()}
