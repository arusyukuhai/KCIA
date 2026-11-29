"""Stage original signed suffix bytes without allocating a successor model.

The current model remains untouched during prewarm.  The durable, validated
carry archive is replayed onto the ONE resident model only after old writers
are frozen and a certified full-state checkpoint has replaced the old weights.

A failure in the final destructive handoff MUST terminate training, letting a
restart reconstruct the OLD certified pointer and signed source journal.
"""
from __future__ import annotations

import asyncio
import hashlib
from types import SimpleNamespace

from .core import PatchError
from .epoch_live_rebase_v52 import StreamingCertifiedRebase, CarryProgress


class DeferredCertifiedCarry(StreamingCertifiedRebase):
    """Authentication + durable archiving only; no tensors/optimizers touched.

    Reuse the existing canonical cut verifier and durable handoff receipt
    format.  In contrast with StreamingCertifiedRebase, there is no new engine
    and archive._replayed must still be False until in-place activation.
    """

    def __init__(self, source, archive, old_engine, proposal, *,
                 batch_limit=16, max_batch_bytes=128*1024**2):
        if not 1 <= batch_limit <= 128 or not 64*1024 <= max_batch_bytes <= 256*1024**2:
            raise ValueError('invalid deferred carry memory budget')
        if (not isinstance(proposal,dict) or not isinstance(proposal.get('cutoffs'),dict)
                or not isinstance(proposal.get('cut'),str)
                or archive.source_genesis!=source.genesis
                or archive.source_genesis!=old_engine.genesis
                or archive.certified_manifest!=proposal.get('manifest')
                or archive.epoch!=proposal.get('epoch')
                or archive.cutoffs!=proposal['cutoffs']
                or archive.target_genesis==source.genesis
                or archive._replayed):
            raise PatchError('deferred carry boundary mismatch or already applied')
        self.source=source
        self.archive=archive
        self.old_engine=old_engine
        # Receipt validation needs only the new epoch genesis. Nothing here
        # holds a new model, optimizer or network node.
        self.engine=SimpleNamespace(genesis=archive.target_genesis)
        self.proposal=proposal
        self.batch_limit=batch_limit
        self.max_batch_bytes=max_batch_bytes
        self.cursor=0
        self.scanned=0
        self.carried=0
        self.bytes_carried=0
        self._validated=False
        self._poisoned=False
        self._verified_cut=None
        self._cut_guard=None
        self._cached_inventory=None

    async def tick(self):
        if self._poisoned:
            raise PatchError('poisoned deferred carry; reload staged checkpoint')
        if not self._validated:
            raise PatchError('deferred carry requires validated certified cut')
        guard=getattr(self.source,'epoch_cut_guard',None)
        if self._cut_guard is not None and callable(guard) and guard()!=self._cut_guard:
            self._poisoned=True
            raise PatchError('certified cut changed during deferred carry')
        rows=self.source.db.execute(
            'SELECT rowid,origin,seq,wire_len,digest FROM events WHERE rowid>? '
            'ORDER BY rowid LIMIT ?', (self.cursor,self.batch_limit)).fetchall()
        spent=0
        try:
            for rowid,origin,seq,wire_len,digest in rows:
                if (type(rowid) is not int or type(wire_len) is not int
                        or wire_len <= 0 or type(seq) is not int):
                    raise PatchError('invalid signed source index')
                if seq<=self.proposal['cutoffs'].get(origin,0):
                    self.cursor=rowid
                    self.scanned+=1
                    continue
                if wire_len>self.max_batch_bytes:
                    raise PatchError('uncovered carry event exceeds configured byte cap')
                if spent and spent+wire_len>self.max_batch_bytes:
                    break
                existing=self.archive.journal.has(origin,seq)
                if existing is not None:
                    if existing[0]!=digest:
                        raise PatchError('conflicting deferred signed carry')
                else:
                    get_async=getattr(self.source,'get_async',None)
                    wire=(await get_async(origin,seq) if callable(get_async)
                          else await asyncio.to_thread(self.source.get,origin,seq))
                    if (not isinstance(wire,bytes) or len(wire)!=wire_len or
                            hashlib.sha256(wire).hexdigest()!=digest):
                        raise PatchError('corrupt deferred signed carry body')
                    # Signature, genesis, full factor schema and RMS validation.
                    # No model weights are mutated by _check.
                    info,_=await asyncio.to_thread(self.old_engine._check,wire)
                    if (info.origin!=origin or info.seq!=seq or info.digest!=digest or
                            info.genesis!=self.source.genesis):
                        raise PatchError('deferred carry signature/index mismatch')
                    if not await self.archive.journal.append_async(origin,seq,wire):
                        raise PatchError('unexpected duplicate deferred append')
                    self.carried+=1
                    self.bytes_carried+=wire_len
                spent+=wire_len
                self.scanned+=1
                self.cursor=rowid
        except BaseException:
            self._poisoned=True
            raise
        consumed=self.cursor==rows[-1][0] if rows else True
        return CarryProgress(self.scanned,self.carried,self.bytes_carried,
                             self.cursor,consumed and len(rows)<self.batch_limit)
