"""Bounded, ordered, non-blocking signed-event ingestion for live WebRTC Gossip.

The RTC callback only enqueues bytes. A single background coroutine performs
CPU-heavy signature/delta checks off the event loop, journals on the SQLite
owner thread, then applies under the existing per-adapter lock. The trainer
NEVER seals its local LoHa block merely because a remote event arrived.

Unbounded speculative tasks and unchecked acknowledgement are intentionally
forbidden. A full queue leaves the event in the network receive queue; if that
also fills, signed inventory/need retransmits it from a durable peer.
"""
from __future__ import annotations

import asyncio
import hashlib
import time
from dataclasses import replace

from collections import OrderedDict

from .inbound_defense import InboundQuarantine
from typing import Awaitable, Callable

from .core import PatchError
from .mps_runtime_v91 import model_task, await_worker_boundary

# Invalid remote envelopes sometimes fail in numeric or safetensors parsers
# before the patch-specific error wrapper. These are input validation errors,
# not disk / journal / model-apply failures. Never mask the latter.
_INVALID_REMOTE_WIRE = (PatchError, ValueError, TypeError, OverflowError)


async def _wire_digest(wire: bytes) -> bytes:
    """Hash large signed deliveries without monopolizing the RTC event loop.

    This is only a duplicate-cache key, not a substitute for the mandatory
    origin Ed25519 / wire checksum verification in engine._check.
    """
    if len(wire) >= 1024 * 1024:
        return await await_worker_boundary(asyncio.create_task(
            asyncio.to_thread(lambda: hashlib.sha256(wire).digest())))
    return hashlib.sha256(wire).digest()


class AsyncInboundPipeline:
    def __init__(self, engine, on_committed: Callable[..., Awaitable[None]], *,
                 max_queue: int = 32, commit_lock: asyncio.Lock | None = None,
                 max_queue_bytes: int = 128 * 1024 * 1024,
                 carry_archive=None):
        if not isinstance(max_queue, int) or not 1 <= max_queue <= 256:
            raise ValueError('inbound queue capacity must be between 1 and 256')
        if type(max_queue_bytes) is not int or max_queue_bytes < 1024:
            raise ValueError('inbound queue byte budget must be at least 1 KiB')
        self.max_queue_bytes = max_queue_bytes
        self.pending_bytes = 0
        self.max_observed_bytes = 0
        self.engine = engine
        # Optional v46 signed old-generation carry lane.  It must be replayed
        # on the clean certified base BEFORE this pipeline starts.
        self.carry_archive = carry_archive
        if carry_archive is not None and not getattr(carry_archive,'_replayed',False):
            raise PatchError('carry archive must be replayed before training resumes')
        self.on_committed = on_committed
        self.queue: asyncio.Queue[tuple[str,bytes]] = asyncio.Queue(maxsize=max_queue)
        self.commit_lock = commit_lock or asyncio.Lock()
        self.task: asyncio.Task | None = None
        self.received = 0
        self.aggregate_batches = 0
        self.aggregate_events = 0
        self.applied = 0
        self.duplicates = 0
        self.max_observed = 0
        self.check_ms_total = 0.0
        self.commit_ms_total = 0.0
        self.check_count = 0
        self.last_check_ms = 0.0
        self.last_commit_ms = 0.0
        self.last_lock_wait_ms = 0.0
        self.last_journal_ms = 0.0
        self.last_weight_apply_ms = 0.0
        # Digest of the EXACT authenticated, committed bytes -> event metadata.
        # This bounded hot cache avoids repeatedly decoding + rebuilding huge
        # low-rank tensors for gossip retransmissions across multiple links.
        self._recent: OrderedDict[bytes, object] = OrderedDict()
        self._recent_limit = 2048
        self.quarantine = InboundQuarantine()

    def start(self):
        if self.task is not None:
            raise RuntimeError('pipeline already started')
        self.task = asyncio.create_task(self._run(), name='kcia-async-inbound')
        return self.task

    def check(self):
        if self.task is not None and self.task.done():
            # Never silently continue on a verification, disk or apply failure.
            self.task.result()
            raise RuntimeError('inbound pipeline unexpectedly exited')

    def submit(self, sender: str, wire: bytes) -> bool:
        self.check()
        if not isinstance(wire, bytes):
            raise TypeError('signed inbound payload must be bytes')
        if self.quarantine.blocked(sender):
            # Dropping a blocked relay is deliberate, not queue backpressure.
            # Return True so the receive loop does not requeue it forever.
            return True
        from .large_event_budget_v15020 import event_limit_bytes
        hard_limit = getattr(self.engine, 'max_wire_bytes', None) or event_limit_bytes(0)
        if len(wire) > hard_limit:
            self.quarantine.reject(sender, 'signed inbound wire exceeds hard byte cap')
            return True
        if self.queue.full():
            return False
        # A single legitimate event may exceed the soft budget. Admit it only
        # when there is no queued OR in-flight message; otherwise keep it in
        # the bounded transport receive queue until space is available.
        if self.pending_bytes + len(wire) > self.max_queue_bytes and self.pending_bytes:
            return False
        self.queue.put_nowait((sender,wire))
        self.pending_bytes += len(wire)
        self.max_observed_bytes = max(self.max_observed_bytes, self.pending_bytes)
        self.received += 1
        self.max_observed = max(self.max_observed, self.queue.qsize())
        return True

    async def _run(self):
        while True:
            sender,wire = await self.queue.get()
            try:
                # A relay may have been quarantined after this wire was queued.
                if not self.quarantine.blocked(sender):
                    await self._ingest_one(sender, wire)
            finally:
                self.pending_bytes -= len(wire)
                self.queue.task_done()
                # Do not pin the last full wire while waiting for another item.
                del sender, wire

    async def _ingest_one(self, sender: str, wire: bytes):
        # Separate scope: checked tensors and unpacked bundles are released
        # when this call returns, rather than surviving the next queue.get().
        from .aggregate_wire import is_aggregate, unpack_aggregate
        from .large_event_budget_v15020 import event_limit_bytes
        if is_aggregate(wire):
            # Unpack only after strict compressed/decompressed size checks;
            # each original signed event is then verified separately.
            limit = getattr(self.engine, 'max_wire_bytes', None) or event_limit_bytes(0)
            try:
                events = await await_worker_boundary(asyncio.create_task(
                    asyncio.to_thread(unpack_aggregate, wire, max_bytes=limit)))
            except _INVALID_REMOTE_WIRE as exc:
                self.quarantine.reject(sender, exc)
                return
            await self._ingest_aggregate(sender, events)
            return
        # A previously authenticated/committed EXACT byte sequence
        # needs no repeated Ed25519+safetensors+dense reconstruction.
        # SHA-256 collision resistance binds this hit to signed bytes.
        digest = await _wire_digest(wire)
        previous = self._recent.get(digest)
        if previous is not None:
            self._recent.move_to_end(digest)
            self.duplicates += 1
            await self.on_committed(previous,wire,sender,False)
            return
        # CPU verification and low-rank delta preparation run WITHOUT
        # the training lock; only the application is serialized.
        started = time.monotonic()
        is_carry = False
        try:
            try:
                info, parts = await await_worker_boundary(asyncio.create_task(
                    asyncio.to_thread(self.engine._check, wire)))
            except PatchError as exc:
                # A different certified generation is the ONE allowed
                # fallback. Never treat invalid signatures as carry.
                if self.carry_archive is None or 'genesis' not in str(exc):
                    raise
                info, parts = await await_worker_boundary(asyncio.create_task(asyncio.to_thread(
                    self.carry_archive._check, self.engine, wire, allow_covered=True)))
                is_carry = True
        except _INVALID_REMOTE_WIRE as exc:
            # This wire failed BEFORE journal append / mutation.
            # Quarantine the transport relay, not the signed origin.
            # Disk/journal/apply failures below remain fail-stop.
            self.quarantine.reject(sender, exc)
            return
        self.last_check_ms = (time.monotonic()-started)*1000
        self.check_ms_total += self.last_check_ms
        self.check_count += 1
        started = time.monotonic()
        if is_carry:
            if info.seq <= self.carry_archive.cutoffs.get(info.origin,0):
                self.duplicates += 1
                await self.on_committed(info,wire,sender,False)
                return
            async with self.commit_lock:
                # FSYNC signed original wire BEFORE model mutation.
                # Different source epochs have independent ID spaces.
                fresh = await await_worker_boundary(asyncio.create_task(
                    self.carry_archive.accept_prechecked(self.engine, wire, info, parts)))
            if fresh:
                self.applied += 1
            else:
                self.duplicates += 1
            await self.on_committed(info,wire,sender,fresh)
            return
        async with self.commit_lock:
            locked_at = time.monotonic()
            self.last_lock_wait_ms = (locked_at-started)*1000
            self.last_journal_ms = 0.0
            self.last_weight_apply_ms = 0.0
            ident = (info.origin,info.seq)
            # A remote peer may relay our already-durable signed event,
            # but it MUST NOT create a new event under our own origin.
            # This is typically cloned identity.pem / duplicated peer
            # state or a local sequence race. Letting it in would take
            # the next local seq and produce `conflicting event ID`.
            # Never silently drop an unknown signed event: fail closed
            # so the operator can repair the peer identity safely.
            if info.origin == self.engine.self_id and self.engine.journal.has(*ident) is None:
                raise PatchError(
                    f'remote source presented NEW event for local peer identity '
                    f'{info.origin} seq={info.seq}; duplicate peer identity or '
                    'unrecovered local history: refuse to insert into own journal')
            if ident in self.engine.applied:
                current = self.engine.journal.has(*ident)
                if not current or current[0] != info.digest:
                    raise PatchError('conflicting event ID')
                fresh = False
                self.duplicates += 1
            else:
                # Crash contract: durable append precedes model apply.
                # A crash after append reconstructs the same event on replay.
                journal_started = time.monotonic()
                info=replace(info,mix_weight=self.engine.mixing_weight(info))
                async def commit_one():
                    appended = await self.engine.journal.append_async(
                        info.origin,info.seq,wire,info.mix_weight)
                    self.last_journal_ms = (time.monotonic()-journal_started)*1000
                    if not appended:
                        self.duplicates += 1
                        return False
                    apply_started = time.monotonic()
                    await model_task(self.engine._apply_checked,info,parts,
                                     model=getattr(self.engine.adapter, "model", None))
                    self.last_weight_apply_ms = (time.monotonic()-apply_started)*1000
                    self.applied += 1
                    return True
                # Keep the ingress fence until BOTH durable append and model
                # apply finish, even if the outer pipeline is cancelled.
                fresh = await await_worker_boundary(asyncio.create_task(commit_one()))
        self.last_commit_ms = (time.monotonic()-started)*1000
        self.commit_ms_total += self.last_commit_ms
        self._recent[digest] = info
        if len(self._recent) > self._recent_limit:
            self._recent.popitem(last=False)
        await self.on_committed(info,wire,sender,fresh)

    async def _ingest_aggregate(self, sender: str, wires: list[bytes]):
        """Exactly-once cross-origin FedSum, including partially seen bundles.

        All events authenticate independently (the relay cannot mint source
        updates). Durable per-event append precedes the ordered per-event model
        application; a crash replays the original signed journal entries.
        """
        if not 2 <= len(wires) <= 8:
            self.quarantine.reject(sender, 'invalid aggregate cardinality')
            return
        prepared=[]
        cached=[]
        first=time.monotonic()
        try:
            for wire in wires:
                digest=await _wire_digest(wire)
                old=self._recent.get(digest)
                if old is not None:
                    cached.append((old,wire))
                    continue
                info,parts=await await_worker_boundary(asyncio.create_task(
                    asyncio.to_thread(self.engine._check,wire)))
                prepared.append((info,parts,wire,digest))
        except _INVALID_REMOTE_WIRE as exc:
            self.quarantine.reject(sender, exc)
            return
        self.last_check_ms=(time.monotonic()-first)*1000
        self.check_ms_total+=self.last_check_ms
        self.check_count+=len(prepared)
        identities = [(info.origin, info.seq) for info, _, _, _ in prepared]
        identities.extend((info.origin, info.seq) for info, _ in cached)
        if len(set(identities)) != len(identities):
            self.quarantine.reject(sender, 'conflicting event identities inside aggregate')
            return
        started=time.monotonic()
        fresh=[]
        duplicate=[]
        async with self.commit_lock:
            self.last_lock_wait_ms=(time.monotonic()-started)*1000
            self.last_journal_ms=0.0
            self.last_weight_apply_ms=0.0
            # A single fsync + SQLite transaction for the entire bundle.
            # All prechecks run before durable insertion, and per-ID duplicate
            # filtering preserves exact FedSum semantics on partial overlap.
            # An aggregate is not allowed to install unseen signed events
            # impersonating our local origin. Retain existing genuine echoes
            # (same digest) as ordinary duplicates for anti-entropy ACKs.
            for info, _parts, _wire, _digest in prepared:
                if info.origin == self.engine.self_id and self.engine.journal.has(info.origin,info.seq) is None:
                    raise PatchError(
                        f'remote aggregate contains NEW local-origin event '
                        f'{info.origin} seq={info.seq}; duplicate peer identity or '
                        'unrecovered local history')
            journal_start=time.monotonic()
            prepared=[(replace(info,mix_weight=self.engine.mixing_weight(info)),
                       parts,wire,digest) for info,parts,wire,digest in prepared]
            async def commit_many():
                flags=await self.engine.journal.append_many_async(
                    [(info.origin,info.seq,wire,info.mix_weight)
                     for info,_,wire,_ in prepared]) if prepared else []
                self.last_journal_ms=(time.monotonic()-journal_start)*1000
                for (info,parts,wire,digest), appended in zip(prepared,flags):
                    if appended:
                        fresh.append((info,parts,wire))
                    else:
                        duplicate.append((info,wire))
                        self.duplicates+=1
                if fresh:
                    apply_start=time.monotonic()
                    await model_task(self.engine._apply_checked_many,
                                     [(info,parts) for info,parts,_ in fresh],
                                     model=getattr(self.engine.adapter, "model", None))
                    self.last_weight_apply_ms=(time.monotonic()-apply_start)*1000
                    self.applied+=len(fresh)
            await await_worker_boundary(asyncio.create_task(commit_many()))
        self.last_commit_ms=(time.monotonic()-started)*1000
        self.commit_ms_total+=self.last_commit_ms
        self.aggregate_batches+=1
        self.aggregate_events+=len(wires)
        for info,_,wire,digest in prepared:
            self._recent[digest]=info
            if len(self._recent)>self._recent_limit:
                self._recent.popitem(last=False)
        self.duplicates+=len(cached)
        for info,wire in [*cached,*duplicate]:
            await self.on_committed(info,wire,sender,False)
        for info,_,wire in fresh:
            await self.on_committed(info,wire,sender,True)

    async def drain(self):
        self.check()
        if self.task is None:
            raise RuntimeError('pipeline not started')
        # queue.join includes in-flight work; no separate qsize polling.
        join = asyncio.create_task(self.queue.join())
        try:
            await asyncio.wait({join, self.task}, return_when=asyncio.FIRST_COMPLETED)
            self.check()
        finally:
            # A cancelled or timed-out drain must not leak its join waiter.
            # Never cancel the worker from a caller's drain cancellation.
            if not join.done():
                join.cancel()
                await asyncio.gather(join, return_exceptions=True)

    async def stop(self, *, drain_timeout: float = 20.):
        # A cancelled shutdown caller must not abandon an in-flight commit or
        # release the queue byte accounting before the verifier exits.
        if self.task is None:return
        await await_worker_boundary(asyncio.create_task(
            self._stop(drain_timeout=drain_timeout)))

    async def _stop(self, *, drain_timeout: float):
        if self.task is None:return
        if not self.task.done():
            try:
                await asyncio.wait_for(self.drain(),timeout=drain_timeout)
            except Exception:
                # Incomplete events remain requested via signed gossip inventory.
                pass
            self.task.cancel()
        await asyncio.gather(self.task,return_exceptions=True)
        # If drain timed out or the worker failed, the queue still owns the
        # undelivered wires. The durable peer inventory repairs them on rejoin.
        # Keep accounting consistent and release them before epoch replacement.
        while True:
            try:
                _, wire = self.queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            self.pending_bytes -= len(wire)
            self.queue.task_done()
            del wire
