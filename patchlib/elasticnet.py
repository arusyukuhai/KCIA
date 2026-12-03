"""Signed elastic anti-entropy over Mummy signaling + aiortc DataChannels."""
from __future__ import annotations

import asyncio
from collections import OrderedDict, deque
import base64
import hashlib
import json
import logging
import math
import os
import re
import secrets
import shlex
import signal
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable

import torch

from .error_diagnostics import detached_error
from .core import PEER_ID, PatchError, _canonical_json
from .elastic import EventJournal
from .aggregate_wire import adaptive_publish_steps, pack_aggregate, MAX_RAW_BYTES
from .snapshot_boundary import (SnapshotBoundaryAssembler, boundary_pages,
                                validate_cutoffs)
from .identity import signer_from_pem, verifier_from_pem
from .livefed import parse_links, parse_peer_keys
from .p2p import FrameReceiver, PatchNode, WINDOW, transmit, bulk_rate, patch_window
from .adaptive_gossip import GossipBudget, queue_budget, allow_speculative_push, queued_payload_bytes
from .transport_recovery_v15019 import RetryPath
from .receive_budget import ReceiveBudget, BudgetedReceiveQueue
from .send_budget import SendBudget, BudgetedSendQueue, payload
from .mps_runtime_v91 import await_worker_boundary
from .model_lock_order import auxiliary_model_fence, await_live_eval_worker
from .startup_guard import guard_startup, startup_scope

log = logging.getLogger('kcia.elastic')
from .elastic_control_v110 import (
    CTRL_MAX, INVENTORY_PAGE, HandshakeError,
    REQUEST_PAGE, REQUEST_BACKLOG_LIMIT, FRONTIER_WINDOW,
    FRONTIER_PAGE_SIZE, FRONTIER_KNOWN_ORIGINS_LIMIT,
    FRONTIER_PENDING_LIMIT, PUSH_FANOUT_DEFAULT, NEED_IN_FLIGHT_RETRY_SECONDS,
    frontier_advertisement_delay, inventory_cycle_delay,
    frontier_advertisement_page, selective_push_targets,
    validated_need, validated_frontiers, inventory_missing_bounded,
    eligible_snapshot_sources, SnapshotProviderPool,
    snapshot_history_still_unchanged, can_supply_snapshot,
    encode_control, decode_control, pump_heartbeats,
)




class SharedWire:
    """One immutable signed event and one digest across multiple fanout peers.

    The queue contains a reference to the SAME bytes, never an extra 158-MB
    copy, and the digest runs only if a transport actually starts sending.
    """
    __slots__ = ('data', '_digest_task')

    def __init__(self, data: bytes):
        if not isinstance(data, bytes):
            raise TypeError('signed event must be immutable bytes')
        self.data = data
        self._digest_task = None

    async def digest(self) -> str:
        if self._digest_task is None:
            self._digest_task = asyncio.create_task(
                asyncio.to_thread(_shared_wire_digest, self.data),
                name='kcia-shared-wire-digest')
        return await await_worker_boundary(self._digest_task)


def _shared_wire_digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ElasticNode(PatchNode):
    def __init__(self, *args, origin: str, remote: str, genesis: str, unsafe=False,
                 public_key: str | None = None, on_authenticated=None, snapshot_store=None,
                 enable_generation=False, generation_root=None, enable_delta_first=False,
                 snapshot_recv=None, snapshot_limit=32*1024**3, snapshot_offer_store=None,
                 genesis_bootstrap=None, gossip_budget=None, receive_budget=None, send_budget=None, **kwargs):
        super().__init__(*args,**kwargs)
        self.origin,self.remote,self.genesis,self.unsafe=origin,remote,genesis,unsafe
        self.expert_bridge=None
        self.public_key=public_key
        self.on_authenticated=on_authenticated
        self.hello_sent=False
        self.hello_received=False
        # Small bounded batch buffer; never accumulate unbounded large updates.
        self.send_budget = send_budget if send_budget is not None else SendBudget(self.max_bytes)
        self.outgoing = BudgetedSendQueue(self.send_budget, maxsize=3, max_bytes=self.max_bytes)
        self.gossip_budget = gossip_budget if gossip_budget is not None else GossipBudget(max_links=1)
        self.receive_budget = receive_budget if receive_budget is not None else ReceiveBudget(self.max_bytes)
        self.incoming = BudgetedReceiveQueue(self.receive_budget, maxsize=8)
        self._receiving_retired = False
        self._old_send_tasks = set()
        self.gossip_queue_bytes = queue_budget()
        self.gossip_window = patch_window()
        self.gossip_pacer = None
        self.gossip_deferred_pushes = 0
        # The older 8-slot queue used only a COUNT limit. With 512-MiB+
        # events this could hold multiple complete signed wires in addition
        # to an in-flight FrameReceiver and the trainer's verification copy.
        # Signed frontier/need repairs a dropped delivery from durable SQLite.
        self.incoming_soft_bytes = min(128 * 1024**2, max(16 * 1024**2, self.max_bytes))
        self.aggregate_sent_batches = 0
        self.aggregate_sent_events = 0
        self.aggregate_bytes_avoided = 0
        self.controls = asyncio.Queue(maxsize=128)
        self.generation_controls = asyncio.Queue(maxsize=64)
        self.enable_generation = bool(enable_generation)
        # An immutable room-root identity distinguishes a legitimate
        # different certified epoch from another unrelated model. Merely
        # announcing generation_v1 must never bypass genesis validation.
        if generation_root is not None and (not isinstance(generation_root,str)
                or not re.fullmatch('[0-9a-f]{64}',generation_root)
                or not self.enable_generation):
            raise ValueError('generation root requires authenticated generation transport')
        self.generation_root = generation_root
        self.remote_genesis = None
        self.bridge_only = False
        # Separate, owner-attested *data-only* recovery path. A mismatched
        # root never becomes eligible for signed updates or snapshot replay.
        boot=genesis_bootstrap or {}
        self.bootstrap_manifest=boot.get('manifest_sha')
        self.bootstrap_room=boot.get('room')
        self.bootstrap_source=boot.get('attestation')
        self.bootstrap_source_file=boot.get('source_file')
        self.bootstrap_destination=boot.get('destination')
        self.bootstrap_manifest_data=boot.get('manifest_data')
        self.bootstrap_genesis_input=boot.get('genesis_input')
        self.bootstrap_max_bytes=boot.get('max_bytes',0)
        self.bootstrap_only=False
        self.bootstrap_remote_attestation=None
        self.bootstrap_downloaded=None
        self.bootstrap_pending=False
        self.bootstrap_sent=False
        self.bootstrap_requested=False
        self.bootstrap_channel=None
        self.bootstrap_receiver=None
        self.bootstrap_send_task=None
        self.remote_supports_generation = False
        self.remote_supports_delta_first = False
        self.enable_delta_first = bool(enable_delta_first and enable_generation)
        self.remote_supports_critic = False
        self.remote_supports_rollout = False
        self.last_rollout_frontier = 0.0
        self.rollout_frontier_offset = 0
        self.last_critic_frontier = 0.0
        self.critic_frontier_offset = 0
        self.counter = 0
        self.remote_counter = -1
        self.ready = False
        self.verified_at = 0.0
        self.last_authenticated_at = 0.0  # retained after DataChannel close for path diagnostics
        self.pending: set[tuple[str,int]] = set()
        self.need_cursor = 0  # prevent an undeliverable low-ID prefix starving the rest
        self.backpressure_drops = 0  # only retryable traffic is discarded
        self.push_sent_wire_bytes = 0
        self.repair_sent_wire_bytes = 0
        self.push_sent_events = 0
        self.repair_sent_events = 0
        self.inventory_done = False
        self.inventory_cursor = 0
        self.last_inventory = 0.0
        self.next_inventory_at = 0.0
        self.next_need_retry_at = 0.0
        self.need_in_flight: dict[tuple[str, int], float] = {}
        self.next_frontier_at = 0.0
        self.remote_frontiers: dict[str, int] = {}
        self.frontier_cursors: dict[str, int] = {}
        self.frontier_origin_cursor = 0
        self.frontier_advertisement_cursor = 0
        self.next_frontier_scan_at = 0.0
        self.frontier_scanned = 0
        self.need_received = 0
        # Demand-driven anti-entropy responses have precedence over redundant
        # broadcast fanout. Keep only IDs here; payloads remain in SQLite.
        self.requested_events = OrderedDict()
        self.lookup_requested_event = None
        self.lookup_requested_event_async = None
        self.lookup_requested_event_size = None
        self.request_backlog_overflow = 0
        self.request_responses_sent = 0
        self.connected_since = 0.0
        # Signed availability advertisement: a cold joiner must not request
        # a full model from ANOTHER cold joiner, which has nothing to serve.
        self.can_serve_snapshot = False
        self.remote_can_serve_snapshot = False
        self.remote_supports_frontier = False
        self.remote_supports_aggregate = False
        self.remote_supports_wire_compress = False
        self.snapshot_link = None
        self.snapshot_tip = None
        # At most one signed full-state offer is in flight per RTC link.
        # A critical manifest boundary must never be discarded merely because
        # the slow model-training reader filled the normal control queue.
        self.snapshot_tip_latch = None
        # Orphaned complete downloads may ask the same-genesis source to
        # resend its ORIGINAL signed cut, without transferring bytes again.
        self.snapshot_offered_boundary = None
        self.snapshot_tip_request_at = 0.0
        self.snapshot_tip_request_first_at = 0.0
        self.snapshot_boundary_request_latch = None
        self.snapshot_boundary_assembler = SnapshotBoundaryAssembler()
        self.remote_supports_snapshot_pages = False
        # Signed snapshot progress is only relevant to the current request.
        # A bounded latch prevents a busy trainer from dropping the status
        # and incorrectly treating a live source as stalled.
        self.snapshot_status_latch = None
        self.control_overflow_drops = 0
        self.latest_snapshot_tip_counter = -1
        self.snapshot_requested_at = 0.0
        # A signed snapshot-request may arrive before the independent state
        # DataChannel opens. Never discard that request.
        self.snapshot_pending = False
        self.snapshot_pending_id = ''
        self.snapshot_tx_stage = ''
        self.snapshot_tx_last_report = 0.0
        self.snapshot_request_id = ''
        self.snapshot_remote_stage = ''
        self.snapshot_remote_stage_at = 0.0
        if snapshot_store is not None:
            from .snapshot_live import LiveSnapshotLink
            self.snapshot_link=LiveSnapshotLink(Path(snapshot_store),Path(snapshot_recv),
                snapshot_limit,lambda: (self.verifier if self.verified_at and not self.bootstrap_only else None),
                outgoing_store=snapshot_offer_store, egress_budget=self.gossip_budget,
                egress_peer=self.remote)

    def _attach_extra_channel(self,ch):
        if self._receiving_retired or self.stopped.is_set() or self.snapshot_link is None:
            ch.close()
        else:
            self.snapshot_link.attach(ch)

    def _bootstrap_hello(self):
        if not self.bootstrap_manifest:
            return {}
        return {'genesis_bootstrap_v1':True,'room_manifest_sha256':self.bootstrap_manifest,
                **({'owner_genesis_attestation':self.bootstrap_source}
                   if self.bootstrap_source else {})}

    def _attach_genesis_channel(self,ch):
        """Bounded, peer-signed .fstate transfer isolated from training data."""
        from .p2p import DiskFrameReceiver
        if self._receiving_retired or self.stopped.is_set() or not self.bootstrap_manifest:
            ch.close();return
        if self.bootstrap_channel is ch:
            return
        previous=self.bootstrap_channel
        self.bootstrap_channel=None
        self._cancel_genesis_send()
        if self.bootstrap_receiver is not None:
            self.bootstrap_receiver.close()
        if previous is not None and previous.readyState != 'closed':
            previous.close()
        self.bootstrap_sent=False
        self.bootstrap_channel=ch
        receiver=(DiskFrameReceiver(self.bootstrap_destination,self.bootstrap_max_bytes,
                  lambda header:self._verify_bootstrap_frame(header))
                  if self.bootstrap_destination is not None else None)
        self.bootstrap_receiver=receiver
        opened_once=False
        @ch.on('open')
        def opened():
            nonlocal opened_once
            if self.bootstrap_channel is not ch or opened_once:return
            opened_once=True
            self._maybe_send_genesis()
        @ch.on('close')
        def closed():
            if self.bootstrap_channel is not ch:return
            if receiver is not None:receiver.close()
            self.bootstrap_channel=None
            self._cancel_genesis_send()
            self.bootstrap_sent=False
        @ch.on('message')
        def message_received(data):
            if self._receiving_retired or self.bootstrap_channel is not ch or ch.readyState!='open':return
            if not (self.bootstrap_only and self.bootstrap_remote_attestation
                    and self.verified_at and receiver is not None):
                self.last_error=HandshakeError('unauthorized Genesis bytes before owner proof')
                self.protocol_failure.set();ch.close();return
            try:
                path=receiver.feed(data)
                if path is not None:
                    self.bootstrap_downloaded=path
                    print('GENESIS AUTO-SYNC: received signed archive; verifying owner root and tensor hashes',flush=True)
            except (PatchError,OSError,ValueError,KeyError,TypeError) as exc:
                self.last_error=HandshakeError('Genesis transfer rejected: '+str(exc))
                self.protocol_failure.set();ch.close()
        if ch.readyState=='open':opened()

    def _verify_bootstrap_frame(self,header):
        if not self.verified_at or self.verifier is None:
            raise HandshakeError('Genesis archive before signed peer authentication')
        self.verifier(header)
        proof=self.bootstrap_remote_attestation
        payload=proof['payload'] if isinstance(proof,dict) else None
        if not isinstance(payload,dict) or header['size']!=payload['file_bytes'] or header['sha256']!=payload['file_sha256']:
            raise HandshakeError('Genesis frame size/hash does not match owner proof')

    def _maybe_send_genesis(self):
        channel=self.bootstrap_channel
        if (self._receiving_retired or not self.bootstrap_pending or self.bootstrap_sent or not self.bootstrap_only
                or not self.hello_received or self.verified_at==0
                or channel is None or channel.readyState!='open'
                or self.bootstrap_source is None or self.bootstrap_source_file is None):
            return
        from .p2p import transmit_file
        self.bootstrap_sent=True
        async def transmit_owner_genesis():
            try:
                await transmit_file(channel,Path(self.bootstrap_source_file),
                                    max_bytes=self.bootstrap_max_bytes,signer=self.signer,
                                    pacer=self.gossip_budget.link(bulk_rate(
                                        'KCIA_SNAPSHOT_RATE_MIB',default='auto',
                                        initial_mib=64.0,default_max_mib=256.0),traffic='genesis',peer=self.remote))
                print('GENESIS AUTO-SYNC: owner-attested source archive sent',flush=True)
            except asyncio.CancelledError:
                raise
            except (OSError,RuntimeError,ValueError,PatchError,ConnectionError,TimeoutError) as exc:
                if self.bootstrap_channel is channel and not self._receiving_retired:
                    self.last_error=ConnectionError(str(exc))
                    log.warning('GENESIS AUTO-SYNC: transfer interrupted; retry on reconnect: %s',exc)
                    self.protocol_failure.set()
        self.bootstrap_send_task=asyncio.create_task(transmit_owner_genesis())

    def control(self, kind, **data) -> bool:
        ch=self._channel
        # Small liveness frames can enter a bounded reserve above the patch
        # window. They do not jump the ordered SCTP queue; keep other controls
        # on the legacy threshold so large control pages cannot fill it.
        limit = self.gossip_window + 64*1024 if kind in ('hello','hello-ack','heartbeat','frontier','need') and self.hello_sent and self.hello_received else WINDOW
        if self._receiving_retired or ch is None or ch.readyState!='open' or ch.bufferedAmount > limit:
            return False
        # SCTP delivery is ordered, but a failed first send must never be
        # followed by a heartbeat or inventory before the signed hello.
        # Importantly, sending OUR HELLO does not tell us whether the remote
        # peer belongs to our live epoch, a certified generation bridge, or an
        # owner-attested, read-only Genesis bootstrap session.  Sending a
        # generation/snapshot/inventory control before receiving and verifying
        # THEIR HELLO can queue a cross-Genesis frame *behind* our HELLO.
        # The receiver then correctly rejects the forbidden frame and closes
        # the only channel that could transfer the attested Genesis.  Defer
        # all non-heartbeat controls until the remote HELLO has been validated.
        if kind not in ('hello','heartbeat') and not self.hello_received:
            return False
        if self.bootstrap_only and kind not in ('hello','heartbeat','genesis-request'):
            return False  # Read-only bootstrap path; never send a model delta.
        if self.bridge_only and kind not in ('hello','heartbeat','generation-auto-roster',
                'generation-head','generation-need','generation-wire',
                'generation-have','generation-snapshot-request',
                'generation-compact-have','generation-compact-snapshot-request',
                'generation-compact-delta-request',
                'generation-compact-head','generation-compact-need',
                'generation-carry-offer','generation-carry-need','generation-carry-chunk'):
            return False  # A signed v1 update must never cross epochs.
        if kind=='generation-compact-delta-request' and not self.remote_supports_delta_first:
            return False
        if kind != 'hello' and not self.hello_sent:
            if not self.control('hello',serves_snapshot=self.can_serve_snapshot, frontier_v1=True, aggregate_v1=True, wire_compress_v1=True, snapshot_tip_pages_v1=True, generation_v1=self.enable_generation, delta_first_v15048=self.enable_delta_first, critic_v78=True, trajectory_v82=True,
                    **({'generation_root':self.generation_root} if self.generation_root else {}),
                    **({'pub':self.public_key} if self.public_key else {}),
                    **self._bootstrap_hello()):
                return False
        self.counter+=1
        try:
            ch.send(encode_control({'type':kind,'peer':self.origin,'genesis':self.genesis,
                                    'counter':self.counter,**data},self.signer))
            if kind == 'hello':
                self.hello_sent=True
        except (ConnectionError, OSError, RuntimeError) as exc:
            self.last_error=detached_error(exc)
            # A transient SCTP backpressure error is not proof that ICE died.
            # Keep the link eligible for heartbeat-driven hello retry as long
            # as the DataChannel itself remains open.
            if ch.readyState!='open':
                self.connected.clear()
            return False
        return True

    def accept_snapshot_request(self, request_id: str) -> None:
        """Record a signed, authenticated request even if state SCTP is not ready."""
        if (not isinstance(request_id,str) or len(request_id)>32 or
            (request_id and not re.fullmatch(r'[a-f0-9]{16}',request_id))):
            raise PatchError('invalid snapshot request id')
        if self.snapshot_pending_id != request_id:
            self.snapshot_tx_stage=''
        self.snapshot_pending=True
        self.snapshot_pending_id=request_id
        print(f'SNAPSHOT RX REQUEST peer={self.remote} '
              f'state_channel={bool(self.snapshot_link and self.snapshot_link.connected.is_set())}',
              flush=True)
        self.control('snapshot-status', request_id=request_id,stage='accepted')

    def retry_missing(self, now: float) -> bool:
        """Round-robin signed NEED requests without retrying in-flight IDs at 3 Hz.

        An ACK-less NEED response might take seconds to serialize or cross a
        congested link. Sending the same 32-item page every 300 ms amplifies
        backpressure. Re-request only after a bounded cooldown; missing IDs
        still rotate fairly across thousands of origins. Failed control sends
        never mark IDs in flight.
        """
        if not self.connected.is_set() or not self.pending or now < self.next_need_retry_at:
            return False
        # Bound request metadata by the existing bounded pending set, and
        # remove bookkeeping for events already durably applied.
        for key in list(self.need_in_flight):
            if key not in self.pending:
                self.need_in_flight.pop(key, None)
        ordered=sorted(self.pending)
        offset=self.need_cursor % len(ordered)
        rotated=ordered[offset:]+ordered[:offset]
        page=[key for key in rotated
              if now-self.need_in_flight.get(key,float('-inf'))>=NEED_IN_FLIGHT_RETRY_SECONDS][:REQUEST_PAGE]
        if not page:
            self.next_need_retry_at=now+0.3
            return False
        success=self.control('need',events=[list(item) for item in page])
        if success:
            for key in page:
                self.need_in_flight[key]=now
            self.need_cursor=(offset+len(page))%len(ordered)
        self.next_need_retry_at=now+(0.3 if success else 0.2)
        return success

    def reconcile_frontiers(self, journal, *, budget: int = 512) -> int:
        """Detect holes (including old gaps below the highest local seq).

        A scan continues across ticks and wraps, so missing events cannot
        starve behind a long history or a frequently reconnected channel.
        Only an authenticated signed advertisement supplies the upper bound.
        """
        if not self.remote_frontiers or len(self.pending) >= FRONTIER_PENDING_LIMIT:
            return 0
        origins=sorted(self.remote_frontiers)
        # Cycle origins as well as sequences. Otherwise a 256-entry budget
        # repeatedly scans the first origin and STARVES all other origins.
        start=self.frontier_origin_cursor%len(origins)
        found=0
        for i in range(min(4,len(origins))):
            if budget <= 0 or len(self.pending) >= FRONTIER_PENDING_LIMIT:
                break
            origin=origins[(start+i)%len(origins)]
            high=self.remote_frontiers[origin]
            first=self.frontier_cursors.get(origin,1)
            if first>high:first=1
            last=min(high,first+63,first+budget-1)
            missing=journal.missing_range(origin,first,last)
            for key in missing:
                if len(self.pending)>=FRONTIER_PENDING_LIMIT:break
                if key not in self.pending:
                    self.pending.add(key)
                    found+=1
            budget-=last-first+1
            self.frontier_scanned+=last-first+1
            self.frontier_cursors[origin]=1 if last==high else last+1
        self.frontier_origin_cursor=(start+min(4,len(origins)))%len(origins)
        if found:
            self.ready=False
            # Retry right now when a signed frontier first reveals gaps.
            self.next_need_retry_at=0.0
        return found

    def queue_requested_events(self, identities) -> None:
        """Remember authenticated, bounded NEED requests until delivered.

        Never discard the suffix of a 32-event request merely because the
        ordinary three-slot broadcast queue was full when the control arrived.
        An old request is safe to retry: every event is content addressed.
        """
        for origin, seq in identities:
            key=(origin,seq)
            if key in self.requested_events:
                continue
            if len(self.requested_events) >= REQUEST_BACKLOG_LIMIT:
                self.request_backlog_overflow += 1
                break  # sender will retry via periodic inventory/need
            self.requested_events[key] = None

    def try_enqueue(self, item):
        """All producers treat shared-budget rejection as retryable fanout."""
        try:
            self.outgoing.put_nowait(item)
            return True
        except asyncio.QueueFull:
            self.backpressure_drops += 1
            return False

    def _restore_demands(self, ids):
        # Requests arriving during an awaited read/send may have filled the
        # backlog. Prioritize the interrupted prefix without exceeding its cap.
        for ident in reversed(ids):
            if ident not in self.requested_events and len(self.requested_events)>=REQUEST_BACKLOG_LIMIT:
                self.requested_events.popitem(last=True)
                self.request_backlog_overflow += 1
            self.requested_events[ident]=None
            self.requested_events.move_to_end(ident,last=False)

    async def _pump(self):
        """One owned batch at a time; reserve before journal reads or packing."""
        priority_streak=0
        pacer=self.gossip_budget.link(bulk_rate('KCIA_PATCH_RATE_MIB',default='auto',
                        initial_mib=16.0,default_max_mib=64.0),peer=self.remote)
        self.gossip_pacer=pacer
        send_window=self.gossip_window
        log.info('PATCH BULK peer=%s initial_mib_s=%.1f max_mib_s=%.1f window_kib=%d burst_kib=%d',
                 self.remote,pacer.bytes_per_second/1048576,
                 getattr(pacer,'max_bytes_per_second',pacer.bytes_per_second)/1048576,
                 send_window//1024,256)
        last_tx_log=time.monotonic()
        # Capture this generation; a cancelled old pump must never send on
        # the replacement DataChannel while its worker is draining.
        channel=self._channel

        async def send(data, shared, *, count, repair, aggregate_stats=None):
            nonlocal last_tx_log
            self.sent.clear()
            conservative=pacer.conservative_rate
            timeout=max(600.0,60.0+len(data)/conservative*2)
            started=time.monotonic()
            digest=await shared.digest() if shared is not None else None
            transfer=asyncio.create_task(transmit(
                channel,data,max_bytes=self.max_bytes,signer=self.signer,
                pacer=pacer,known_digest=digest,
                compress=self.remote_supports_wire_compress and
                    os.environ.get('KCIA_WIRE_COMPRESSION','1')=='1',window=send_window))
            try:
                done,_=await asyncio.wait({transfer},timeout=timeout)
                if not done:
                    raise TimeoutError('signed gossip transfer deadline exceeded')
                sent_bytes=transfer.result()
            finally:
                if not transfer.done():
                    transfer.cancel()
                    # Repeated caller cancellation must not free the logical
                    # reservation while compression still holds the bytes.
                    await await_worker_boundary(asyncio.gather(transfer,return_exceptions=True))
                elif not transfer.cancelled():
                    transfer.exception()
            if sent_bytes is None:
                sent_bytes=len(data)
            now=time.monotonic()
            if now-last_tx_log>=5.0:
                log.info('PATCH TX peer=%s logical_mib=%.2f physical_mib=%.2f '
                         'saving_pct=%.1f paced_mib_s=%.2f observed_mib_s=%.2f',
                         self.remote,len(data)/1048576,sent_bytes/1048576,
                         100*(1-sent_bytes/max(1,len(data))),pacer.bytes_per_second/1048576,
                         sent_bytes/max(.001,now-started)/1048576)
                last_tx_log=now
            if aggregate_stats is not None:
                self.aggregate_sent_batches+=1
                self.aggregate_sent_events+=count
                self.aggregate_bytes_avoided+=aggregate_stats
            if repair:
                self.request_responses_sent+=count
                self.repair_sent_events+=count
                self.repair_sent_wire_bytes+=sent_bytes
            else:
                self.push_sent_events+=count
                self.push_sent_wire_bytes+=sent_bytes
            self.sent.set()

        async def one_batch():
            nonlocal priority_streak
            budget=self.send_budget
            owned=[]  # queue reservations survive dequeue, including packing
            demanded=[]  # removed IDs, restored on any interrupted phase
            repair_bytes=0
            scratch=0
            wires=[]
            repair=False

            async def read_next():
                nonlocal repair_bytes
                if not self.requested_events:
                    return False
                ident=next(iter(self.requested_events))
                # The production journal exposes exact indexed size without
                # fetching the BLOB. Older/test callbacks reserve worst case.
                size=(self.lookup_requested_event_size(*ident)
                      if self.lookup_requested_event_size is not None else self.max_bytes)
                if size is None or not 0 < size <= self.max_bytes:
                    self.requested_events.pop(ident,None)
                    return False
                if not budget.reserve_repair(size):
                    return False
                repair_bytes+=size
                self.requested_events.pop(ident,None)
                demanded.append(ident)
                if self.lookup_requested_event_async is not None:
                    # Cancelling a thread-backed read does not stop its RAM
                    # allocation; retain the reservation through its boundary.
                    wire=await await_worker_boundary(asyncio.ensure_future(
                        self.lookup_requested_event_async(*ident)))
                else:
                    wire=self.lookup_requested_event(*ident)
                if wire is None:
                    demanded.pop()
                    budget.release_repair(size)
                    repair_bytes-=size
                    return False
                if (not isinstance(wire,bytes) or not 0 < len(wire) <= size or
                        (self.lookup_requested_event_size is not None and len(wire)!=size)):
                    raise PatchError('journal NEED response exceeds indexed reservation')
                if len(wire)<size:
                    budget.release_repair(size-len(wire))
                    repair_bytes-=size-len(wire)
                wires.append(wire)
                return True

            def eligible(data):
                return data.startswith(b'FPEL1\0') and len(data)+4 < MAX_RAW_BYTES

            try:
                if (self.requested_events and self.lookup_requested_event is not None
                        and (priority_streak<8 or self.outgoing.empty())):
                    repair=await read_next()
                    if repair:
                        priority_streak+=1
                        if self.remote_supports_aggregate and eligible(wires[0]):
                            for _ in range(2):
                                # Avoid fetching an extra oversize payload when
                                # its indexed length is already known.
                                if not self.requested_events:break
                                if self.lookup_requested_event_size is not None:
                                    size=self.lookup_requested_event_size(*next(iter(self.requested_events)))
                                    if size is None or sum(len(w)+4 for w in wires)+size+4>min(MAX_RAW_BYTES,self.max_bytes*8):break
                                if not await read_next():break
                                if (not eligible(wires[-1]) or sum(len(w)+4 for w in wires)>min(MAX_RAW_BYTES,self.max_bytes*8)):
                                    self._restore_demands([demanded.pop()])
                                    extra=wires.pop()
                                    budget.release_repair(len(extra));repair_bytes-=len(extra)
                                    del extra
                                    break
                if not repair:
                    if self.outgoing.empty():
                        return False
                    priority_streak=0
                    owned.append(self.outgoing.take())
                    wires.append(payload(owned[0]))
                    if self.remote_supports_aggregate and eligible(wires[0]):
                        while len(wires)<3 and not self.outgoing.empty():
                            nxt=payload(self.outgoing.peek())
                            if (not eligible(nxt) or sum(len(w)+4 for w in wires)+len(nxt)+4>min(MAX_RAW_BYTES,self.max_bytes*8)):
                                break  # leave the next wire in its original queue position
                            owned.append(self.outgoing.take());wires.append(nxt)
                        # Do not hold an uncharged peek reference during send.
                        nxt=None
                packed=None
                if len(wires)>1:
                    total=sum(map(len,wires))
                    # Budget the compressed bytearray and final bytes; fixed
                    # headroom covers headers and small codec scratch.
                    estimate=2*min(self.max_bytes,total+4*len(wires))+1048576
                    if budget.reserve_workspace(estimate):
                        scratch=estimate
                        try:
                            packed=await await_worker_boundary(asyncio.create_task(asyncio.to_thread(
                                pack_aggregate,wires,max_bytes=self.max_bytes)))
                        except (ValueError,PatchError):
                            packed=None
                    if packed is not None and len(packed)<total:
                        await send(packed,None,count=len(wires),repair=repair,
                                   aggregate_stats=total-len(packed))
                        demanded.clear()
                        return True
                # If compression gives no benefit, send the owned originals in
                # order. They remain accounted even while another send awaits.
                packed=None
                if scratch:
                    budget.release_workspace(scratch);scratch=0
                if repair:
                    # Retain the legacy demand fairness boundary: send one,
                    # requeue the remaining IDs, not a backlog of raw bytes.
                    self._restore_demands(demanded[1:]);del demanded[1:]
                    while len(wires)>1:
                        extra=wires.pop();budget.release_repair(len(extra));repair_bytes-=len(extra)
                        del extra
                    await send(wires[0],None,count=1,repair=True)
                    demanded.clear()
                else:
                    for item,wire in zip(owned,wires):
                        await send(wire,item if isinstance(item,SharedWire) else None,count=1,repair=False)
                return True
            finally:
                if demanded and self._channel is channel and not self._receiving_retired:
                    self._restore_demands(demanded)
                if scratch:budget.release_workspace(scratch)
                if repair_bytes:budget.release_repair(repair_bytes)
                for item in owned:self.outgoing.finish(item)
                # one_batch's frame dies before the next idle await.

        try:
            while self._channel is channel and not self._receiving_retired:
                if not self.hello_received or self.bridge_only or self.bootstrap_only:
                    await asyncio.sleep(.05)
                    continue
                if not await one_batch():
                    await asyncio.sleep(.05)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Keep a lightweight diagnosis, never a traceback retaining an
            # entire batch (including decompressed/aggregate bytes).
            if self._channel is channel and not self._receiving_retired:
                self.last_error=ConnectionError(f'{type(exc).__name__}: {exc}')
            log.warning('signed gossip transmit failed peer=%s error=%s: %s',
                        self.remote,type(exc).__name__,exc)
            if self._channel is channel and not self._receiving_retired:
                self.protocol_failure.set()
                self.link_closed.set()

    def _admit_completed_event(self, event: bytes) -> bool:
        """Limit queued full-event RAM, not merely the number of queue slots.

        A single large authenticated event is allowed even above the soft
        ceiling; repeated concurrent large payloads must use signed NEED
        recovery from the durable journal instead of piling up in memory.
        """
        queued_bytes=sum(len(w.data if isinstance(w, SharedWire) else w)
                         for w in self.incoming._queue if isinstance(w, (bytes, SharedWire)))
        if (self.incoming.full() or
            (queued_bytes and queued_bytes+len(event)>self.incoming_soft_bytes)):
            self.backpressure_drops += 1
            return False
        try:
            self.incoming.put_nowait(event)
        except asyncio.QueueFull:
            self.backpressure_drops += 1
            return False
        return True

    def _track_cancelled(self, task):
        if task is None:
            return
        self._old_send_tasks.add(task)
        def finished(done):
            self._old_send_tasks.discard(done)
            if not done.cancelled():
                done.exception()
        task.add_done_callback(finished)
        if not task.done():
            task.cancel()

    def _cancel_send(self):
        task,self._send_task=self._send_task,None
        self._track_cancelled(task)

    def _cancel_genesis_send(self):
        task,self.bootstrap_send_task=self.bootstrap_send_task,None
        self._track_cancelled(task)

    async def run(self):
        try:
            await super().run()
        finally:
            try:
                self.retire_receive(preserve_completed=True)
            finally:
                tasks=list(self._old_send_tasks)
                if self.snapshot_link is not None:
                    tasks.append(self.snapshot_link.wait_retired())
                if tasks:
                    await await_worker_boundary(asyncio.gather(*tasks,return_exceptions=True))

    def retire_receive(self, *, preserve_completed=False):
        # Invalidate callbacks first, even if closing a spool file fails.
        from contextlib import ExitStack
        self._receiving_retired = True
        receiver,self.bootstrap_receiver=self.bootstrap_receiver,None
        channel,self.bootstrap_channel=self.bootstrap_channel,None
        self.requested_events.clear()
        with ExitStack() as cleanup:
            if not preserve_completed:
                cleanup.callback(self.incoming.discard)
            if self._framer is not None:
                cleanup.callback(self._framer.close)
            if self.snapshot_link is not None:
                cleanup.callback(self.snapshot_link.retire)
            if channel is not None and channel.readyState!='closed':
                cleanup.callback(channel.close)
            if receiver is not None:
                cleanup.callback(receiver.close)
            cleanup.callback(self._cancel_genesis_send)
            cleanup.callback(self._cancel_send)
            cleanup.callback(self.outgoing.discard,retire=True)

    def _attach_channel(self, ch):
        if self._receiving_retired or self.stopped.is_set():
            ch.close()
            return
        if self._channel is ch:
            return
        previous=self._channel
        if self._channel is not ch:
            self.connected.clear()
            self._cancel_send()
            # Close the previous incomplete wire even if aiortc omits its
            # close callback after a replacement channel is attached.
            if self._framer is not None:
                self._framer.close()
        self._channel=ch
        if previous is not None and previous.readyState!='closed':
            previous.close()
        self.ready=False
        self.inventory_done=False
        self.link_closed.clear()
        opened_once=False
        # aiortc may deliver an incoming signed hello before the local open
        # callback fires. Initialize per-channel auth HERE, never in on_open.
        self.hello_sent=False
        self.hello_received=False
        self.verified_at=0.0
        self.snapshot_tip_latch=None
        self.snapshot_boundary_request_latch=None
        self.snapshot_offered_boundary=None
        self.snapshot_boundary_assembler.clear()
        self.remote_supports_snapshot_pages=False
        self.snapshot_status_latch=None
        self.latest_snapshot_tip_counter=-1
        # A newly attached SCTP generation is a fresh signed control stream.
        # Never process a delayed hello/status from the previous transport.
        while not self.controls.empty():
            self.controls.get_nowait()
        self.snapshot_pending=False
        self.snapshot_pending_id=''
        self.snapshot_tx_stage=''
        self.snapshot_remote_stage=''
        self.snapshot_remote_stage_at=0.0
        self.remote_can_serve_snapshot=False
        self.remote_supports_frontier=False
        self.remote_supports_aggregate=False
        self.remote_supports_wire_compress=False
        if self.snapshot_link is not None:
            self.snapshot_link.compress_outgoing=False
        self.remote_supports_generation=False
        self.remote_supports_critic=False
        self.remote_supports_rollout=False
        self.remote_supports_delta_first=False
        self.remote_genesis=None
        self.bridge_only=False
        self.bootstrap_only=False
        self.bootstrap_remote_attestation=None
        self.bootstrap_pending=False
        self.bootstrap_sent=False
        self.bootstrap_requested=False
        self.bootstrap_downloaded=None
        while not self.generation_controls.empty():
            self.generation_controls.get_nowait()
        # A new transport generation must be allowed to re-request missing
        # events immediately; the previous channel's NEEDs may be lost.
        self.need_in_flight.clear()
        self.requested_events.clear()
        self.remote_frontiers.clear()
        self.frontier_cursors.clear()
        self.inventory_cursor=0
        self.next_inventory_at=0.0
        self.next_frontier_at=0.0
        self.next_frontier_scan_at=0.0
        self.remote_counter=-1
        framer=FrameReceiver(self.max_bytes,self.verifier,receive_budget=self.receive_budget)
        self._framer=framer

        @ch.on('open')
        def on_open():
            nonlocal opened_once
            if self._channel is not ch or self._receiving_retired or opened_once or ch.readyState!='open':
                return
            opened_once=True
            self.connected.set()
            self.set_phase('datachannel-open')
            self.connected_since=time.monotonic()
            self._send_task=asyncio.create_task(self._pump())
            if not self.control('hello',serves_snapshot=self.can_serve_snapshot, frontier_v1=True, aggregate_v1=True, wire_compress_v1=True, snapshot_tip_pages_v1=True, generation_v1=self.enable_generation, delta_first_v15048=self.enable_delta_first, critic_v78=True, trajectory_v82=True, **({'generation_root':self.generation_root} if self.generation_root else {}), **({'pub':self.public_key} if self.public_key else {}),
                    **self._bootstrap_hello()):
                log.warning('signed hello initial send deferred peer=%s',self.remote)

        @ch.on('close')
        def on_close():
            framer.close()  # release the incomplete multi-MiB event buffer
            if self._channel is not ch or self._receiving_retired: return
            self.connected.clear()
            self.link_closed.set()
            if self.last_error is None:
                self.last_error=ConnectionError('signed patch DataChannel closed')
            self.set_phase('datachannel-closed')
            self.ready=False
            self.hello_sent=False
            self.hello_received=False
            self.verified_at=0.0
            self._cancel_send()
            self.outgoing.discard()

        @ch.on('message')
        def on_message(message):
            if self._channel is not ch or self._receiving_retired or self.stopped.is_set() or ch.readyState != 'open': return
            try:
                if isinstance(message,str) and message.startswith('FP-EXPERT1:'):
                    if self.verifier is None or not self.connected.is_set():
                        raise PatchError('expert frame before authenticated hello')
                    if self.expert_bridge is None:
                        raise PatchError('no expert handler configured')
                    self.expert_bridge.accept(message)
                elif isinstance(message,str) and '"_auth"' in message:
                    # Auto mode permits exactly one unauthenticated *claim*:
                    # a hello containing a key which must verify its own
                    # key-derived peer ID and the signature over this hello.
                    # All peers MUST authenticate their first control frame.
                    # Even a previously pinned verifier cannot turn a later
                    # heartbeat into a substitute for a signed hello.
                    proposed=json.loads(message)
                    new_verifier=None
                    if self.public_key is not None and self.verifier is None:
                        if proposed.get('type')!='hello' or proposed.get('peer')!=self.remote:
                            raise HandshakeError('signed hello required before other control traffic; update BOTH peers')
                        from .roomid import identity_from_public_b64
                        new_verifier=identity_from_public_b64(proposed.get('pub'),self.remote)
                        decoded=decode_control(message,new_verifier,False)
                    else:
                        decoded=decode_control(message,self.verifier,self.unsafe)
                    if not self.hello_received and decoded.get('type') != 'hello':
                        raise HandshakeError('signed hello required before '+str(decoded.get('type'))+'; update BOTH peers')
                    if decoded.get('peer') != self.remote:
                        raise HandshakeError('HELLO PEER ID MISMATCH (room peer identity differs from signed frame)')
                    if not self.hello_received:
                        if decoded.get('genesis') != self.genesis:
                            # Certified epoch bridging takes precedence over
                            # original-Genesis import. After a successful owner
                            # import, the peer already has the canonical root
                            # but may still be behind the founder's live epoch.
                            # Treating that case as another bootstrap causes an
                            # endless re-import/restart loop. Epoch update
                            # messages remain subject to their certificate
                            # checks; the owner Genesis file is not a license
                            # to accept cross-epoch training events.
                            if (decoded.get('type')=='hello' and self.enable_generation
                                    and self.generation_root is not None
                                    and decoded.get('generation_v1') is True
                                    and decoded.get('generation_root') == self.generation_root):
                                self.bridge_only=True
                            elif (decoded.get('type')=='hello' and self.bootstrap_manifest is not None
                                    and decoded.get('genesis_bootstrap_v1') is True
                                    and decoded.get('room_manifest_sha256')==self.bootstrap_manifest):
                                proof=decoded.get('owner_genesis_attestation')
                                if self.bootstrap_destination is not None and proof is not None:
                                    from .genesis_autosync_v1509 import validate_attestation
                                    try:
                                        validate_attestation(proof,
                                            manifest=self.bootstrap_manifest_data,
                                            room=self.bootstrap_room,
                                            genesis_input=self.bootstrap_genesis_input,
                                            max_bytes=self.bootstrap_max_bytes,
                                            announced_genesis=decoded.get('genesis'),
                                            announced_generation_root=decoded.get('generation_root'),
                                            announced_generation_v1=decoded.get('generation_v1') is True)
                                    except PatchError as exc:
                                        raise HandshakeError('GENESIS MISMATCH: '+str(exc)) from exc
                                    self.bootstrap_remote_attestation=proof
                                elif self.bootstrap_source is None:
                                    raise HandshakeError('GENESIS MISMATCH: peer lacks owner-attested bootstrap')
                                self.bootstrap_only=True
                                log.info('GENESIS AUTO-SYNC: signed HELLO accepted in read-only bootstrap mode peer=%s',self.remote)
                            else:
                                raise HandshakeError('GENESIS MISMATCH: different model or unverified generation root')
                        self.remote_genesis=decoded.get('genesis')
                    elif decoded.get('genesis') != self.remote_genesis:
                        raise HandshakeError('peer changed genesis inside an authenticated connection')
                    if self.bootstrap_only and decoded.get('type') not in ('hello','heartbeat','genesis-request'):
                        # Never accept patch, inventory, epoch or snapshot data
                        # from a peer with a different active training genesis.
                        # Keep fail-closed semantics for truly noncompliant
                        # peers. Expose only the bounded frame kind in logs.
                        kind=str(decoded.get('type',''))[:64]
                        raise HandshakeError(
                            f'cross-genesis training control forbidden during bootstrap: {kind}')
                    if self.bridge_only and decoded.get('type') not in (
                            'hello','heartbeat','generation-auto-roster','generation-head','generation-need',
                            'generation-wire','generation-have','generation-snapshot-request',
                            'generation-compact-head','generation-compact-need',
                            'generation-compact-have','generation-compact-snapshot-request',
                'generation-compact-delta-request',
                            'generation-carry-offer','generation-carry-need',
                            'generation-carry-chunk'):
                        raise PatchError('cross-generation v1 traffic forbidden')
                    if type(decoded.get('counter')) is not int or decoded['counter']<=self.remote_counter:
                        raise PatchError('replayed/out-of-order control counter')
                    if decoded.get('type')=='hello':
                        if self.public_key is not None:
                            # Authenticate the self-certified key even if an
                            # old verifier for this peer was loaded from disk.
                            from .roomid import identity_from_public_b64
                            pub_verifier=identity_from_public_b64(decoded.get('pub'),self.remote)
                            pub_verifier(proposed['_auth'])
                            if self.on_authenticated is not None:
                                self.on_authenticated(self.remote,decoded['pub'],pub_verifier)
                        self.hello_received=True
                        # Capability negotiation preserves compatibility with
                        # older v3 peers that do not understand 'frontier'.
                        self.remote_supports_critic = decoded.get('critic_v78') is True
                        self.remote_supports_rollout = decoded.get('trajectory_v82') is True
                        self.remote_supports_frontier = decoded.get('frontier_v1') is True
                        self.remote_supports_aggregate = decoded.get('aggregate_v1') is True
                        self.remote_supports_wire_compress = decoded.get('wire_compress_v1') is True
                        if self.snapshot_link is not None:
                            self.snapshot_link.compress_outgoing = (self.remote_supports_wire_compress
                                and os.environ.get('KCIA_WIRE_COMPRESSION','1')=='1')
                        self.remote_supports_snapshot_pages = decoded.get('snapshot_tip_pages_v1') is True
                        self.remote_supports_generation = self.enable_generation and decoded.get('generation_v1') is True
                        self.remote_supports_delta_first = bool(self.enable_delta_first and self.remote_supports_generation and decoded.get('delta_first_v15048') is True)
                        if self.bridge_only and (not self.remote_supports_generation
                                or decoded.get('generation_root')!=self.generation_root):
                            raise HandshakeError('unauthenticated generation bridge')
                        self.last_authenticated_at = time.monotonic()
                        log.info('SIGNED HELLO OK peer=%s%s',self.remote,
                                 ' bootstrap-only' if self.bootstrap_only else '')
                    if new_verifier is not None:
                        self.verifier=new_verifier
                        framer.verifier=new_verifier
                    self.remote_counter=decoded['counter']
                    self.verified_at=time.monotonic()
                    if decoded.get('type') in ('hello','heartbeat'):
                        # Trusted only AFTER signature and key-derived identity
                        # verification. Ignore untrusted/missing legacy flags.
                        self.remote_can_serve_snapshot = decoded.get('serves_snapshot') is True
                    if self.phase != 'authenticated':
                        self.set_phase('authenticated')
                    if decoded.get('type')=='hello' and self.bootstrap_only and self.bootstrap_remote_attestation:
                        # Request only AFTER authenticating remote key and owner
                        # signature; retries are allowed on reconnect.
                        if self.control('genesis-request'):
                            self.bootstrap_requested=True
                    if decoded.get('type')=='genesis-request' and self.bootstrap_only:
                        if self.bootstrap_source is None:
                            raise HandshakeError('Genesis request sent to a peer without owner authority')
                        self.bootstrap_pending=True
                        self._maybe_send_genesis()
                        return
                    # NEED does not depend on model/GPU operations. Servicing
                    # it via the bounded trainer control queue used to silently
                    # drop legitimate retransmission requests under pressure.
                    # Accept the entire authenticated request immediately.
                    if decoded.get('type')=='need':
                        self.queue_requested_events(validated_need(decoded.get('events')))
                        self.need_received+=1
                        return
                    if decoded.get('type')=='frontier':
                        maxima=validated_frontiers(decoded.get('heads'))
                        for origin,seq in maxima.items():
                            if (origin not in self.remote_frontiers and
                                len(self.remote_frontiers) >= FRONTIER_KNOWN_ORIGINS_LIMIT):
                                raise PatchError('remote frontier origin budget exceeded')
                            self.remote_frontiers[origin]=max(
                                seq,self.remote_frontiers.get(origin,0))
                        return
                    if decoded.get('type') in ('generation-head','generation-need','generation-wire',
                           'generation-have','generation-snapshot-request',
                           'generation-compact-head','generation-compact-need',
                           'generation-compact-have','generation-compact-snapshot-request',
                'generation-compact-delta-request',
                           'generation-carry-offer','generation-carry-need',
                           'generation-carry-chunk'):
                        if not self.remote_supports_generation:
                            raise PatchError('generation frame without mutual negotiated capability')
                        fields={k:v for k,v in decoded.items() if k not in ('type','peer','genesis','counter','v')}
                        if decoded['type']=='generation-compact-delta-request' and not self.remote_supports_delta_first:
                            raise PatchError('unnegotiated delta-first frame')
                        if decoded['type'].startswith('generation-carry-'):
                            from .epoch_carry_gossip_v53 import validate_carry_control
                            validate_carry_control(decoded['type'],fields)
                        else:
                            from .live_generation_transport import validate_control
                            validate_control(decoded['type'],fields)
                        # Critical state changes bypass the ordinary queue; never
                        # silently drop certified generation evidence. Retries via
                        # anti-entropy recover overflow after reconnect.
                        self.generation_controls.put_nowait((decoded['type'],fields))
                        return
                    if decoded.get('type')=='snapshot-tip-page':
                        if (self.snapshot_request_id and decoded.get('request_id') != self.snapshot_request_id):
                            return  # Obsolete signed offer from an earlier request.
                        assembled=self.snapshot_boundary_assembler.accept(decoded)
                        if assembled is not None:
                            self.snapshot_tip_latch=assembled
                        return
                    if decoded.get('type')=='snapshot-boundary-request':
                        # The request is signed/authenticated by the same HELLO
                        # pin as normal controls, but may never cause a fresh
                        # arbitrary boundary to be invented.
                        digest=decoded.get('manifest_sha256')
                        if (not isinstance(digest,str) or
                            re.fullmatch('[a-f0-9]{64}',digest) is None or
                            self.bridge_only or self.bootstrap_only):
                            raise PatchError('invalid snapshot boundary retry request')
                        self.snapshot_boundary_request_latch=decoded
                        return
                    if decoded.get('type')=='snapshot-tip' and self.controls.full():
                        # Snapshot boundaries are non-droppable: when the
                        # trainer falls behind, coalesce the latest signed
                        # tip separately rather than tearing down good RTC.
                        # The ordinary non-full path remains FIFO-compatible.
                        self.snapshot_tip_latch=decoded
                        return
                    if decoded.get('type') == 'snapshot-status' and self.controls.full():
                        # Only the latest status for OUR outstanding request
                        # matters. A paused trainer must not cause an otherwise
                        # valid snapshot provider to reconnect repeatedly.
                        if decoded.get('request_id') == self.snapshot_request_id:
                            self.snapshot_status_latch=decoded
                        else:
                            self.control_overflow_drops+=1
                        return
                    # Control-channel ACK and durable in-memory request latch
                    # must not wait for a GPU training step to finish. Handling
                    # the request here does NOT read or mutate model weights;
                    # snapshot export is scheduled later in the training loop.
                    if decoded.get('type')=='snapshot-request':
                        self.accept_snapshot_request(decoded.get('request_id',''))
                    # Reject unsupported signed types at the link boundary.
                    # Otherwise an unknown control enters the ordinary FIFO
                    # and `read_peer_events()` raises an uncaught PatchError,
                    # terminating the *entire* trainer, not just this peer.
                    # Keep this list aligned with the handled elastic FIFO
                    # kinds below. Do not silently ignore unknown traffic.
                    if decoded.get('type') not in (
                            'hello','hello-ack','heartbeat','inventory','need',
                            'epoch-v2-wire','snapshot-request','snapshot-status',
                            'snapshot-tip','generation-auto-roster',
                            'critic-frontier','critic-need',
                            'trajectory-frontier','trajectory-need'):
                        raise PatchError('unsupported elastic control type: '
                                         + str(decoded.get('type'))[:64])
                    # The signature has already been checked and verified_at
                    # refreshed. During a long GPU step, the application-level
                    # queue can fill with redundant keepalives. Dropping a
                    # redundant heartbeat is safer than closing a valid SCTP
                    # connection due to QueueFull; never drop state-changing
                    # controls (inventory, need, snapshot, hello).
                    if self.controls.full():
                        # These frames are periodically regenerated (or need
                        # requests retried). Closing an authenticated DTLS
                        # link because its small control queue is temporarily
                        # full creates a reconnect storm under 8+ peers.
                        if decoded.get('type') in ('heartbeat','inventory','hello-ack','hello','snapshot-request','snapshot-status','epoch-v2-wire','critic-frontier','trajectory-frontier'):
                            self.backpressure_drops+=1
                            return
                        # Snapshot controls are NOT silently dropped. A fresh
                        # snapshot request / status must be retried instead.
                        raise PatchError('critical control queue saturated')
                    self.controls.put_nowait(decoded)
                else:
                    if not self.hello_received:
                        raise PatchError('data received before authenticated hello')
                    if self.bridge_only:
                        raise PatchError('cross-generation signed data frame forbidden')
                    event=framer.feed(message)
                    if event is not None:
                        self._admit_completed_event(event)
            except (PatchError,ValueError,asyncio.QueueFull,TypeError,RuntimeError,OSError,KeyError) as e:
                if not self.hello_received and not isinstance(e,HandshakeError):
                    e=HandshakeError('SIGNED HELLO FAILED: '+str(e))
                framer.close()  # never retain rejected half-deliveries
                self.last_error=detached_error(e)
                log.warning('SIGNED HELLO / peer frame rejected peer=%s phase=%s reason=%s',self.remote,self.phase,e)
                self.protocol_failure.set()  # wake signaling receive loop now, not in 120s
                ch.close()

        # An incoming aiortc DataChannel may ALREADY be open when our
        # RTCPeerConnection datachannel callback receives it. Its 'open' event
        # will not fire again. Initialize authenticated handshake immediately.
        if ch.readyState == 'open':
            on_open()


class PresenceHysteresis:
    """Debounce disappearing group members, without delaying new joins.

    Presence is a signaling hint, NOT evidence that an authenticated SCTP
    channel has died. Suppress transient `group-peer-left` / `group-peer-joined`
    flapping while keeping the *same* membership set used for bounded overlay
    calculations. That preserves its maximum-degree guarantee.
    """

    def __init__(self, grace_seconds: float = 20.0):
        self.grace_seconds = float(grace_seconds)
        self.last_seen: dict[str, float] = {}

    def observe(self, current: set[str], now: float, *, online: bool) -> set[str]:
        if online:
            for peer in current:
                self.last_seen[peer] = now
            for peer, seen in list(self.last_seen.items()):
                if peer not in current and now - seen >= self.grace_seconds:
                    del self.last_seen[peer]
        # During a signaling outage last known peers are kept for direct
        # WebRTC; they are dropped when an authoritative roster is stable.
        return set(self.last_seen)


@dataclass
class PeerSlot:
    peer: str
    room: str
    key_path: Path|None
    node: ElasticNode|None = None
    task: asyncio.Task|None = None
    retry_after: float = 0.0
    started_at: float = 0.0
    retries: int = 0
    disabled: bool = False
    stable_since: float = 0.0
    blocked_reason: str = ''
    heartbeat_warned: bool = False
    retiring: asyncio.Task | None = None
    retry_path: RetryPath = field(default_factory=RetryPath)


async def send_snapshot_boundary(node, manifest_sha, inventory_sha, count, cutoffs, *, timeout=60.0):
    """Offer an authenticated boundary, in signed pages if necessary.

    Serializes pages over the existing ordered SCTP control DataChannel, never
    enqueues all pages into a bounded control queue. On backpressure retry the
    *same* page with fresh signed counter. Abort on connection/request turnover.
    """
    validate_cutoffs(cutoffs)
    # Preserve the v25 one-frame format for old peers when it actually fits.
    if len(cutoffs) <= 32:
        try:
            if node.control('snapshot-tip',manifest_sha256=manifest_sha,
                            inventory_sha256=inventory_sha,events=count,cutoffs=cutoffs):
                return True
        except PatchError as exc:
            if 'oversized' not in str(exc):
                raise
    if not node.remote_supports_snapshot_pages:
        raise PatchError('snapshot-tip paging requires an upgraded peer; update both participants')
    request_id = node.snapshot_pending_id
    transport = node._channel
    deadline = time.monotonic() + timeout
    for part in boundary_pages(manifest_sha, inventory_sha, count, cutoffs, request_id):
        while True:
            if (node._channel is not transport or transport is None or
                transport.readyState != 'open' or node.snapshot_pending_id != request_id):
                return False
            if node.control('snapshot-tip-page', **part):
                break
            if time.monotonic() >= deadline:
                return False
            await asyncio.sleep(.025)
    return True


async def service_snapshot_requests(slots, *, source_allowed: bool, send_snapshot, now: float):
    """Drain authenticated snapshot requests, including ones received before state open.

    An ACK is not proof of delivery. A request remains pending until the
    manifest has been queued for transfer, so a channel-opening race or
    transient backpressure cannot permanently strand a cold joiner.
    """
    for slot in list(slots.values()):
        node=slot.node
        if node is None or not node.snapshot_pending or slot.disabled:
            continue
        channel_ready=bool(node.snapshot_link and node.snapshot_link.connected.is_set())
        if source_allowed and channel_ready and node.verified_at > 0:
            try:
                if await send_snapshot(slot):
                    node.snapshot_pending=False
            except Exception as exc:
                node.last_error=detached_error(exc)
                node.protocol_failure.set()
                print(f'SNAPSHOT SEND FAILED peer={slot.peer}: '
                      f'{type(exc).__name__}: {exc}',flush=True)
        elif now-node.snapshot_tx_last_report > 5:
            stage='source-not-ready' if not source_allowed else 'waiting-state-channel'
            node.control('snapshot-status',request_id=node.snapshot_pending_id,stage=stage)
            print(f'SNAPSHOT SEND PENDING peer={slot.peer} stage={stage}',flush=True)
            node.snapshot_tx_last_report=now


def read_roster(path: Path, myself: str) -> dict[str, tuple[str,Path|None]]:
    data=json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data,dict) or len(data)>255:
        raise ValueError('roster file must be object of <=255 peers')
    result={}
    for peer,rec in data.items():
        if not PEER_ID.fullmatch(peer) or peer==myself or not isinstance(rec,dict):
            raise ValueError('invalid roster peer')
        if set(rec)-{'room','public_key'}:
            raise ValueError('unknown roster peer key')
        room=rec.get('room')
        if not isinstance(room,str) or not 16<=len(room)<=64 or not re.fullmatch(r'[A-Za-z0-9_-]+',room):
            raise ValueError('room must be 16-64 ASCII characters')
        key=rec.get('public_key')
        if key is not None and not isinstance(key,str):
            raise ValueError('public_key must be path or omitted in unsafe test mode')
        result[peer]=(room, Path(key) if key else None)
    return result


async def run_step_offloop(run_step, model, adapter, optimizer, batch_iter, args, *, supplied_batch=None, prefetch=None, on_batch=None):
    """Run both dataset fetch and optimization off the WebRTC event loop.

    Remote Parquet streaming legitimately issues repeated HTTP 302/206 requests.
    Report *which* operation is taking time, rather than treating individual
    HTTP requests as an infinite reconnect loop. Never abandon a still-running
    ``next(batch_iter)`` and start a second one: Python cannot cancel that
    blocking worker thread, and concurrent iteration would corrupt the stream.
    """
    stage={'name':'data-fetch', 'since':time.monotonic()}
    started=stage['since']
    def fetch_batch():
        try:
            return next(batch_iter) if supplied_batch is None else supplied_batch
        except StopIteration as exc:
            raise RuntimeError('training dataset exhausted; configure repetition or finite rounds') from exc

    async def worker():
        # Remote HF dataset I/O is independent of Metal. Never hold the single
        # GPU worker hostage while a streaming HTTP request blocks.
        batch=(await prefetch.get() if prefetch is not None and supplied_batch is None
               else await await_worker_boundary(asyncio.create_task(asyncio.to_thread(fetch_batch))))
        fetched=time.monotonic()
        if fetched-started >= 5:
            print(f'DATA BATCH READY fetch_s={fetched-started:.1f}',flush=True)
        stage.update(name='model-step',since=fetched)
        # Every text path uses the effective runtime cap. The v150.31 MPS
        # recovery may lower it after this batch was prefetched.
        from .mps_memory_v15031 import cap_text_batch
        limit=getattr(args,'max_length',None)
        if isinstance(batch,dict) and limit is not None:
            batch=cap_text_batch(batch, int(limit),
                                 str(getattr(args,'hf_task','causal-lm')))
        ids=batch.get('input_ids') if isinstance(batch,dict) else None
        if args is not None and isinstance(ids,torch.Tensor) and ids.ndim==2:
            args._kcia_last_batch_tokens=int(ids.shape[-1])
            mask=batch.get('attention_mask')
            args._kcia_last_valid_tokens=(int(mask.sum().item())
                if isinstance(mask,torch.Tensor) and mask.shape==ids.shape
                else None)
            if not getattr(args,'_kcia_context_first_observed',False):
                args._kcia_context_first_observed=True
                print(f'KCIA CONTEXT FIRST BATCH effective_max_tokens={limit} '
                      f'batch_tokens={args._kcia_last_batch_tokens} '
                      f'valid_tokens={args._kcia_last_valid_tokens}',flush=True)
        if on_batch is not None:
            on_batch(batch)
        # Overlap fetching one next batch with this GPU/CPU optimizer step.
        # The fallback remains strictly sequential in distributed Critic mode.
        if prefetch is not None and supplied_batch is None:
            prefetch.start()
        return await model_task(run_step,model,adapter,optimizer,batch,args,
                                device=execution_device(args),model=model)

    # One in-flight iterator operation, even while the application reports
    # slow network requests. wait() does not cancel the underlying task.
    from .mps_runtime_v91 import model_task, execution_device, await_worker_boundary
    report_seconds=float(getattr(args,'data_wait_report_seconds',15.0))
    task=asyncio.create_task(worker(),name='kcia-data-and-model-step')
    try:
        if report_seconds <= 0:
            return await asyncio.shield(task)
        while True:
            done,_=await asyncio.wait({task},timeout=report_seconds)
            if done:
                return task.result()
            elapsed=time.monotonic()-stage['since']
            print(f'DATA WAIT stage={stage["name"]} seconds={elapsed:.1f} '
                  f'network_stream={stage["name"] == "data-fetch"} '
                  f'peer={getattr(args,"peer_id",None) or "standalone"}',flush=True)
    except asyncio.CancelledError:
        # asyncio.wait does not cancel its input task. Drain a running fetch
        # or model mutation before allowing the trainer to release ownership.
        if not task.done():
            task.cancel()
        try:
            await await_worker_boundary(task)
        except asyncio.CancelledError:
            pass
        raise


@guard_startup
async def train_elastic(args, *, load_model:Callable, training_batches:Callable, run_step:Callable):
    """Train regardless of absent peers; signed event gossip eventually reconciles.

    This is asynchronous additive model-delta SUM, not synchronized FedSum.
    No consensus under network partition: peers can temporarily diverge.
    """
    startup = startup_scope()
    from .mps_runtime_v91 import model_task, execution_device
    from .mps_policy_v92 import guard_training_devices
    from .release_provenance_v15116 import emit_runtime_source_status
    emit_runtime_source_status()
    # Never start another trainer while an offline checkpoint retirement has
    # temporarily moved effective manifests/shards into quarantine.
    from .checkpoint_retention_v15059 import assert_no_pending_retention
    assert_no_pending_retention(args.journal)
    # Accept/cancel queued EVAL even during slow model bootstrap.
    from .live_eval import LiveEvalService
    live_eval = LiveEvalService.from_environment(args)
    if live_eval is not None:
        def abort_live_eval():
            try:
                live_eval.close()
            finally:
                args._live_eval_service = None
        startup.defer("live eval", abort_live_eval, priority=80)
    # Set per-worker ICE preferences before constructing any PatchNode.
    # Production GUI defaults to the verified auto candidate selection.
    if getattr(args,'turn_transport',None) is not None:
        os.environ['KCIA_TURN_TRANSPORT']=args.turn_transport
    if getattr(args,'relay_only',None) is not None:
        os.environ['KCIA_FORCE_TURN_RELAY']='1' if args.relay_only else '0'
    snapshot_priority=getattr(args,'snapshot_priority',None)
    if snapshot_priority is not None:
        os.environ['KCIA_SNAPSHOT_PRIORITY']='1' if snapshot_priority=='snapshot' else '0'
    min_publish=getattr(args,'min_publish_steps',0)
    if type(min_publish) is not int or not 0 <= min_publish <= 10000:
        raise ValueError('--min-publish-steps must be 0..10000')
    if min_publish:
        args.local_steps=max(args.local_steps,min_publish)
    if (type(getattr(args,'diloco_inner_steps',0)) is not int or
            not 0 <= getattr(args,'diloco_inner_steps',0) <= 8192):
        raise ValueError('--diloco-inner-steps must be 0..8192')
    if getattr(args,'diloco_inner_steps',0):
        args.local_steps=max(args.local_steps,args.diloco_inner_steps)
    fraction=getattr(args,'partial_loha_fraction',1.0)
    if not isinstance(fraction,(int,float)) or not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError('--partial-loha-fraction must be in (0,1]')
    half_life=getattr(args,'staleness_half_life_events',0.0)
    if not isinstance(half_life,(int,float)) or not math.isfinite(half_life) or half_life < 0:
        raise ValueError('--staleness-half-life-events must be >=0')
    args.diloco_inner_steps=getattr(args,'diloco_inner_steps',0)
    args.partial_loha_fraction=fraction
    args.staleness_half_life_events=half_life
    from .large_event_budget_v15020 import event_limit_bytes
    args._effective_patch_bytes=event_limit_bytes(args.max_patch_mb)
    print(f'KCIA SCALABLE SYNC patch_admission_mib={args._effective_patch_bytes/1024**2:.0f} '
          f'partial_loha={fraction:.3g} diloco_inner_steps={args.diloco_inner_steps} '
          f'staleness_half_life={half_life:g}; RAM headroom protected',flush=True)
    if (not math.isfinite(getattr(args,'bandit_wire_cost',.08)) or
        not 0 <= getattr(args,'bandit_wire_cost',.08) <= 10 or
        not math.isfinite(getattr(args,'bandit_exploration',.04)) or
        not 0 <= getattr(args,'bandit_exploration',.04) <= 1):
        raise ValueError('invalid WAN online bandit settings')
    print('KCIA GUI WAN policy: publish_floor=%d snapshot_priority=%s '
          'turn_transport=%s relay_only=%s' % (
              min_publish, snapshot_priority or ('snapshot' if os.environ.get('KCIA_SNAPSHOT_PRIORITY')=='1' else 'training'),
              os.environ.get('KCIA_TURN_TRANSPORT','auto'),
              os.environ.get('KCIA_FORCE_TURN_RELAY','0')),flush=True)
    guard_training_devices(args)
    # Device placement is a LOCAL runtime preference, not an immutable room
    # objective. Report effective Actor placement before any HF downloads.
    from .cli import resolve_device
    actor_device = resolve_device(getattr(args, 'device', 'auto'))
    # Allocate trainer-only CPU/GPU quotas before the first model load.
    # Limits are local preferences; they NEVER modify the signed room manifest.
    from .participant_resources import ResourceGuard, ResourcePolicy, ResourceBudgetExceeded
    resource_guard = ResourceGuard(ResourcePolicy(
        max_cpu_threads=getattr(args,'resource_cpu_threads',4),
        max_memory_gib=getattr(args,'resource_max_memory_gib',0.),
        gpu_memory_fraction=getattr(args,'resource_gpu_fraction',.8),
        max_training_minutes=0.))
    resource_guard.configure(device=str(actor_device),torch_module=torch)
    print(f'KCIA RESOURCE GUARD cpu_threads={resource_guard.effective_cpu_threads} '
          f'ram_budget_gib={resource_guard.max_rss_bytes/1024**3:.2f} '
          f'gpu_fraction={resource_guard.policy.gpu_memory_fraction} '
          'active_training_minutes=unlimited',flush=True)
    reward_device = (getattr(args,'reward_model_device','cpu')
                     if getattr(args,'ppo_reward',None)=='hf_model' else 'not-used')
    critic_device = (getattr(args,'critic_hf_device','cpu')
                     if getattr(args,'critic_kind',None)=='hf' else 'actor-local')
    print('KCIA COMPUTE DEVICE actor=%s reward=%s critic=%s mps_sampler=%s' % (
        actor_device,reward_device,critic_device,
        'gpu-native-with-fallback' if str(actor_device).startswith('mps') else 'non-mps'),
        flush=True)
    if args.trust_remote_code or args.factory_file or args.allow_legacy_bin:
        raise PermissionError('Network-enabled training forbids untrusted Python/pickle. Train in offline sandbox.')
    if args.resume: raise ValueError('resume local .fpatch not compatible with elastic updates')
    if not args.state_base and not getattr(args,'streaming_base',False) and not getattr(args,'sharded_base_manifest',None):
        raise ValueError('elastic needs --state-base, --sharded-base-manifest, or --streaming-base as immutable common genesis')
    if args.grad_accum<1 or args.local_steps<1 or args.rounds<0 or getattr(args,'durable_every',0)<0 or not 1<=getattr(args,'working_save_every',10)<=10000 or not 1<=getattr(args,'inbound_queue',32)<=256:
        raise ValueError('bad training step settings')
    if (args.max_journal_gb < 0 or args.peer_timeout <= args.heartbeat_interval or
        args.sync_timeout < 0 or args.inventory_interval <= 0 or
        args.inventory_cycle <= 0 or args.checkpoint_every < 0):
        raise ValueError('invalid elastic liveness, journal or checkpoint settings')
    if not 1 <= getattr(args,'expected_peers',2) <= 4096:
        raise ValueError('--expected-peers must be 1..4096')
    if getattr(args,'max_sync_steps',64) < 1:
        raise ValueError('--max-sync-steps must be positive')
    if not 1 <= getattr(args,'push_fanout',PUSH_FANOUT_DEFAULT) <= 8:
        raise ValueError('--push-fanout must be 1..8')
    if (type(getattr(args,'fast_resume_every',32)) is not int or
            getattr(args,'fast_resume_every',32) < 0):
        raise ValueError('--fast-resume-every must be non-negative')
    if not math.isfinite(getattr(args,'max_global_delta_rms',1.0)) or not 0 < getattr(args,'max_global_delta_rms',1.0) <= 10:
        raise ValueError('--max-global-delta-rms must be finite in (0,10]')
    if not 0 <= getattr(args,'min_free_disk_mib',1024) <= 1024*1024:
        raise ValueError('--min-free-disk-mib must be between 0 and 1048576')
    if args.peers is not None:
        raise ValueError('--peers is only supported with --mode synchronous; elastic FedSum uses each signed delta once, with no peer divisor')
    room_only=bool(getattr(args,'room_id',None))
    if room_only:
        from .roomid import validate_room, auto_identity, RoomDiscovery, pair_room
        validate_room(args.room_id)
        peer_id, room_signer, room_pub, room_verify = auto_identity(
            Path(str(args.journal)+'.identity.pem'))
        if args.peer_id is not None and args.peer_id!=peer_id:
            raise ValueError('room mode uses a generated cryptographic peer ID; omit --peer-id')
        args.peer_id=peer_id
        if args.unsafe_unsigned or args.signing_key or args.self_public_key or args.link or args.roster_file or args.trusted_peer_key:
            raise ValueError('room mode is automatic; remove legacy roster/key options')
    if not room_only and not args.unsafe_unsigned and not args.signing_key:
        raise PermissionError('legacy elastic mode requires signed events and pinned public keys')
    for signal_url in [args.ws,*getattr(args,'ws_backup',[])]:
        if signal_url.startswith('ws://') and not args.unsafe_unsigned:
            host=signal_url.split('/')[2].split(':')[0]
            if host not in ('127.0.0.1','localhost','[::1]'):
                raise PermissionError('internet signaling must use WSS')
    fixed_links=parse_links(args.link,args.peer_id) if args.link else {}
    fixed_keys=parse_peer_keys(args.trusted_peer_key)
    roster={p:(room,fixed_keys.get(p)) for p,room in fixed_links.items()}
    if args.roster_file:
        roster.update(read_roster(args.roster_file,args.peer_id))
    if not args.unsafe_unsigned:
        if any(key is None or not key.is_file() for _,key in roster.values()):
            raise PermissionError('each remote peer needs pinned Ed25519 public key')
    if args.unsafe_unsigned: log.warning('UNSIGNED elastic mode is INSECURE; local testing only')
    # Device-specific decisions are finalized BEFORE allocating the model.
    # Architecture, canonical MAXIMUM LoHA rank and initial model layout are shared invariants.
    controller=None
    if getattr(args,'auto_tune',False):
        from .adaptive import detect_device, initial_policy, AdaptiveController
        profile=detect_device()
        policy=initial_policy(profile,requested_local_steps=args.local_steps,
                              max_batch=max(1,args.batch_size))
        controller=AdaptiveController(profile,policy)
        if args.device == 'cpu' and policy.device != 'cpu':args.device=policy.device
        args.batch_size=policy.batch_size
        args.grad_accum=max(args.grad_accum,policy.grad_accum)
        args.gradient_checkpointing |= policy.gradient_checkpointing
        args.wire_dtype=policy.wire_dtype
        args.local_steps=max(min_publish,args.diloco_inner_steps,
                             min(getattr(args,'max_sync_steps',64),policy.local_steps))
        print('adaptive local policy:',json.dumps(policy.json()),flush=True)

    room_manifest=None
    if room_only:
        from .room_manifest import load_manifest, make_manifest
        has_local_data=(any(getattr(args,field,None) for field in ('batches_dir','text_file','jsonl'))
                        or not hasattr(args,'batches_dir'))
        if not getattr(args,'room_manifest',None) and not has_local_data:
            from .roomid import fetch_room_manifest
            room_manifest=await fetch_room_manifest(args.ws,args.room_id,args.token)
            # Keep a pinned local copy: restart must not silently accept a changed room.
            local_pin=Path(str(args.journal)+'.room-manifest.json')
            if local_pin.exists():
                from .room_manifest import manifest_digest
                if manifest_digest(load_manifest(local_pin)) != manifest_digest(room_manifest):
                    raise PatchError('Room descriptor changed since last session; inspect before replacing pinned copy')
            else:
                local_pin.parent.mkdir(parents=True,exist_ok=True)
                local_pin.write_text(json.dumps(room_manifest,ensure_ascii=False,indent=2),encoding='utf8')
            args.room_manifest=local_pin
        if room_manifest is None:
            room_manifest=(load_manifest(args.room_manifest) if getattr(args,'room_manifest',None)
                           else make_manifest(getattr(args,'model',getattr(args,'model_id',None) or 'unknown'),
                                              getattr(args,'revision','main'),'private-local',
                                              architecture=getattr(args,'hf_task','causal-lm'),
                                              dataset_description='Private federated samples are kept on peers'))
        if ((getattr(args,'model',None) is not None and room_manifest['model']['id'] != args.model)
                or (getattr(args,'revision',None) is not None and room_manifest['model']['revision']!=args.revision)):
            raise PatchError('room manifest model ID/revision differs from local selected model')
        if room_manifest['code']['sha256'] and not getattr(args,'room_manifest',None):
            raise PatchError('custom code must be pinned by local manifest')
        # Room-wide refresh cadence is signed indirectly through this pinned
        # descriptor. CLI peers and GUI peers must use the same event modulo.
        # Legacy manifests do not pin this and keep their previous semantics.
        if room_manifest.get('optimization'):
            args.reinit_every=room_manifest['optimization']['reinit_every']
        # Old signed rooms pin their adapter layout (implicit old auto is kept).
        # Only genuinely new room-only sessions default to Architecture.
        from .architecture_targets import resolve_live_target_scope
        args.target_scope = resolve_live_target_scope(
            getattr(args, "target_scope", None), room_manifest,
            existing=bool(getattr(args, 'room_manifest', None)))
    else:
        from .architecture_targets import resolve_live_target_scope
        args.target_scope = resolve_live_target_scope(
            getattr(args, "target_scope", None), room_only=False)

    signer=room_signer if room_only else (signer_from_pem(Path(args.signing_key)) if args.signing_key else None)
    # Trust keys retained for peers which permanently left: their signed history
    # must still authenticate when gossiped by another connected peer.
    trusted={}
    if room_only:
        trusted[args.peer_id]=room_verify  # local Paxos vote must also verify by self-certified identity
    # Persist historical peer pins incrementally. v31 rewrote the ENTIRE JSON
    # registry for EVERY new member: quadratic I/O under thousands of joins.
    # Keep the old JSON only as a one-way migration source.
    import sqlite3
    key_bytes={}
    legacy_registry=Path(str(args.journal)+'.trusted.json')
    trust_db=Path(str(args.journal)+'.trusted.sqlite3')
    trust_db.parent.mkdir(parents=True,exist_ok=True)
    if trust_db.is_symlink():raise PatchError('trusted identity database must not be a symlink')
    reg=sqlite3.connect(trust_db,timeout=20)
    startup.own("trusted registry", reg, priority=-200, always=True)
    reg.execute('PRAGMA journal_mode=WAL')
    reg.execute('PRAGMA synchronous=FULL')
    reg.execute('CREATE TABLE IF NOT EXISTS trusted(peer TEXT PRIMARY KEY, pem BLOB NOT NULL)')
    if legacy_registry.is_file():
        legacy=json.loads(legacy_registry.read_text(encoding='utf-8'))
        if not isinstance(legacy,dict) or len(legacy)>65536:
            raise PatchError('corrupt legacy trusted registry')
        with reg:
            for peer,encoded in legacy.items():
                if not PEER_ID.fullmatch(peer) or not isinstance(encoded,str):
                    raise PatchError('invalid legacy identity')
                data=base64.b64decode(encoded,validate=True)
                old=reg.execute('SELECT pem FROM trusted WHERE peer=?',(peer,)).fetchone()
                if old and old[0]!=data:
                    raise PatchError('legacy identity conflicts with pinned SQLite key')
                reg.execute('INSERT OR IGNORE INTO trusted(peer,pem) VALUES(?,?)',(peer,data))
        # Avoid parsing the entire historical JSON on every future restart.
        # Mark migration in the database, then rename legacy file for audit.
        archived=legacy_registry.with_suffix('.json.migrated')
        if not archived.exists():legacy_registry.replace(archived)
    from cryptography.hazmat.primitives.serialization import load_pem_public_key
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    from cryptography.exceptions import InvalidSignature
    from .identity import _message
    def make_verifier(k):
        def verify(msg):
            try:
                signature=base64.b64decode(msg['sig'],validate=True)
                k.verify(signature,_message(msg['size'],msg['sha256']))
            except (ValueError,TypeError,KeyError,InvalidSignature) as exc:
                raise PatchError('invalid archived origin signature') from exc
        return verify
    for peer,data in reg.execute('SELECT peer,pem FROM trusted'):
        if (not PEER_ID.fullmatch(peer) or not isinstance(data,bytes)
            or len(data)>4096 or len(key_bytes)>=65536):
            raise PatchError('corrupt pinned identity registry')
        pub=load_pem_public_key(data)
        if not isinstance(pub,Ed25519PublicKey):raise PatchError('non-Ed25519 archived key')
        trusted[peer]=make_verifier(pub)
        key_bytes[peer]=data

    def store_pin(peer, data, verifier):
        if peer in key_bytes and key_bytes[peer]!=data:
            raise PatchError(f'public key for {peer} changed; manual key migration required')
        if peer not in key_bytes:
            if len(key_bytes)>=65536:
                raise PatchError('archived peer identity budget exceeded (65536)')
            with reg:
                reg.execute('INSERT INTO trusted(peer,pem) VALUES(?,?)',(peer,data))
            key_bytes[peer]=data
            trusted[peer]=verifier

    for peer,(_,key) in roster.items():
        if key: store_pin(peer,key.read_bytes(),verifier_from_pem(key))
    if signer and not room_only:
        if not args.self_public_key:
            raise PermissionError('required --self-public-key for relay/replay verification')
        path=Path(args.self_public_key)
        store_pin(args.peer_id,path.read_bytes(),verifier_from_pem(path))
    # v92: build on the *same* GPU worker as training, never create Metal
    # tensors on the asyncio thread then move execution to another thread.
    model,adapter=await model_task(load_model,args,device=execution_device(args))
    # Count parameters without materializing large disk-backed frozen tensors.
    # The result never enters genesis; WAN cadence is purely a local setting.
    from .wan_cadence_v138 import recommend_steps as _wan_recommend, RecoverableCadenceFloor
    _wan_cadence_enabled=bool(getattr(args,'auto_model_cadence',False))
    _wan_bandit_enabled=_wan_cadence_enabled and getattr(args,'cost_bandit',True)
    _wan_parameter_count=(sum(p.numel() for p in model.parameters())
                          if _wan_cadence_enabled else 0)
    _wan_baseline=max(args.local_steps,int(getattr(args,'min_publish_steps',0)))
    # Signed wire is dominated by actual physical factors, not room maximum.
    # Use float16 factor bytes as a lower-bound estimate; real events can be
    # larger, and observed wire bytes raise the floor after the first event.
    _wan_predicted_bytes=(adapter.counts()['patch']*2 if _wan_cadence_enabled else 0)
    _wan_cadence_floor=(_wan_recommend(parameters=_wan_parameter_count,
                         observed_patch_bytes=_wan_predicted_bytes,
                         baseline=_wan_baseline,maximum=max(1024,_wan_baseline))
                         if _wan_cadence_enabled else 0)
    _wan_floor_tracker=RecoverableCadenceFloor(_wan_cadence_floor)
    _wan_cadence_target=_wan_cadence_floor
    _wan_bandit=None
    if _wan_bandit_enabled:
        from .wan_bandit import WanCostBandit, training_context_key
        _wan_bandit=WanCostBandit(
            baseline=_wan_recommend(parameters=_wan_parameter_count, baseline=_wan_baseline,
                                    maximum=max(1024,_wan_baseline)),
            ceiling=max(1024,_wan_cadence_target,
                        min(10000,getattr(args,'max_sync_steps',64))),
            wire_cost=getattr(args,'bandit_wire_cost',.08),
            exploration=getattr(args,'bandit_exploration',.04),
            path=Path(str(args.journal)+'.wan-bandit-v139.json'))
        _wan_cadence_target=_wan_bandit.constrain(_wan_cadence_floor)
        print('KCIA WAN COST BANDIT active base=%d selected=%d trials=%d cost_per_MiB_step=%.3g'
              % (_wan_bandit.baseline,_wan_bandit.selected,_wan_bandit.samples,
                 _wan_bandit.wire_cost),flush=True)
    if _wan_cadence_enabled:
        print(f'KCIA WAN AUTO CADENCE parameters={_wan_parameter_count} '
              f'initial_steps={_wan_cadence_target} base={_wan_baseline} '
              f'physical_patch_estimated_mib={_wan_predicted_bytes/(1024**2):.2f} '
              f'min_steps={_wan_cadence_floor}',flush=True)
    genesis_input={'model_id':adapter.model_id,'revision':adapter.revision,
                   'layout':adapter.layout,'kind':adapter.kind,'rank':adapter.rank,
                   'alpha':adapter.alpha}
    if getattr(args,'moe_plan',None):
        plan=json.loads(Path(args.moe_plan).read_text(encoding='utf-8'))
        genesis_input['moe_plan_sha256']=hashlib.sha256(_canonical_json(plan)).hexdigest()
    if room_only:
        from .room_manifest import manifest_digest
        genesis_input['room_manifest_sha256']=manifest_digest(room_manifest)
        # Prevent joining a same-name room with different genesis checkpoint.
        # Archive timestamps/peer names are not the model identity.
        from .state import semantic_state_sha256
        if args.state_base:
            genesis_input['checkpoint_sha256']=semantic_state_sha256(Path(args.state_base))
        elif getattr(args,'sharded_base_manifest',None):
            from .shards import read_manifest, semantic_shard_sha256
            genesis_input['checkpoint_sha256']=semantic_shard_sha256(
                read_manifest(Path(args.sharded_base_manifest),max_state_bytes=args.max_state_gb*1024**3))
        else:
            digest=getattr(model,'_kcia_streaming_base_info',{}).get('genesis_digest')
            if not digest:
                raise PatchError('streaming room requires a content-hashed immutable safetensors genesis')
            genesis_input['checkpoint_sha256']='streaming-safetensors-v1:'+digest
        genesis_input['room_fingerprint']=hashlib.sha256(args.room_id.encode('ascii')).hexdigest()
    # Live elastic uses ONLY signed before/after effective delta events.
    # Legacy reset-v1 peers/journals must never join this new genesis.
    genesis_input['optimizer_protocol']='continual-elastic-fedsum-relora-mixed-async-v6'
    genesis_input['reinit_every']=getattr(args,'reinit_every',20)
    from .mixed_policy_v110 import actor_genesis_policy
    mix_protocol=actor_genesis_policy(args,room_manifest)
    if mix_protocol is not None:
        genesis_input['mixed_learning_protocol']=mix_protocol

    # Preserve existing AdamW genesis compatibility. LoRA-Muon journals must
    # not collide with AdamW journals because optimizer moments are different.
    if getattr(args,'optimizer','adamw')=='lora-muon':
        genesis_input['optimizer_name']='lora-muon'
        genesis_input['muon_momentum']=getattr(args,'muon_momentum',.9)
        genesis_input['muon_weight_decay']=getattr(args,'muon_weight_decay',0.)
    genesis=hashlib.sha256(_canonical_json(genesis_input)).hexdigest()
    if getattr(args,'_genesis_owner_pin',None) is not None:
        from .genesis_autosync_v1509 import validate_attestation
        validate_attestation(args._genesis_owner_pin,manifest=room_manifest,
            room=args.room_id,genesis_input=genesis_input,
            max_bytes=args.max_state_gb*1024**3,announced_genesis=genesis)
    # The root identity is immutable even after a verified hot epoch switch.
    # The active event genesis, by contrast, changes with each certificate.
    # NEVER open the genesis journal after a durable successor pointer exists.
    root_genesis=genesis
    # V88: normal GUI rooms have an immutable owner public key in their
    # genesis manifest. A signed durable roster of 1, 2 or 3 independently
    # authenticated peers is pinned ONCE, after a discovery settling window.
    # Existing signed committees are never silently shrunk after disconnect.
    auto_committee=None
    if getattr(args,'generation_auto_v88',False):
        if not room_only or getattr(args,'generation_v1_committee',None):
            raise PatchError('automatic committee requires a signed room and no manual committee override')
        if not getattr(args,'room_manifest',None) or 'generation' not in room_manifest:
            raise PatchError('automatic epoch migration requires a NEW room with an immutable owner public key')
        from .auto_committee_v88 import AutoCommittee
        from .room_manifest import manifest_digest
        auto_committee=AutoCommittee(room=args.room_id,genesis=root_genesis,
            manifest_sha=manifest_digest(room_manifest),manifest=room_manifest,
            journal=args.journal,manifest_path=args.room_manifest)
        args.generation_v2_trainer=True
        if getattr(args,'generation_v2_propose_every',None) is None:
            args.generation_v2_propose_every=128
        if auto_committee.wire is not None:
            args.generation_v1_committee=auto_committee.committee_path
    epoch_dir=Path(str(args.journal)+'.live-epoch')
    epoch_boot=None
    # Automatic certified epoch proposals apply only when the operator has
    # explicitly configured a pinned committee and the v2 trainer. A solo
    # peer must never silently rewrite the genesis for the whole P2P room.
    if getattr(args,'generation_v2_propose_every',None) is None:
        args.generation_v2_propose_every=(256 if getattr(args,'generation_v2_trainer',False) else 0)
    if (getattr(args,'generation_v2_trainer',False) or
            getattr(args,'generation_v2_propose_every',0)) and not (getattr(args,'generation_v1_committee',None) or auto_committee is not None):
        raise PatchError('compact trainer requires a pinned generation committee')
    if getattr(args,'generation_v2_propose_every',0)<0:
        raise PatchError('invalid automatic epoch export cadence')
    if getattr(args,'generation_v2_propose_every',0) and not getattr(args,'generation_v2_trainer',False):
        raise PatchError('automatic compact export requires --generation-v2-trainer')
    if ((epoch_dir/'active-epoch.json').exists() or
            (epoch_dir/'active-epoch.json').is_symlink()):
        if not getattr(args,'generation_v1_committee',None) or not room_only:
            raise PatchError('certified active epoch requires the pinned generation committee')
        from .generation_committee_v43 import read_generation_committee
        from .online_generation import GenerationLedger
        from .epoch_trainer_boot_v52 import resolve_certified_boot
        boot_committee,boot_keys=read_generation_committee(Path(args.generation_v1_committee))
        for boot_peer,boot_pem in boot_keys.items():
            store_pin(boot_peer,boot_pem,make_verifier(load_pem_public_key(boot_pem)))
        boot_ledger=GenerationLedger(Path(str(args.journal)+'.generation.sqlite3'),
            room=args.room_id,peer=args.peer_id,committee=boot_committee,
            signer=signer,trusted=trusted,genesis=root_genesis)
        try:
            if getattr(args,'generation_v2_trainer',False):
                from .epoch_certificate_v46 import CompactEpochLedger
                from .epoch_autonomous_v56 import AutonomousPagedEpoch
                from .epoch_compact_trainer_v57 import CertifiedCompactTrainerLedger
                compact_boot=CompactEpochLedger(
                    Path(str(args.journal)+'.generation-compact.sqlite3'),
                    room=args.room_id,peer=args.peer_id,committee=boot_committee,
                    signer=signer,trusted=trusted,genesis=root_genesis)
                store_boot=None
                try:
                    store_boot=AutonomousPagedEpoch(compact_boot,
                        Path(str(args.journal)+'.generation-compact-stage.sqlite3'),
                        local_checkpoint=lambda _p:None,
                        local_export_verified=lambda _p:False)
                    # Only if explicitly configured, repair a missing (never a
                    # corrupted) certified active shard from its pinned parent
                    # and a quorum-verified, externally stored delta archive.
                    # Recover an opt-in certified child from its already
                    # persisted local delta and certified full parent before
                    # the ordinary v52 boot process validates the pointer.
                    if getattr(args,'generation_v2_delta_first',False):
                        from .epoch_trainer_boot_v52 import read_durable_epoch_pointer
                        from .epoch_delta_live_v15048 import (
                            candidate_path,restore_certified_candidate)
                        from .epoch_local_stage_v53 import stage_verified_local_view
                        pointer=read_durable_epoch_pointer(epoch_dir/'active-epoch.json')
                        if pointer and pointer['epoch']>=2:
                            signed=compact_boot.certified_epoch(pointer['epoch'])
                            if (signed is None or
                                signed['proposal']['manifest']!=pointer['checkpoint']):
                                raise PatchError('delta boot lacks certified pointer')
                            proposal=signed['proposal']
                            root=Path(str(args.journal)+'.snapshots')
                            delta=candidate_path(root/'delta-first-candidates',proposal)
                            target=epoch_dir/'checkpoints'/'views'/proposal['manifest']
                            if delta.is_dir() and not delta.is_symlink() and not (target/'checkpoint.fmanifest').is_file():
                                restore_certified_candidate(compact_boot,proposal,delta,
                                    views_root=epoch_dir/'checkpoints'/'views',
                                    incoming=root/'incoming',snapshot_store=root/'objects')
                                stage_verified_local_view(proposal,root=epoch_dir,
                                    incoming=root/'incoming',objects=root/'objects',
                                    max_state_bytes=args.max_state_gb*1024**3)
                                print(f'KCIA DELTA CRASH RECOVERY epoch={pointer["epoch"]}',flush=True)
                    archive_root=getattr(args,'live_delta_archive_dir',None)
                    if archive_root is not None:
                        from .epoch_trainer_boot_v52 import read_durable_epoch_pointer
                        pointer=read_durable_epoch_pointer(epoch_dir/'active-epoch.json')
                        if pointer and pointer['epoch']>=2:
                            from .live_delta_archive_v15046 import recover_certified_head_from_delta
                            recovered=recover_certified_head_from_delta(
                                ledger=compact_boot,epoch=pointer['epoch'],
                                views_root=epoch_dir/'checkpoints'/'views',
                                archive_root=archive_root,
                                max_state_bytes=args.max_state_gb*1024**3)
                            if recovered:
                                print('KCIA LIVE DELTA VERIFIED RECOVERY '
                                      f'epoch={pointer["epoch"]} source=external-archive',flush=True)
                    v2_boot_ledger=CertifiedCompactTrainerLedger(compact_boot,store_boot)
                    epoch_boot=resolve_certified_boot(root=epoch_dir,journal_base=Path(args.journal),
                        ledger=v2_boot_ledger,root_genesis=root_genesis,
                        max_state_bytes=args.max_state_gb*1024**3)
                finally:
                    try:
                        if store_boot is not None: store_boot.close()
                    finally:
                        compact_boot.close()
            else:
                epoch_boot=resolve_certified_boot(root=epoch_dir,journal_base=Path(args.journal),
                    ledger=boot_ledger,root_genesis=root_genesis,
                    max_state_bytes=args.max_state_gb*1024**3)
        finally:
            boot_ledger.close()
        if epoch_boot is None:
            raise PatchError('committed epoch pointer disappeared during safe recovery')
        # A new participant may adopt a *quorum-certified* checkpoint directly,
        # without possessing the old network's event cut. Its signed local
        # receipt is valid ONLY while its original journal stays empty/unready.
        from .certified_cold_join_v15015 import validated_newcomer_boot
        certified_cold_boot=validated_newcomer_boot(epoch_boot,
            epoch_dir=epoch_dir,root_journal=Path(args.journal),room=args.room_id,
            peer=args.peer_id,root_genesis=root_genesis,verifier=room_verify)
        from .shards import apply_sharded_effective_state
        await model_task(apply_sharded_effective_state,
            model,adapter,epoch_boot.manifest,epoch_boot.store,
            model_id=adapter.model_id,revision=adapter.revision,
            max_state_bytes=args.max_state_gb*1024**3,device=execution_device(args))
        genesis=epoch_boot.current_genesis
        print(f'CERTIFIED EPOCH RECOVERY epoch={epoch_boot.epoch} '
              f'manifest={epoch_boot.manifest_hash[:16]} ',flush=True)
    journal_path=epoch_boot.journal_path if epoch_boot else Path(args.journal)
    from .snapshot_live import snapshot_inventory
    snapshot_root=Path(str(args.journal)+'.snapshots')
    snapshot_store=snapshot_root/'objects'
    # V86: outgoing exports are disposable, never mixed with verified incoming
    # or certified epoch objects. Legacy offers remain untouched for migration.
    outgoing_root=snapshot_root/'offers'
    outgoing_store=outgoing_root/'store'
    outgoing_manifests=outgoing_root/'manifests'
    # Before any network session opens, all previous outgoing snapshot offers
    # are inactive. Preserve newest ready offer for possible immediate reuse.
    from .snapshot_offer_gc_v86 import collect as gc_snapshot_offers
    try:
        gc_snapshot_offers(outgoing_root)
    except (PatchError,OSError,ValueError) as exc:
        log.warning('outgoing snapshot startup GC deferred: %s',exc)
    snapshot_recv=snapshot_root/'incoming'
    delta_live_enabled=bool(getattr(args,'generation_v2_delta_first',False))
    if delta_live_enabled and (not getattr(args,'generation_v2_trainer',False) or
            not room_only or args.unsafe_unsigned or signer is None):
        raise PatchError('live delta-first requires signed v2 trainer and a pinned room')
    delta_root=snapshot_root/'delta-first-candidates'
    from .epoch_delta_live_v15048 import (candidate_path as delta_candidate_path,
        parent_location as delta_parent_location,
        verify_received_candidate,restore_certified_candidate,DeltaRetention)
    delta_retention=DeltaRetention(delta_root)
    if delta_live_enabled:
        from .epoch_delta_candidate_v15047 import reclaim_abandoned_delta_candidates
        try:reclaim_abandoned_delta_candidates(delta_root)
        except (PatchError,OSError) as exc:
            log.warning('delta-first stage recovery deferred: %s',exc)
    if epoch_boot is not None:
        # The new-genesis writer must have been fsynced BEFORE the pointer.
        # Inventing an empty journal here could lose locally signed steps.
        if journal_path.is_symlink() or not journal_path.is_file():
            raise PatchError('certified epoch journal is missing after pointer publication')
        if not certified_cold_boot:
            if epoch_boot.source_path.is_symlink():
                raise PatchError('unsafe old certified source journal symlink')
            if (not epoch_boot.source_path.is_file() and
                    not Path(str(epoch_boot.source_path)+'.retired.json').is_file()):
                raise PatchError('old certified source journal missing without verified retirement')
    journal=EventJournal(journal_path,genesis,max_bytes=args.max_journal_gb*1024**3,
                         sync=getattr(args,'journal_sync','full').upper(),
                         min_free_mib=getattr(args,'min_free_disk_mib',1024))
    startup.own("journal", journal)
    # Recheck after acquiring the writer lock. Startup owns it on failure.
    assert_no_pending_retention(args.journal)
    print(f'journal durability={journal.sync}; FULL=power-loss-safe, NORMAL=process-crash-safe only', flush=True)
    from .online_storage_gc_v15057 import OnlinePeerCapability
    from .storage_budget_v15057 import StorageBudgetManager
    _online_gc_peer=OnlinePeerCapability(journal,base_journal=args.journal)
    startup.own("online GC lease", _online_gc_peer, priority=-100)
    _storage_budget=StorageBudgetManager(journal,canonical_journal=args.journal,
        reserve_mib=getattr(args,'min_free_disk_mib',512),
        estimated_signed_bytes=max(8*1024**2, min(128*1024**2,
            int(getattr(args,'_effective_patch_bytes',96*1024**2) or 96*1024**2))))
    print(f'KCIA ONLINE STORAGE GC enabled={int(_online_gc_peer.marker is not None)} '
          'protected=signed-journal,epoch,fast-resume,snapshots '
          'scope=unreferenced-GUI-shards min_age_hours=24',flush=True)
    # Repair failed *external* archive scratch even if no new certified epoch
    # is produced in this session; never scan or delete canonical model data.
    archive_root=getattr(args,'live_delta_archive_dir',None)
    if archive_root is not None:
        from .epoch_delta_archive_v15045 import reclaim_abandoned_delta_builds
        try:
            recovered_n,recovered_bytes=reclaim_abandoned_delta_builds(archive_root)
            if recovered_n:
                print(f'KCIA LIVE DELTA ORPHAN GC count={recovered_n} '
                      f'freed_mib={recovered_bytes//1048576}',flush=True)
        except (PatchError,OSError,ValueError) as exc:
            log.warning('optional external delta cleanup deferred: %s',exc)
    from .disk_health_v86 import cleanup_working_orphans, cleanup_working_temps, require_space, DiskPressureError
    # Recover only private, failed certified-export scratch objects.  This
    # cannot remove certificates, signed journals or referenced model shards.
    from .epoch_shard_stage_v15044 import reclaim_abandoned_stages
    try:
        staged_count,staged_bytes=reclaim_abandoned_stages(snapshot_store)
        if staged_count:
            print(f'KCIA COMPACT STAGING RECOVERY count={staged_count} '
                  f'freed_mib={staged_bytes//1048576}',flush=True)
    except (PatchError,OSError,ValueError) as exc:
        log.warning('compact export scratch cleanup deferred: %s',exc)
    print(f'KCIA DISK POLICY signed_reserve_mib={journal.min_free_mib} '
          'full_model_saves=independently_space_checked; signed_history=retained',
          flush=True)
    try:
        stale_count=cleanup_working_orphans(journal_path)
        temp_count=cleanup_working_temps(journal_path)
        if temp_count:
            print(f'KCIA reclaimed {temp_count} unpublished working checkpoint files',flush=True)
        if stale_count:
            print(f'KCIA V86 reclaimed {stale_count} orphan disk optimizer backup folders',flush=True)
        # Crash recovery can always use signed history; a stale optional cache
        # is swept only through its existing validated local pointer.
        from .fast_resume_v85 import _pointer, root_for, _manifest_path, _factor_path, _clean_unreferenced
        cache_root=root_for(journal)
        current=_pointer(cache_root)
        if current and not cache_root.is_symlink():
            m=_manifest_path(cache_root,current['manifest'])
            f=_factor_path(cache_root,current['factors'])
            if m.is_file() and f.is_file():
                _clean_unreferenced(cache_root,m,f)
    except (OSError,ValueError,PatchError) as exc:
        print(f'KCIA V86 optional startup cache cleanup deferred: {exc}',flush=True)

    from .continual import ContinualElasticEngine
    # factor roundoff would leave nonzero residual between anchor and local.
    args.wire_dtype='float32'
    engine=ContinualElasticEngine(adapter,args.peer_id,genesis,journal,
                                  reinit_every=getattr(args,'reinit_every',20),signer=signer,trusted=trusted,
                                  unsafe=args.unsafe_unsigned,max_delta_rms=args.max_delta_rms,
                                  max_global_delta_rms=getattr(args,'max_global_delta_rms',1.0),
                                  staleness_half_life_events=args.staleness_half_life_events,
                                  event_public=room_pub if room_only else None,
                                  outer_mode=getattr(args,'outer_mode','auto'),
                                  outer_lr=getattr(args,'outer_lr',1.0),
                                  outer_momentum=getattr(args,'outer_momentum',0.65),
                                  outer_nesterov=getattr(args,'outer_nesterov',True),
                                  align_gamma=getattr(args,'align_gamma',0.0),
                                  align_max_scale=getattr(args,'align_max_scale',0.0),
                                  outer_preview=getattr(args,'outer_preview',True),
                                  outlier_clip_mult=getattr(args,'outlier_clip_mult',3.0))
    if engine.outer_enabled:
        if float(getattr(args, 'mixed_actor_grad_norm', 0.0)) == 0.0 and float(getattr(args, 'outer_grad_clip', 1.0)) > 0.0:
            args.mixed_actor_grad_norm = float(getattr(args, 'outer_grad_clip', 1.0))
        print(f'KCIA OUTER OPTIMIZER active peers={engine.outer_peers} '
              f'outer_lr={engine.outer_lr} outer_momentum={engine.outer_momentum} '
              f'nesterov={engine.outer_nesterov} align_gamma={engine.align_gamma} '
              f'align_max_scale={engine.align_max_scale} max_staleness={getattr(args,"max_staleness",1)} '
              f'grad_clip={getattr(args,"mixed_actor_grad_norm",0.0)} '
              f'reset_opt_on_reinit={getattr(args,"reset_opt_on_reinit",True)}', flush=True)
    print(f'elastic optimization=FedSum+ReLoRA-mixed-async-v6 reinit_every={engine.reinit_every} local events',flush=True)
    # Journal replay uses the SQLite owner thread; this still touches the model
    # before networking starts. Experimental MPS remains explicitly unsupported
    # as a stability guarantee until model and journal affinity are unified.
    # Verify carry/signed old-journal handoff BEFORE trusting local snapshots.
    # A retired old journal is permitted ONLY with an authenticated local GC
    # tombstone and an empty carry suffix; never recreate its empty DB.
    carry_archive=None
    if epoch_boot is not None:
        from .epoch_carry_v46 import CrossEpochCarryArchive
        from .epoch_trainer_boot_v52 import verify_boot_carry
        # A power loss may interrupt compact GC after the durable v88
        # retirement marker but before unlinking the source SQLite bytes.
        # Never accidentally re-open that retired journal as a trainer.
        retired_marker=Path(str(epoch_boot.source_path)+'.retired.json')
        old_source=(EventJournal(epoch_boot.source_path,epoch_boot.previous_genesis,
            max_bytes=0,sync=getattr(args,'journal_sync','full').upper())
            if (not certified_cold_boot and epoch_boot.source_path.is_file()
                and not retired_marker.exists()) else None)
        try:
            carry_archive=CrossEpochCarryArchive(epoch_boot.carry_path,
                source_genesis=epoch_boot.previous_genesis,
                target_genesis=genesis,
                certified_manifest=epoch_boot.manifest_hash,
                epoch=epoch_boot.epoch,cutoffs=epoch_boot.proposal['cutoffs'])
            startup.own('carry archive', carry_archive)
            if not certified_cold_boot:
                verify_boot_carry(epoch_boot,carry_archive,old_journal=old_source)
            else:
                # Quorum-certified checkpoint replaces pre-admission history.
                # Do not claim to have locally witnessed the old event cut;
                # the empty carry archive tracks only later signed suffixes.
                print(f'CERTIFIED COLD-JOIN RECOVERY epoch={epoch_boot.epoch} '
                      'quorum checkpoint and locally signed admission verified',flush=True)
        finally:
            if old_source is not None: old_source.close()
    from .fast_resume_v85 import restore as restore_committed_base
    # v96: A single materialized base must cover BOTH the current-generation
    # journal and the old-generation carry lane. A nonempty carry is no longer
    # a reason to replay the entire historical event stream.
    cached = restore_committed_base(journal, engine,
        max_state_bytes=args.max_state_gb*1024**3, carry_archive=carry_archive)
    if cached is None:
        if carry_archive is not None:
            print(f'CERTIFIED CARRY RECOVERY full authenticated replay count={carry_archive.replay(engine)}',flush=True)
        engine.replay()
    elif carry_archive is not None:
        cached_rowid, carry_rowid = cached
        # Cache selection prechecked both suffix lengths: at most one lane
        # advanced. Carry first preserves the existing cold-replay order.
        carry_archive.resume_suffix(engine, carry_rowid)
        engine.replay_suffix(cached_rowid)
    else:
        engine.replay_suffix(cached)
    if epoch_boot is not None:
        with journal.db:
            journal.db.execute("INSERT OR REPLACE INTO meta(name,value) VALUES('initial_ready','1')")
    print(f'elastic peer={args.peer_id} genesis={genesis} recovered={journal.count()} events; log={journal.path}',flush=True)
    # Retry interrupted retirement after crashes/restarts. This is deliberately
    # scheduled ONLY after the full locally certified snapshot, carry receipt,
    # signed carry replay and current journal replay all succeeded.
    certified_gc_tasks=set()  # old signed journal retirement workers
    def track_certified_gc(coro, name):
        task=asyncio.create_task(coro,name=name)
        certified_gc_tasks.add(task)
        def finished(done):
            certified_gc_tasks.discard(done)
            if not done.cancelled():
                error=done.exception()
                if error is not None:
                    log.warning('certified journal GC worker failed: %s',error)
        task.add_done_callback(finished)
    recover_compact_gc=None
    if auto_committee is not None and epoch_boot is not None and not certified_cold_boot:
        from .compact_journal_gc_v88 import collect_certified_compact_source
        async def recover_compact_gc():
            try:
                done=await asyncio.to_thread(
                    collect_certified_compact_source,epoch_boot,
                    active_pointer=epoch_dir/'active-epoch.json')
                if done:
                    print(f'V88 RECOVERY GC retired old journal '
                          f'{epoch_boot.source_path}',flush=True)
            except (PatchError,OSError,ValueError,sqlite3.Error) as exc:
                log.warning('v88 restarted certified GC deferred: %s',exc)
    # Epoch-v2 signed crash-fault agreement PROBE. This is deliberately
    # isolated from v1 optimization: no v1 delta may be reinterpreted as an
    # epoch-anchored v2 proposal. A genuine v2 trainer requires pinned local
    # optimization against each newly committed base checkpoint.
    epoch_paxos=None
    epoch_probe_value=None
    epoch_probe_started=False
    epoch_probe_reported=False
    epoch_peer_cursors={}
    epoch_last_tx=0.0
    if getattr(args,'epoch_v2_probe_committee',None):
        from .epoch_consensus import EpochPaxos, make_value
        if not room_only or not signer or args.unsafe_unsigned:
            raise PermissionError('epoch-v2 probe requires authenticated room mode')
        committee=json.loads(Path(args.epoch_v2_probe_committee).read_text())
        if not isinstance(committee,list) or len(committee)!=len(set(committee)) or not 2<=len(committee)<=16 or any(not isinstance(p,str) or not PEER_ID.fullmatch(p) for p in committee) or args.peer_id not in committee:
            raise PatchError('epoch-v2 probe requires a fixed pinned 2..16 peer committee')
        from .state import semantic_state_sha256
        base=(semantic_state_sha256(Path(args.state_base)) if args.state_base else
              getattr(model,'_kcia_streaming_base_info',{}).get('genesis_digest'))
        epoch_id=hashlib.sha256(_canonical_json(['kcia-epoch-probe-v1',genesis,base,sorted(committee)])).hexdigest()
        epoch_probe_value=make_value(epoch_id,base,tuple(sorted(committee)),[])
        epoch_paxos=EpochPaxos(Path(str(args.journal)+'.epoch-v2.sqlite3'),
                               peer=args.peer_id,committee=committee,epoch=epoch_id,base=base,
                               signer=signer,trusted=trusted)
        startup.own('epoch paxos', epoch_paxos)
        print(f'EPOCH V2 PROBE ARMED peer={args.peer_id} committee={len(committee)} '
              f'quorum={epoch_paxos.majority} epoch={epoch_id[:16]} '
              f'(no model mutation)',flush=True)
    # V42 authenticated certificate/anti-entropy traffic is opt-in until the
    # asynchronous model/optimizer can safely rebase post-cut updates.
    generation_committee=None
    generation_bridge=None
    generation_ledger=None
    generation_compact_ledger=None
    generation_compact_control=None
    generation_trainer_ledger=None
    generation_gc_runtime=None
    generation_gc_next=0.0
    generation_gc_task=None
    generation_compact_vote_task=None
    generation_compact_vote_next=0.0
    compact_vote_started_at=0.0
    compact_vote_last_error=''
    compact_vote_failures=0
    if getattr(args,'generation_v1_committee',None):
        if not room_only or args.unsafe_unsigned or signer is None:
            raise PermissionError('generation control requires authenticated room mode')
        from .generation_committee_v43 import read_generation_committee
        generation_committee,committee_keys=read_generation_committee(Path(args.generation_v1_committee))
        # Stable PUBLIC keys can be pre-pinned. An offline validator need not
        # join WebRTC just to make its past signatures verifiable. Identity
        # derives from Ed25519, never from a user-supplied display label.
        for committee_peer,pem in committee_keys.items():
            pub=load_pem_public_key(pem)
            store_pin(committee_peer,pem,make_verifier(pub))
    def install_auto_committee():
        nonlocal generation_committee
        if auto_committee is None or auto_committee.wire is None or generation_committee is not None:
            return False
        from .generation_committee_v43 import read_generation_committee
        members,pins=read_generation_committee(auto_committee.committee_path)
        for member,pem in pins.items():
            store_pin(member,pem,make_verifier(load_pem_public_key(pem)))
        generation_committee=members
        args.generation_v1_committee=auto_committee.committee_path
        print(f'V88 AUTO GENERATION COMMITTEE owner-signed peers={len(members)} '
              f'quorum={len(members)//2+1} local_member={args.peer_id in members}',flush=True)
        return True

    def maybe_start_generation_bridge():
        nonlocal generation_bridge,generation_ledger,generation_gc_runtime
        nonlocal generation_compact_ledger,generation_compact_control,generation_trainer_ledger
        if generation_bridge is not None or generation_committee is None:
            return
        if any(k not in trusted for k in generation_committee):
            return  # learn and pin public keys through authenticated Hello first
        from .online_generation import GenerationLedger,AutomaticGenerationControl
        from .live_generation_transport import GenerationWebRTCBridge
        from .snapshot_live import snapshot_inventory
        from .shards import read_manifest, verify_shards, semantic_shard_sha256
        def locally_verified(p):
            # A matching safetensors manifest and separately matching log cut
            # do NOT prove the weights were exported at *that* cut. Until a
            # signed, atomic live boundary receipt is produced by the trainer,
            # casting a vote could certify a silently stale checkpoint.
            # Therefore this transport-only integration MUST NOT cast votes.
            return False
        def locally_covered(p):
            return False
        generation_ledger=GenerationLedger(Path(str(args.journal)+'.generation.sqlite3'),
            room=args.room_id,peer=args.peer_id,committee=generation_committee,
            signer=signer,trusted=trusted,genesis=root_genesis)
        def has_snapshot(manifest_sha):
            # A verified content-addressed download survives reconnects.
            path=snapshot_recv/(manifest_sha+'.fmanifest')
            if not path.is_file():return False
            with path.open('rb') as fp:
                return hashlib.file_digest(fp,'sha256').hexdigest()==manifest_sha
        from .epoch_certificate_v46 import CompactEpochLedger
        from .epoch_autonomous_v56 import AutonomousPagedEpoch
        generation_compact_ledger=CompactEpochLedger(
            Path(str(args.journal)+'.generation-compact.sqlite3'),
            room=args.room_id,peer=args.peer_id,committee=generation_committee,
            signer=signer,trusted=trusted,genesis=root_genesis)
        def compact_locally_verified(p):
            if not getattr(args,'generation_v2_trainer',False):return False
            # A committee member may only attest an epoch following the
            # model/JOURNAL generation it is actually running. In particular,
            # an empty signed frontier must not permit a stale trainer to
            # vote for the next generation's unrelated checkpoint.
            if (p['epoch']!=trainer_router.current.epoch+1 or
                    journal.genesis!=trainer_router.current.genesis):
                return False
            return generation_compact_control.has_export_receipt(p)
        def compact_local_files(p):
            path=snapshot_recv/(p['manifest']+'.fmanifest')
            if path.is_symlink():raise PatchError('unsafe compact manifest')
            if path.is_file():return path,snapshot_store,journal.db
            # A pinned v150.48 delta candidate can be voted after full
            # independent verification, without writing any child full shards.
            if delta_live_enabled and p['epoch']>=2:
                candidate=delta_candidate_path(delta_root,p)
                if candidate.is_dir() and not candidate.is_symlink():
                    return candidate,None,journal.db
            return None
        generation_compact_control=AutonomousPagedEpoch(generation_compact_ledger,
            Path(str(args.journal)+'.generation-compact-stage.sqlite3'),
            local_checkpoint=compact_local_files,
            local_export_verified=compact_locally_verified,
            defer_votes=bool(getattr(args,'generation_v2_trainer',False)))
        if getattr(args,'generation_v2_trainer',False):
            from .epoch_compact_trainer_v57 import CertifiedCompactTrainerLedger
            generation_trainer_ledger=CertifiedCompactTrainerLedger(
                generation_compact_ledger,generation_compact_control)
        generation_bridge=GenerationWebRTCBridge(
            AutomaticGenerationControl(generation_ledger,locally_verified,locally_covered),
            snapshot_available=has_snapshot,
            compact_ledger=generation_compact_ledger,
            compact_control=generation_compact_control)
        # Existing verified local handoffs can finish their *own* GC while
        # the new trainer remains active. The v43 runtime checks signed
        # certificates, verified new journal, old-owner flock and uncovered
        # suffix again before any deletion. This does not authorize GC for
        # as-yet unimplemented live v1 model transitions.
        from .epoch_runtime_v43 import EpochRuntimeV43
        generation_gc_runtime=EpochRuntimeV43(
            Path(str(args.journal)+'.generation-state'),generation_ledger)
        print(f'GENERATION CONTROL WebRTC enabled committee={len(generation_committee)} '
              f'(certificate transport only: unsafely active-log GC DISABLED)',flush=True)
    def generation_gc_background():
        # Open ALL SQLite connections in this dedicated worker thread.
        # Never run a potentially multi-million-row old-log verification on
        # the event loop that must service heartbeats and live training.
        from .online_generation import GenerationLedger
        from .epoch_runtime_v43 import EpochRuntimeV43
        local_ledger=GenerationLedger(Path(str(args.journal)+'.generation.sqlite3'),
            room=args.room_id,peer=args.peer_id,committee=generation_committee,
            signer=signer,trusted=trusted,genesis=root_genesis)
        try:
            runtime=EpochRuntimeV43(Path(str(args.journal)+'.generation-state'),local_ledger)
            try:return runtime.poll()
            finally:runtime.close()
        finally:local_ledger.close()
    delta_send_tasks=set()
    delta_receive_tasks=set()
    delta_last_requested={}
    delta_carrier_root=snapshot_root/'delta-first-carriers'
    # Never remove an active transfer's candidate or its carrier Shards.
    # Retention additionally requires a verified active epoch.
    delta_last_collect=0.0
    slots:dict[str,PeerSlot]={}
    # Account for patch, snapshot and bootstrap streams in deadline estimates.
    gossip_budget=GossipBudget(max_links=3*(getattr(args,'max_neighbors',8)+len(roster)))
    # Freeze the RAM-aware event admission limit once per trainer, rather
    # than granting that same headroom independently to every connection.
    receive_budget=ReceiveBudget(args._effective_patch_bytes)
    send_budget=SendBudget(args._effective_patch_bytes)
    print(f'KCIA SHARED SEND fanout_mib={send_budget.limit/1048576:.2f} '
          f'repair_mib={send_budget.limit/1048576:.2f} workspace_mib={send_budget.workspace_limit/1048576:.2f}',flush=True)
    print(f'KCIA SHARED RECEIVE budget_mib={receive_budget.limit/1048576:.2f} '
          'scope=elastic-rtc-partial-and-completed',flush=True)
    print(f'KCIA ADAPTIVE GOSSIP total_mib_s={gossip_budget.bytes_per_second/1048576:.2f} '
          f'auto={gossip_budget.auto} max_mib_s={gossip_budget.max_bytes_per_second/1048576:.2f} '
          f'queue_mib={queue_budget()/1048576:.0f} scope=trainer-bulk-payload',flush=True)
    room_stop=asyncio.Event() if room_only else None
    lobby=RoomDiscovery(args.ws,args.room_id,args.peer_id,args.token,
                         manifest=room_manifest,backup_urls=getattr(args,'ws_backup',[]),
                         publish=getattr(args,'room_public',False),
                         max_degree=getattr(args,'max_neighbors',8)) if room_only else None
    lobby_task=asyncio.create_task(lobby.run(room_stop)) if room_only else None
    if lobby_task is not None:
        async def abort_lobby():
            room_stop.set()
            lobby_task.cancel()
            await asyncio.gather(lobby_task, return_exceptions=True)
        startup.defer("lobby", abort_lobby, priority=100)
    def new_optimizer(target_adapter=None, target_genesis=None):
        selected=target_adapter if target_adapter is not None else adapter
        if getattr(args,'disk_optimizer_dir',None):
            if getattr(args,'optimizer','adamw')!='adamw':
                raise PatchError('live disk optimizer supports AdamW only')
            from .live_disk_optimizer_v59 import create_live_disk_optimizer
            # Distinct scratch allocations for every ReLoRA reset and epoch.
            # No crash can accidentally reuse partially modified mmap moments.
            scope=(target_genesis or genesis)[:32]
            return create_live_disk_optimizer(selected,
                Path(args.disk_optimizer_dir)/scope,lr=args.lr,
                weight_decay=args.weight_decay,
                max_gb=getattr(args,'disk_optimizer_max_gb',32))
        from .lora_muon import make_adapter_optimizer
        return make_adapter_optimizer(selected,optimizer=getattr(args,'optimizer','adamw'),
            lr=args.lr,weight_decay=(getattr(args,'muon_weight_decay',0.)
              if getattr(args,'optimizer','adamw')=='lora-muon' else args.weight_decay),
            muon_momentum=getattr(args,'muon_momentum',.9))
    optimizer=new_optimizer()
    startup.own("optimizer", optimizer)
    optimizer.zero_grad(set_to_none=True)
    # Created per training generation; CPU replay never retains GPU graphs.
    from .mps_memory_v15031 import MpsPTGradientReplay
    mps_replay=MpsPTGradientReplay(args,device=str(actor_device))
    from .mps_capacity_hold_v15049 import (
        MpsOOMExhausted, MpsNumericExhausted, MpsNumericsHold,
        MpsCapacityHold, handle_uncommitted_mps_failure,
        rewind_discarded_telemetry_steps)
    mps_capacity_hold=MpsCapacityHold(
        fraction=float(getattr(args,'resource_gpu_fraction',.8)))
    mps_numeric_hold=MpsNumericsHold()
    from .gpu_headroom import PTContextPressure, mps_headroom
    context_pressure=PTContextPressure(
        configured_context=getattr(args,'max_length',None),
        configured_accum=getattr(args,'grad_accum',None))
    from .localprogress import restore_working, save_working, AsyncWorkingSaver, _tip
    from .paired_checkpoint_v75 import AsyncPairedSaver, snapshot_path as paired_path
    from .paired_recovery_v76 import recover as recover_paired_v76
    from .hf_mixed_datasets_v68 import source_selected as _v75_has_source
    # The paired v75 format is local-only. Non-AdamW and disk-backed actor
    # optimizers need a separately designed atomic moment protocol.
    _v75_paired_active=bool(getattr(args,'rl_algorithm','ppo')!='grpo' and _v75_has_source(args,'ppo') and
        getattr(args,'optimizer','adamw')=='adamw' and
        not getattr(args,'disk_optimizer_dir',None))
    if getattr(args,'critic_rollout_gossip',False):
        # The v75 paired file represents a LOCAL value state; v80 maintains
        # a separate atomic Critic+receipt snapshot under its own signed lane.
        _v75_paired_active=False
    if _v75_paired_active and not getattr(args,'critic_state_dir',None):
        # Durable local value state should not depend on the GUI having
        # provided this optional path; CLI elastic rooms get a private one.
        args.critic_state_dir=Path(str(journal.path)+'.critic')
    args._v75_paired_active=_v75_paired_active
    # v77: every Critic participant starts from an identical room-pinned
    # value-head baseline; the separate signed Critic journal is authoritative.
    # The original v75 paired file may restore local optimizer state, but the
    # Critic head is reconstructed from its OWN journal after that restore.
    critic_gossip=None
    trajectory_gossip=None
    critic_baseline=None
    def clear_startup_mixer_refs():
        args._v65_mixer = None
        args._v65_mixer_adapter = None
    startup.defer("startup mixer refs", clear_startup_mixer_refs, priority=-10)
    distributed_critic=bool(getattr(args,'distributed_critic',False))
    critic_journal_path=Path(str(args.journal)+'.critic-v78.sqlite3')
    if distributed_critic and Path(str(args.journal)+'.critic-v77.sqlite3').exists():
        raise PatchError('v77 Critic journal requires explicit migration; v78 has a distinct signed root lineage, start a new room')
    if distributed_critic:
        from .mixed_learning_v65 import build as _v77_build_mixer
        from .distributed_critic_v78 import critic_params as _v78_params
        import torch as _v77_torch
        args._v75_skip_legacy_critic=True
        try:
            with _v77_torch.random.fork_rng(devices=[]):
                _v77_torch.manual_seed(int(root_genesis[:16],16) % (2**63-1))
                initial_mixer=_v77_build_mixer(args)
                if initial_mixer is not None:
                    startup.defer("initial critic", lambda: initial_mixer.close(save=False))
        finally:
            args._v75_skip_legacy_critic=False
        if initial_mixer is None or initial_mixer.critic is None:
            raise PatchError('distributed Critic requires an active PPO dataset')
        critic_baseline=[p.detach().to(device="cpu",copy=True) for p in _v78_params(initial_mixer)]
        # Disallow silently upgrading a local-only v76 pair: unpublished
        # local value steps have no signed journal to reconstruct from.
        if paired_path(journal).exists() and not critic_journal_path.exists():
            raise PatchError('cannot adopt an old local-only Critic checkpoint in place; start a new v78 room')
        args._v65_mixer=initial_mixer
        args._v65_mixer_adapter=adapter
    paired_saver=AsyncPairedSaver()
    paired_exists=paired_path(journal).exists()
    if paired_exists and not _v75_paired_active:
        if (not getattr(args,'peer_local_objectives',False) or distributed_critic or
                (_v75_has_source(args,'ppo') and getattr(args,'rl_algorithm','ppo')!='grpo')):
            raise PatchError('paired v75 checkpoint exists but PPO critic or AdamW paired recovery is disabled')
        from .peer_datasets import retire_local_pair
        archived=retire_local_pair(journal)
        print('LOCAL OBJECTIVE CHANGE: archived local PPO/working snapshots; resuming verified signed Actor history, unpublished local steps not restored: '+', '.join(map(str,archived)),flush=True)
        paired_exists=False
    if (paired_exists and _v75_paired_active and not distributed_critic and
            getattr(args,'peer_local_objectives',False)):
        from .peer_datasets import critic_identity_changed, retire_local_pair
        if critic_identity_changed(journal,adapter,args):
            archived=retire_local_pair(journal)
            print('LOCAL CRITIC CHANGE: archived incompatible local Actor/Critic snapshots; preserving verified signed history: '+', '.join(map(str,archived)),flush=True)
            paired_exists=False
            # Prevent reloading an unrelated standalone Critic after the pair was archived.
            args._v75_skip_legacy_critic=True
    if paired_exists:
        # All actor + critic tensors are validated together before any apply.
        # Never fall back to a separately saved Critic on a mismatched WAL tip.
        from .mixed_learning_v65 import build as _v75_build_mixer
        args._v75_skip_legacy_critic=True
        try:
            pair_mixer=(initial_mixer if distributed_critic else _v75_build_mixer(args))
            if pair_mixer is not None and not distributed_critic:
                startup.defer("paired critic", lambda: pair_mixer.close(save=False))
            if pair_mixer is None or pair_mixer.critic is None:
                raise PatchError('paired v75 checkpoint requires a local PPO Critic')
            pair_mixer._v75_paired=True
            restored_steps,paired_recovery= recover_paired_v76(
                journal,adapter,optimizer,pair_mixer,verified_replay=True)
            if paired_recovery is not None and paired_recovery.mode=='reset':
                print('PAIRED AUTO-RECOVERY: signed history advanced '
                      f'{paired_recovery.previous_event_count} -> '
                      f'{paired_recovery.current_event_count}; '
                      'resetting uncommitted Actor optimizer and local Critic; '
                      f'old_checkpoint_local_steps={paired_recovery.previous_checkpoint_local_steps}',
                      flush=True)
            args._v65_mixer=pair_mixer
            args._v65_mixer_adapter=adapter
        finally:
            args._v75_skip_legacy_critic=False
    else:
        # SQLite remains on its owning event-loop thread; only tensor
        # restoration is sent to the model worker before training starts.
        restored_steps=await model_task(restore_working,journal,adapter,optimizer,
                                        journal_tip=_tip(journal),
                                        device=execution_device(args),model=model)
    if distributed_critic:
        from .distributed_critic_v78 import CriticGossip
        # Actor replay has already verified the signed genesis and events.
        # The Critic baseline is the same pinned HF value head or deterministic
        # seeded MLP head on every participant.
        # Actor lineage is independently certificate-verified. The Critic lane
        # always follows the immutable ROOT genesis, across certified epochs.
        critic_known_epochs={root_genesis}
        if epoch_boot is not None:
            from .critic_epochs_v78 import verified_epochs
            if generation_committee is None:
                raise PatchError('Critic cannot resume epochs without a pinned committee')
            if getattr(args,'generation_v2_trainer',False):
                from .epoch_certificate_v46 import CompactEpochLedger
                certified_ledger=CompactEpochLedger(
                    Path(str(args.journal)+'.generation-compact.sqlite3'),
                    room=args.room_id,peer=args.peer_id,committee=generation_committee,
                    signer=signer,trusted=trusted,genesis=root_genesis)
            else:
                from .online_generation import GenerationLedger
                certified_ledger=GenerationLedger(
                    Path(str(args.journal)+'.generation.sqlite3'),
                    room=args.room_id,peer=args.peer_id,committee=generation_committee,
                    signer=signer,trusted=trusted,genesis=root_genesis)
            try:
                critic_known_epochs=verified_epochs(certified_ledger,root_genesis,
                    epoch_boot.epoch,epoch_boot.current_genesis)
            finally:
                certified_ledger.close()
        critic_gossip=CriticGossip(critic_journal_path,root_genesis,args._v65_mixer,
            args.peer_id,signer=signer,public_key=room_pub if room_only else None,
            trusted=trusted,unsafe=False,max_bytes=args.max_journal_gb*1024**3,
            baseline=critic_baseline,lock=adapter.lock,
            allowed_actor_epochs=critic_known_epochs,actor_epoch=genesis)
        startup.own("critic gossip", critic_gossip)
        critic_baseline=None  # CriticGossip owns an independent CPU baseline
        args._v65_mixer._v75_paired=_v75_paired_active
        if getattr(args,'critic_rollout_gossip',False):
            from .trajectory_gossip_v82 import LohaVerifiedTrajectoryGossip
            trajectory_gossip=LohaVerifiedTrajectoryGossip(
                Path(str(args.journal)+'.trajectory-v82.sqlite3'),critic_gossip.genesis,args._v65_mixer,
                args.peer_id,signer,pub=room_pub if room_only else None,
                trusted=trusted,allowed_epochs=critic_gossip.known_actor_epochs,
                actor_epoch=genesis,max_bytes=min(args.max_journal_gb*1024**3,args._effective_patch_bytes) if args.max_journal_gb else args._effective_patch_bytes)
            startup.own('trajectory gossip', trajectory_gossip)
            print('V82 LOHA CHECKPOINT-VERIFIED TRAJECTORY REPLAY active; only fully reproduced behavior probabilities update Critic',flush=True)
        print('DISTRIBUTED CRITIC active signed_events='
              f'{critic_gossip.journal.count()} lane={critic_gossip.genesis[:16]}',flush=True)
    critic_step_lock=asyncio.Lock()
    # Initial RSS budget was measured before loading HF weights and adapters.
    # Rebase AUTO policy only if actual host/cgroup RAM has safe headroom.
    if resource_guard.refresh_auto_budget():
        print('KCIA RSS AUTO BUDGET recalibrated after model load: '
              f'{resource_guard.max_rss_bytes/1024**3:.2f} GiB',flush=True)
    # Once model/adapter and optimizer restoration have settled, the budget
    # must never grow simply because RSS continues growing over hours.
    resource_guard.freeze_auto_budget()
    working_saver=AsyncWorkingSaver()
    if restored_steps:
        print(f'elastic restored unfinished local block: {restored_steps} steps and AdamW state',flush=True)
    batch_iter=training_batches(args)
    from .batch_prefetch import OneAheadBatches
    # Critic steps fetch explicitly outside their lock; never prefetch a
    # separate stream that would reorder signed rollout / value observations.
    batch_prefetch=(OneAheadBatches(batch_iter) if
                    os.environ.get('KCIA_BATCH_PREFETCH','1') == '1' and
                    critic_gossip is None else None)
    if batch_prefetch is not None:
        startup.own("batch prefetch", batch_prefetch)
    else:
        startup.own("training iterator", batch_iter)
    loop=asyncio.get_running_loop()
    local_steps=restored_steps
    emitted=journal.next_seq(args.peer_id)-1  # do not display a false zero after restart
    from .scalable_sync_v15020 import partial_target_indices, apply_training_mask
    partial_selected=partial_target_indices(
        len(adapter.groups),args.partial_loha_fraction,emitted+1)
    apply_training_mask(adapter,partial_selected)
    if partial_selected is not None:
        print(f'KCIA SPARSE LOHA active_groups={len(partial_selected)}/{len(adapter.groups)} '
              f'next_event={emitted+1}; all P2P participants MUST run v150.20',flush=True)
    recent_loss=float('nan')
    # The GUI's auto-policy is a ceiling, not the observed training length.
    # v150.31 can lower this ceiling after an MPS OOM, without changing the
    # signed room manifest. Keep the original value for accurate diagnostics.
    configured_context_tokens=getattr(args,'max_length',None)
    if configured_context_tokens is not None:
        configured_context_tokens=int(configured_context_tokens)
        print(f'KCIA CONTEXT configured_max_tokens={configured_context_tokens} '
              f'effective_max_tokens={int(args.max_length)} '
              'batch_tokens=awaiting-first-batch',flush=True)
    from .live_telemetry import LocalTelemetry
    telemetry=LocalTelemetry(getattr(args,'telemetry_file',None),append=True)
    startup.own('telemetry', telemetry)
    total_steps=0
    last_local_seal_ms=0.0
    last_local_lock_ms=0.0
    last_local_stages_ms=(0.0,0.0,0.0,0.0)
    last_working_save_ms=0.0
    wan_last_egress=0
    if _wan_bandit is not None:
        # Shared monotonic charged-byte counter survives RTC generation churn.
        wan_last_egress=gossip_budget.traffic_bytes["gossip"]
    from .objective_metrics_v107 import objective_snapshot
    def record_telemetry(state='training', force=False):
        telemetry.record(steps=total_steps,loss=recent_loss,emitted=emitted,
            inbound_applied=inbound_pipeline.applied,
            inbox=inbound_pipeline.queue.qsize(),
            channels=sum(bool(s.node and s.node.connected.is_set()) for s in slots.values()),
            state=state,force=force,
            objective_metrics=objective_snapshot(args),
            context_configured_tokens=configured_context_tokens,
            context_effective_tokens=(int(args.max_length) if getattr(args,'max_length',None) is not None else None),
            context_batch_tokens=getattr(args,'_kcia_last_batch_tokens',None),
            context_valid_tokens=getattr(args,'_kcia_last_valid_tokens',None),
            verify_ms=inbound_pipeline.last_check_ms,
            apply_ms=inbound_pipeline.last_commit_ms,
            inbound_duplicates=inbound_pipeline.duplicates,
            push_mib=sum(s.node.push_sent_wire_bytes for s in slots.values() if s.node)/(1024*1024),
            repair_mib=sum(s.node.repair_sent_wire_bytes for s in slots.values() if s.node)/(1024*1024),
            lock_wait_ms=inbound_pipeline.last_lock_wait_ms,
            journal_ms=inbound_pipeline.last_journal_ms,
            weight_apply_ms=inbound_pipeline.last_weight_apply_ms,
            local_seal_ms=last_local_seal_ms,
            local_lock_ms=last_local_lock_ms,
            local_export_ms=last_local_stages_ms[0],
            local_verify_ms=last_local_stages_ms[1],
            local_journal_ms=last_local_stages_ms[2],
            local_apply_ms=last_local_stages_ms[3],
            working_save_ms=working_saver.disk_ms,
            publish_steps=max(runtime_publish_floor(),_wan_cadence_target),
            bandit_trials=(_wan_bandit.samples if _wan_bandit else 0),
            bandit_gain_per_1000=(_wan_bandit.last_improvement if _wan_bandit else None),
            bandit_signed_mib_per_step=(_wan_bandit.last_wire_per_step if _wan_bandit else None),
            bandit_net_utility=(_wan_bandit.last_utility if _wan_bandit else None),
            aggregation_events=inbound_pipeline.aggregate_events,
            aggregation_batches=inbound_pipeline.aggregate_batches,
            aggregation_saved_mib=sum(s.node.aggregate_bytes_avoided for s in slots.values()
                                      if s.node)/(1024*1024),
            accuracy=(getattr(args,'_latest_accuracy',None) if
                      float(getattr(args,'pt_weight',1.))>0 else
                      getattr(getattr(args,'_v65_mixer',None),'last_sft_accuracy',None)),
            pt_accuracy=(getattr(args,'_v107_pt_accuracy',getattr(args,'_latest_accuracy',None))
                         if float(getattr(args,'pt_weight',1.))>0 else None),
            sft_accuracy=(getattr(getattr(args,'_v65_mixer',None),'last_sft_accuracy',None)
                          if float(getattr(args,'sft_weight',0.))>0 else None),
            sft_preference_accuracy=(getattr(getattr(args,'_v65_mixer',None),'last_sft_preference_accuracy',None)
                                     if float(getattr(args,'sft_pref_coef',0.))>0 else None),
            ppo_reward=((getattr(args,'_v65_ppo_metrics',None) or {}).get('reward')
                        if float(getattr(args,'ppo_weight',0.))>0 else None),
            ppo_kl=((getattr(args,'_v65_ppo_metrics',None) or {}).get('kl')
                    if float(getattr(args,'ppo_weight',0.))>0 else None),
            ppo_reference_match=((getattr(args,'_v65_ppo_metrics',None) or {}).get('reference_match')
                                 if float(getattr(args,'ppo_weight',0.))>0 else None),
            ppo_critic_loss=((getattr(args,'_v65_ppo_metrics',None) or {}).get('critic_loss')
                             if float(getattr(args,'ppo_weight',0.))>0 else None),
            peer_id=args.peer_id,
            membership_count=living_count(),
            connected_peers=[slot.peer for slot in slots.values()
                             if slot.node and slot.node.connected.is_set()][:8])
    shutdown=asyncio.Event()
    previous_signals={}
    installed_signals=set()
    def restore_signals():
        for sig in installed_signals:
            try: loop.remove_signal_handler(sig)
            except (RuntimeError, NotImplementedError): pass
        for sig, handler in previous_signals.items():
            if handler is None: continue
            try: signal.signal(sig,handler)
            except ValueError: pass
    startup.defer("signal handlers", restore_signals)
    for sig in (signal.SIGTERM, signal.SIGINT):
        previous_signals[sig]=signal.getsignal(sig)
        try:
            loop.add_signal_handler(sig, shutdown.set)
            installed_signals.add(sig)
        except (NotImplementedError, RuntimeError):
            signal.signal(sig,lambda _signum,_frame: shutdown.set())
    from .gui_worker_guard import bind_windows_shutdown
    windows_stop_task=bind_windows_shutdown(loop,shutdown)
    if windows_stop_task is not None:
        startup.defer('Windows graceful stop watcher',windows_stop_task.cancel,always=True)
    last_control=0.0; last_config=0.0; first_boot=loop.time()
    staleness_wait_since=0.0
    # A cold join may NEVER optimize from genesis before the current network
    # state has been fetched. A recovering peer with durable history can keep
    # working in a genuine signaling outage.
    from .join_guard import initial_join_decision
    initial_complete=False
    # Restore evidence of a previously successful room handshake. This is
    # durable metadata, not a claim that the room is currently reachable.
    signaling_seen = journal.db.execute(
        "SELECT 1 FROM meta WHERE name='room_confirmed' AND value='1'").fetchone() is not None
    last_join_report=0.0
    next_checkpoint=(journal.count()//args.checkpoint_every+1)*args.checkpoint_every if args.checkpoint_every else None
    # Full-state catch-up is mandatory for fresh room members. Durable peers
    # continue from their local replayable journal without re-downloading.
    persisted_ready = journal.db.execute(
        "SELECT 1 FROM meta WHERE name='initial_ready' AND value='1'").fetchone() is not None
    # Initial genesis only: thereafter every verified member has equal rights.
    # Once founder training starts, another participant joining must not
    # reactivate the cold-join guard (this was the old-window deadlock).
    from .join_guard import BootstrapState
    bootstrap=BootstrapState.restored(persisted_ready if room_only else True)
    # The room creator has the immutable generation-owner private key; its
    # attestation lets a clean Colab peer auto-import exact .fstate bytes rather
    # than guessing a hash based on seed/model name.  Owner private keys never
    # leave the source machine.
    from .genesis_autosync_v1509 import attest_source, context_digest
    genesis_attestation=None
    if room_only and args.state_base and getattr(args,'room_manifest',None) and 'generation' in room_manifest:
        genesis_attestation=await asyncio.to_thread(attest_source,
            manifest=room_manifest,manifest_path=Path(args.room_manifest),room=args.room_id,
            genesis_input=genesis_input,genesis=root_genesis,
            archive=Path(args.state_base),max_bytes=args.max_state_gb*1024**3)
    snapshot_tips={}
    received_snapshots={}
    received_hashes={}
    history_reported_at={}
    snapshot_history_mismatches={}
    last_snapshot_report=0.0
    snapshot_pool=SnapshotProviderPool()

    def update_roster():
        desired=dict(roster)
        if room_only:
            # Signaling sends exactly the bounded direct-neighbor view.
            # Preserve it during outages; do not infer a full room roster or
            # union stale+new neighborhoods (which would exceed the cap).
            close_peers=set(lobby.members)
            desired={peer:(pair_room(args.room_id,args.peer_id,peer),None) for peer in close_peers}

        if args.roster_file:
            desired.update(read_roster(args.roster_file,args.peer_id))
        for peer, (room,key) in desired.items():
            raw=key.read_bytes() if key else None
            if peer in key_bytes and raw is not None and key_bytes[peer]!=raw:
                raise PatchError('peer public key rotation requires explicit, audited migration')
            if key: store_pin(peer,raw,verifier_from_pem(key))
            if not room_only and not args.unsafe_unsigned and not key:
                raise PermissionError(f'peer {peer} lacks pinned key')
            old=slots.get(peer)
            if old and (old.room!=room or old.key_path!=key):
                raise PatchError('roster entry room/key changed while running; restart safely')
            if old is None:
                slots[peer]=PeerSlot(peer,room,key)
                print(f'peer registered: {peer}',flush=True)
        for peer,slot in list(slots.items()):
            slot.disabled=peer not in desired
            # The lobby sends explicit departure notifications. Remove inert
            # PeerSlot objects after their link has stopped, so months of
            # joins/leaves cannot grow the in-memory roster without bound.
            # Authenticated event history remains DURABLE in the SQLite journal.
            if (room_only and lobby.online and slot.disabled and slot.task is None
                    and (slot.retiring is None or slot.retiring.done())):
                del slots[peer]

    def active_count():
        now=time.monotonic()
        # active = authenticated DataChannels, independent of slow model-sync.
        # Report "synced" separately to avoid masking successful WebRTC links.
        return 1+sum(1 for s in slots.values() if not s.disabled and s.node and
                     s.node.connected.is_set() and s.node.verified_at>0 and
                     now-s.node.verified_at < args.peer_timeout)

    def synced_count():
        now=time.monotonic()
        return 1+sum(1 for s in slots.values() if not s.disabled and s.node and
                     s.node.connected.is_set() and s.node.ready and
                     now-s.node.verified_at < args.peer_timeout)

    def living_count():
        if room_only:
            # Group membership is maintained by the signaling service.
            # In the bounded four-ring topology at most eight neighbors
            # connect directly, so neighbor count is NOT a FedAvg divisor.
            if lobby.online:return lobby.online_count
            # Outage: use ONLY recent authenticated DataChannel heartbeats.
            now=time.monotonic()
            return 1+sum(1 for s in slots.values() if not s.disabled and s.node and
                         s.node.connected.is_set() and s.node.ready and
                         now-s.node.verified_at < args.peer_timeout)
        now=time.monotonic()
        return 1+sum(1 for s in slots.values() if not s.disabled and s.node is not None
                     and s.node.connected.is_set() and s.node.ready
                     and now-s.node.verified_at < args.peer_timeout)

    def runtime_publish_floor():
        return max(args.diloco_inner_steps, _wan_cadence_floor,
                   adaptive_publish_steps(args.local_steps,living_count(),
                       max_steps=getattr(args,'max_sync_steps',64))
                   if getattr(args,'adaptive_sync',True) else args.local_steps)

    async def fanout(wire: bytes, *, exclude_peer: str | None = None,
                     origin_peer: str | None = None):
        # V18: do NOT push every signed, multi-MiB update to every neighbor.
        # The ring-forward route and a deterministic shortcut carry live
        # updates; signed frontier/NEED inventory performs lossless repair.
        # Exact replicas still eventually require each original event, so this
        # avoids redundant uploads rather than claiming sublinear information.
        from .wan_bandit import eligible_live_push_slots
        eligible=eligible_live_push_slots(
            slots,now=time.monotonic(),peer_timeout=args.peer_timeout)
        fanout_limit=getattr(args,'push_fanout',PUSH_FANOUT_DEFAULT)
        seed=hashlib.blake2b(wire[:1024],digest_size=16).digest()
        chosen=selective_push_targets(args.peer_id,eligible,
                        exclude_peer=exclude_peer,origin_peer=origin_peer,
                        event_seed=seed,fanout=fanout_limit)
        # Share one hash computation for this signed payload across recipients.
        # Do not copy the payload: SharedWire only holds the existing bytes.
        shared = SharedWire(wire) if chosen else None
        for index,peer in enumerate(chosen):
            node=eligible[peer].node
            if not allow_speculative_push(node,len(wire),shortcut=index>0):
                node.gossip_deferred_pushes+=1
                continue  # durable journal + frontier/NEED repair
            # Journal frontier/NEED repair discovers an omitted event;
            # never drop it from the durable history.
            node.try_enqueue(shared)

    inbound_commit_lock=asyncio.Lock()

    def check_live_mutations():
        # A failed durable apply must not be followed by a signed seal/export.
        inbound_pipeline.check()
        if getattr(engine, "_mutation_failed", False):
            raise RuntimeError("signed weight application failed; verified replay required")
        if network_receiver_task is not None and network_receiver_task.done() and not network_receiver_task.cancelled():
            network_receiver_task.result()
        from .mutation_guard import require_optimizer_healthy
        require_optimizer_healthy(optimizer)
        mixer=getattr(args,'_v65_mixer',None)
        if mixer is not None:
            require_optimizer_healthy(getattr(mixer,'critic_optim',None))

    async def seal_if_needed():
        nonlocal local_steps,emitted,optimizer,last_local_seal_ms,last_local_lock_ms,last_local_stages_ms,last_working_save_ms
        nonlocal _wan_cadence_target,_wan_cadence_floor,partial_selected,wan_last_egress
        check_live_mutations()
        if not local_steps: return True
        # Only unfinished accumulation needs one final optimizer step.
        if pending[0]:
            def finish_optimizer_step():
                with adapter.lock:
                    from .accumulation import commit_actor_window
                    commit_actor_window(adapter,optimizer,args,pending[0])
            await model_task(finish_optimizer_step,device=execution_device(args),model=model)
            pending[0]=0
            mps_replay.reset()
        seal_started=time.monotonic()
        # A prepared local update can be tens of MiB.  The earlier per-step
        # 512-MiB check does not guarantee room for this *signed* append.
        # The append's preflight raises DiskPressureError BEFORE any durable
        # insert; do not let it unwind the whole P2P worker or drop this update.
        # Re-export only after enough space exists, without making another
        # optimizer step or changing the local sequence number.
        seal_disk_wait_logged=0.
        estimated_wire=max(8*1024**2,
            min(int(args._effective_patch_bytes),
                int(adapter.counts().get('patch',0))*8 + 8*1024**2))
        while True:
            try:
                async with inbound_commit_lock:
                    check_live_mutations()
                    last_local_lock_ms=(time.monotonic()-seal_started)*1000
                    wire=await engine.seal_local_responsive(1,dtype=args.wire_dtype,
                                                            max_wire_bytes=args._effective_patch_bytes,
                                                            selected_targets=partial_selected)
                break
            except DiskPressureError as exc:
                estimated_wire=max(estimated_wire,int(getattr(exc,'additional_bytes',0)))
                recovery=await _storage_budget.recover(force=True)
                if recovery.get('status') not in ('cooldown','healthy'):
                    print('KCIA SIGNED SEAL ONLINE GC: '+str(recovery)[:800],flush=True)
                print(f'KCIA SIGNED SEAL DISK HOLD: {exc}; event retained in local '
                      'adapter; signed history untouched; waiting for free space',flush=True)
                from .signed_append_wait_v15049 import wait_for_signed_append_capacity
                def report_seal_wait(_exc):
                    nonlocal seal_disk_wait_logged
                    now=time.monotonic()
                    if now-seal_disk_wait_logged>=30.:
                        seal_disk_wait_logged=now
                        print('KCIA SIGNED SEAL STILL WAITING: insufficient '
                              'space for pending signed event; keeping peers online',flush=True)
                    record_telemetry('disk-pressure')
                ready=await wait_for_signed_append_capacity(
                    journal.path,reserve_mib=journal.min_free_mib,
                    additional_bytes=estimated_wire,shutdown=shutdown,
                    on_hold=report_seal_wait,
                    on_pressure_async=live_eval_during_disk_hold)
                if not ready:
                    print('KCIA SIGNED SEAL DEFERRED ON SHUTDOWN: insufficient '
                          'capacity; last successfully signed events remain durable',flush=True)
                    return False
        _storage_budget.observe_signed_wire(len(wire))
        last_local_seal_ms=(time.monotonic()-seal_started)*1000
        last_local_stages_ms=getattr(engine,'last_local_seal_stages_ms',(0.0,0.0,0.0,0.0))
        block_steps=local_steps
        emitted+=1;local_steps=0
        # Only the NEXT local training block changes gradient admission.
        partial_selected=partial_target_indices(
            len(adapter.groups),args.partial_loha_fraction,emitted+1)
        apply_training_mask(adapter,partial_selected)
        if _wan_cadence_enabled:
            # React immediately to larger patches, but recover after sustained
            # smaller patches. Never mutate adapter shape or optimizer.
            _wan_cadence_floor=_wan_floor_tracker.observe(_wan_recommend(
                parameters=_wan_parameter_count,observed_patch_bytes=len(wire),
                baseline=_wan_baseline,maximum=max(1024,_wan_baseline)))
        if _wan_bandit is not None:
            # Only count live, authenticated, ready recipients up to the
            # actual push fanout. A room with 8 neighbors but push_fanout=2
            # must NOT be charged for eight copies of every giant LoHA event.
            from .wan_bandit import live_push_recipients
            connected=live_push_recipients(
                slots,fanout=getattr(args,'push_fanout',PUSH_FANOUT_DEFAULT),
                now=time.monotonic(),peer_timeout=args.peer_timeout)
            # Account for actual charged gossip bursts, including partial
            # transfers and retired channels, not only completed sends.
            current_egress=gossip_budget.traffic_bytes['gossip']
            observed_egress=current_egress-wan_last_egress
            wan_last_egress=current_egress
            next_minimum=runtime_publish_floor()
            valid=_wan_bandit.observe(steps=block_steps,signed_bytes=len(wire),
                                      inbound_applied=inbound_pipeline.applied,
                                      recipients=connected,
                                      measured_egress_bytes=observed_egress,minimum=next_minimum)
            next_steps=_wan_bandit.selected
            if next_steps!=_wan_cadence_target:
                print(f'KCIA WAN BANDIT updated_steps={next_steps} '
                      f'previous={_wan_cadence_target} trials={_wan_bandit.samples} '
                      f'loss_gain_per_1000={_wan_bandit.last_improvement} '
                      f'signed_patch_mib={len(wire)/(1024**2):.2f} '
                      f'estimated_utility={_wan_bandit.last_prediction}',flush=True)
            _wan_cadence_target=next_steps
            if emitted%5==0:
                print(f'KCIA WAN BANDIT status steps={_wan_cadence_target} '
                      f'valid_observation={valid} samples={_wan_bandit.samples} '
                      f'patch_mib={len(wire)/(1024**2):.2f}',flush=True)
        elif _wan_cadence_enabled:
            new_target=_wan_cadence_floor
            if new_target!=_wan_cadence_target:
                print(f'KCIA WAN AUTO CADENCE updated_steps={new_target} '
                      f'patch_bytes={len(wire)} previous={_wan_cadence_target}',flush=True)
            _wan_cadence_target=new_target
        if engine.should_reinitialize(emitted):
            # When outer optimizer mode is enabled with --reset-opt-on-reinit,
            # clear stale AdamW moments belonging to the old random factor basis.
            if getattr(engine, 'outer_enabled', False) and getattr(args, 'reset_opt_on_reinit', True):
                optimizer.state.clear()
                optimizer.zero_grad(set_to_none=True)
                print(f'RELORA REFRESH event={emitted} factors=reset '
                      f'optimizer=preserved moments=reset base=preserved',flush=True)
            else:
                optimizer.zero_grad(set_to_none=True)
                print(f'RELORA REFRESH event={emitted} factors=reset '
                      f'optimizer=preserved moments=preserved base=preserved',flush=True)
        nonlocal_optimizer[0]=optimizer
        # The signed event is durable independently. Optimizer moments are
        # local-only; persist them less frequently than large signed updates.
        # A crash between snapshots replays ALL signed updates; only the
        # uncheckpointed AdamW moments are lost (explicit durability tradeoff).
        if emitted % getattr(args,'working_save_every',10) == 0:
            from .localprogress import _tip
            async with inbound_commit_lock:
                check_live_mutations()
                tip=_tip(journal)
                mixer=getattr(args,'_v65_mixer',None)
                if _v75_paired_active and mixer is not None and mixer.critic is not None:
                    await paired_saver.checkpoint(journal,adapter,optimizer,mixer,0,
                                                   journal_tip=tip,memory_guard=resource_guard)
                    last_working_save_ms=paired_saver.disk_ms
                else:
                    await working_saver.checkpoint(journal,adapter,optimizer,0,journal_tip=tip,
                                                    memory_guard=resource_guard)
                    last_working_save_ms=working_saver.disk_ms
        await fanout(wire)
        # A local materialization does NOT prune active signed gossip history.
        # It removes the O(all events) replay bottleneck on subsequent boots.
        if (getattr(args,'fast_resume_every',32) > 0 and
                emitted % getattr(args,'fast_resume_every',32) == 0):
            await save_fast_resume_cache()
        record_telemetry(force=True)
        print(f'elastic local event={emitted}, living={living_count()}, active={active_count()}, bytes={len(wire)}',flush=True)
        return True

    async def save_fast_resume_cache():
        from .fast_resume_v85 import save as save_committed_base
        try:
            # Ingress/model changes are fenced for the ENTIRE export. The
            # BOTH SQLite cursors are captured and rechecked on the owning
            # event-loop thread. The model worker only serializes tensors and
            # must never call journal/carry SQLite methods (v98 fix).
            async with inbound_commit_lock:
                check_live_mutations()
                point=journal.fast_resume_cursor()
                carry_point=(carry_archive.journal.fast_resume_cursor()
                             if carry_archive is not None else None)
                # No signed changes means that a confirmed ORIGINAL GENESIS
                # FOUNDER can reload the pinned genesis instead of spending
                # ~2 GiB on an identical optional fast-resume copy.  This
                # must NOT be applied to peers admitted via a full snapshot:
                # their zero-event base may be the sole durable newer state.
                from .disk_budget_v15043 import can_skip_empty_founder_resume
                founder=journal.db.execute(
                    "SELECT value FROM meta WHERE name='genesis_founder_v15043'").fetchone()
                if can_skip_empty_founder_resume(point,carry_point,
                                                  bool(founder and founder[0]=='1')):
                    return
                await model_task(
                    save_committed_base,journal,engine,device=execution_device(args),model=model,
                    max_state_bytes=args.max_state_gb*1024**3,
                    shard_bytes=args.shard_mb*1024**2,cursor=point,
                    carry_archive=carry_archive,carry_cursor=carry_point)
                if (journal.fast_resume_cursor()!=point or
                        (carry_archive is not None and
                         carry_archive.journal.fast_resume_cursor()!=carry_point)):
                    raise PatchError('journal/carry cursor changed under snapshot ingress fence')
        except (PatchError,OSError,ValueError,RuntimeError,sqlite3.ProgrammingError) as exc:
            # Optional local performance cache must never turn a healthy
            # signed training journal into an unavailable model.
            log.warning('materialized fast resume deferred: %s',exc)

    pending=[0]
    last_autosave_resume_attempt = [float('-inf')]
    # WAN pilot: keep an immutable snapshot offer across transient ICE drops.
    # Previously the connection-only hold resumed training as soon as SCTP
    # closed, changing the signed event frontier on every retry and defeating
    # content-addressed shard reuse. Bounded pilot-only lease (15 minutes).
    snapshot_pilot_holds: dict[str, float] = {}

    async def maybe_materialize_resume_periodically(*, pressure_hold=False):
        """Persist remote/carry-only progress, even with ZERO local seals.

        v85 saved only after N locally emitted updates and on clean exit.
        A receiver or a pressure-paused solo peer can therefore go through
        millions of signed receipts without ever writing a reusable snapshot.
        The user must have opted into fast resume (default N=32); keep
        repeated failed full-model exports bounded by a five-minute interval.
        """
        if getattr(args, 'fast_resume_every', 32) <= 0 or local_steps:
            return
        if not initial_complete and room_only:
            return
        if bootstrap.fresh_join and not bootstrap.snapshot_installed:
            return
        stamp = loop.time()
        min_interval = 120.0 if pressure_hold else 300.0
        if stamp - last_autosave_resume_attempt[0] < min_interval:
            return
        from .fast_resume_v85 import _pointer, root_for
        p = _pointer(root_for(journal))
        current = journal.fast_resume_cursor()
        carried = (carry_archive.journal.fast_resume_cursor()
                   if carry_archive is not None else None)
        from .disk_budget_v15043 import can_skip_empty_founder_resume
        founder=journal.db.execute(
            "SELECT value FROM meta WHERE name='genesis_founder_v15043'").fetchone()
        if can_skip_empty_founder_resume(current,carried,
                                         bool(founder and founder[0]=='1')):
            return
        covered = (p is not None and p.get('genesis') == journal.genesis and
                   p.get('cursor') == current and
                   ((p.get('carry') is None and carried is None) or
                    (isinstance(p.get('carry'), dict) and carried is not None and
                     p['carry'].get('genesis') == carry_archive.genesis and
                     p['carry'].get('cursor') == carried)))
        if covered:
            return
        # 5-min backoff is for unsuccessful export attempts, too.  The caller
        # is on the trainer loop and has no outstanding unsealed local step.
        last_autosave_resume_attempt[0] = stamp
        await save_fast_resume_cache()

    async def loop_stall_watchdog(stop, *, period=.5, warn_after=.75):
        """Spot ICE/DTLS scheduling stalls early, with bounded log volume.

        A missed consent check can kill a functioning peer even though signed
        model traffic is healthy. This is diagnostic: we never alter aiortc's
        consent/authentication policy or fake a successful heartbeat.
        """
        before=time.monotonic()
        last_warning=float('-inf')
        while not stop.is_set():
            try:
                await asyncio.wait_for(stop.wait(),timeout=period)
                return
            except asyncio.TimeoutError:
                pass
            current=time.monotonic()
            lag=max(0.0,current-before-period)
            if lag>warn_after and (current-last_warning>=15.0 or lag>4.0):
                log.warning('TRAINER EVENT LOOP STALL %.3fs; RTC ICE consent and '
                            'signed gossip timers may be delayed',lag)
                last_warning=current
            before=current

    async def heartbeat_daemon():
        await pump_heartbeats(slots, shutdown,
                              interval=args.heartbeat_interval,
                              peer_timeout=args.peer_timeout)

    async def stop_slot(slot:PeerSlot, *, preserve_completed=False):
        """Retire an RTC generation without blocking every other live peer.

        aiortc.close() can itself await ICE/SCTP shutdown. Keep the retirement
        tracked; do not start a new generation until the previous one has
        closed. A slow cleanup keeps only this slot unavailable. A stop/start
        racing with a callback cannot revive a stale slot.node.
        """
        previous=slot.task
        previous_node=slot.node
        slot.task=None
        slot.node=None
        if previous is None:
            if previous_node is not None:
                previous_node.retire_receive(preserve_completed=preserve_completed)
            return
        previous.cancel()
        prior_retirement=slot.retiring
        async def retire():
            try:
                done,pending=await asyncio.wait({previous},timeout=15.)
                if pending:
                    log.warning('RTC peer %s teardown exceeded 15s; waiting for old generation',slot.peer)
                await await_worker_boundary(asyncio.gather(
                    *([prior_retirement] if prior_retirement is not None else []),
                    previous,return_exceptions=True))
            except asyncio.CancelledError:
                # Do not abandon a worker on repeated teardown cancellation.
                await await_worker_boundary(asyncio.gather(
                    *([prior_retirement] if prior_retirement is not None else []),
                    previous,return_exceptions=True))
                raise
        slot.retiring=asyncio.create_task(retire(),name='rtc-retire-'+slot.peer)
        if previous_node is not None:
            previous_node.retire_receive(preserve_completed=preserve_completed)
        # Fast close finishes inline. A slow one is supervised, not awaited by
        # the entire training/gossip loop.
        await asyncio.wait({slot.retiring},timeout=.05)

    # This feature is intentionally opt-in: a TURN relay may be slower or
    # unavailable on restrictive hosts. Keep the currently working direct path
    # unless three authenticated sub-90-second disconnections recur.
    relay_fallback_env=os.environ.get('KCIA_RTC_RELAY_FALLBACK','0').strip().lower()
    if relay_fallback_env not in ('0','1','false','true'):
        raise ValueError('KCIA_RTC_RELAY_FALLBACK must be 0/1 or false/true')
    relay_fallback_enabled=relay_fallback_env in ('1','true')

    def note_transport_disconnected(slot:PeerSlot, node:ElasticNode, now:float) -> None:
        if node.last_authenticated_at <= 0 or not node.connected_since:
            return
        authenticated_seconds=max(0.0,now-node.last_authenticated_at)
        slot.retry_path.disconnected(now=now,
                                     authenticated_seconds=authenticated_seconds,
                                     was_relay=node.turn_only)
        if relay_fallback_enabled and authenticated_seconds < 90:
            log.info('RTC PATH HEALTH peer=%s age=%.1fs direct_short_drops=%d '
                     'relay_cooldown_s=%.1f',slot.peer,authenticated_seconds,
                     slot.retry_path.recent_direct_drops,
                     max(0.,slot.retry_path.relay_cooldown_until-now))

    def retry_delay(slot:PeerSlot) -> float:
        # Per-direction deterministic jitter prevents symmetric peer resets.
        seed=f'{args.peer_id}/{slot.peer}/{slot.retries}'.encode('ascii')
        fraction=int.from_bytes(hashlib.sha256(seed).digest()[:2],'big') / 65535
        return min(60.,2.**min(slot.retries,6)) + 0.25 + fraction

    def accept_authenticated_peer(peer: str, pub64: str, verifier):
        """Persist first verified hello key for future and relayed events.

        Never trust the advertised peer ID alone: ElasticNode has already
        verified the Ed25519 signature and key-derived identity.
        """
        from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        raw=base64.b64decode(pub64,validate=True)
        pem=Ed25519PublicKey.from_public_bytes(raw).public_bytes(Encoding.PEM,PublicFormat.SubjectPublicKeyInfo)
        store_pin(peer,pem,verifier)

    async def start_slots(now):
        for slot in list(slots.values()):
            if slot.retiring is not None:
                if not slot.retiring.done():
                    continue
                await asyncio.gather(slot.retiring,return_exceptions=True)
                slot.retiring=None
            if slot.blocked_reason:
                continue  # explicit intervention required; never infinite auth retry
            if slot.disabled:
                if slot.task: await stop_slot(slot)
                continue
            node=slot.node
            # Authentication failures must not be reclassified as transient
            # negotiation/heartbeat timeouts while the signaling task unwinds.
            if slot.task and node is not None and isinstance(node.last_error,HandshakeError):
                slot.blocked_reason=str(node.last_error)
                await stop_slot(slot)
                print(f'PEER BLOCKED peer={slot.peer} error={slot.blocked_reason}',flush=True)
                continue
            # A closed DataChannel is terminal even when the Mummy signaling
            # socket is still open. Do not wait for the initial 120s ICE
            # negotiation timeout before releasing this stale peer task.
            if (slot.task and node is not None and node.link_closed.is_set()
                    and not isinstance(node.last_error, HandshakeError)):
                log.warning('peer %s SCTP DataChannel closed; scheduling reconnect: %s',
                            slot.peer, node.last_error or 'remote closed channel')
                note_transport_disconnected(slot,node,now)
                await stop_slot(slot)
                slot.retries=min(slot.retries+1,6)
                slot.retry_after=now+retry_delay(slot)
                slot.stable_since=0
                slot.heartbeat_warned=False
                continue
            if slot.task and node is not None and node.connected.is_set():
                if node.verified_at:
                    age=now-node.verified_at
                    if age>args.peer_timeout and not slot.heartbeat_warned:
                        log.warning('peer %s signed heartbeat delayed %.1fs; '
                                    'excluding from active count but keeping SCTP open',
                                    slot.peer,age)
                        slot.heartbeat_warned=True
                    elif age<=args.peer_timeout and slot.heartbeat_warned:
                        log.info('peer %s signed heartbeat recovered; connection retained',
                                 slot.peer)
                        slot.heartbeat_warned=False
                # Give a healthy authenticated connection time to stabilize.
                if node.verified_at and not slot.stable_since:
                    slot.stable_since=now
                if slot.stable_since and now-slot.stable_since>=max(args.peer_timeout,10):
                    slot.retries=0
                # Losing a few signed heartbeats is not proof that an open
                # SCTP connection is dead (slow MPS/CPU training, congestion,
                # large state transfers). Keep the transport for a longer
                # probe window; liveness counts still expire conservatively.
                if now-max(node.verified_at,node.connected_since)>max(args.peer_timeout*4,120):
                    log.warning('peer %s signed heartbeat stalled for %.1fs; reconnecting phase=%s ice=%s rtc=%s',
                                slot.peer,now-node.verified_at,node.phase,node.ice_state,node.rtc_state)
                    await stop_slot(slot)
                    slot.retries=min(slot.retries+1,6)
                    slot.retry_after=now+retry_delay(slot)
                    slot.stable_since=0
                    continue
            # ICE negotiation frequently takes >30 seconds for restrictive NATs.
            # Do NOT close both WebSockets just because gather is still running.
            if (slot.task and node is not None and
                not node.connected.is_set() and now-slot.started_at>120.0):
                log.warning('peer %s negotiation timeout phase=%s role=%s ice=%s rtc=%s',
                            slot.peer,node.phase,node.role,node.ice_state,node.rtc_state)
                await stop_slot(slot)
                slot.retries=min(slot.retries+1,6)
                slot.retry_after=now+retry_delay(slot)
                slot.stable_since=0
                continue
            if slot.task and slot.task.done():
                if not slot.task.cancelled():
                    error=slot.task.exception()
                    if error:log.warning('peer %s disconnected: %s',slot.peer,error)
                fatal=slot.node.last_error if slot.node is not None else None
                if node is not None and not isinstance(fatal,HandshakeError):
                    note_transport_disconnected(slot,node,now)
                await stop_slot(slot)
                if isinstance(fatal,HandshakeError):
                    slot.blocked_reason=str(fatal)
                    print(f'PEER BLOCKED peer={slot.peer} error={slot.blocked_reason}',flush=True)
                    continue
                slot.retries=min(slot.retries+1,6)
                slot.retry_after=now+retry_delay(slot)
                slot.stable_since=0
                slot.heartbeat_warned=False
            if slot.task is None and now>=slot.retry_after:
                if room_only:
                    import importlib.util
                    if importlib.util.find_spec('aiortc') is None:
                        raise RuntimeError('Detected another room peer, but aiortc is missing '
                                           'from this training Python environment. '
                                           'Install with: python -m pip install aiortc')
                probe_relay=(room_only and not getattr(args,'relay_only',False) and
                    slot.retry_path.next_relay(now=now,enabled=relay_fallback_enabled))
                if probe_relay:
                    log.warning('RTC PATH FALLBACK peer=%s three short authenticated drops; '
                                'testing TURN-only for this reconnect',slot.peer)
                node=ElasticNode((lobby.active_url if room_only and lobby.online else args.ws),slot.room,args.token,origin=args.peer_id,
                    turn_only=probe_relay, gossip_budget=gossip_budget, receive_budget=receive_budget, send_budget=send_budget,
                    remote=slot.peer,genesis=genesis,unsafe=args.unsafe_unsigned,
                    max_bytes=args._effective_patch_bytes, signer=signer,
                    verifier=trusted.get(slot.peer),
                    public_key=room_pub if room_only else None,
                    on_authenticated=accept_authenticated_peer if room_only else None,
                    snapshot_store=snapshot_store if room_only else None,
                    snapshot_offer_store=outgoing_store if room_only else None,
                    enable_generation=(generation_committee is not None or auto_committee is not None),
                    enable_delta_first=delta_live_enabled,
                    generation_root=root_genesis if (generation_committee is not None or auto_committee is not None) else None,
                    snapshot_recv=snapshot_recv if room_only else None,
                    snapshot_limit=args.max_state_gb*1024**3,
                    genesis_bootstrap=(dict(
                        room=args.room_id,manifest_sha=manifest_digest(room_manifest),
                        manifest_data=room_manifest,genesis_input=genesis_input,
                        attestation=genesis_attestation,
                        source_file=Path(args.state_base) if genesis_attestation is not None else None,
                        destination=(Path(str(args.journal)+'.genesis-incoming')
                            if (getattr(args,'auto_state',False) and bootstrap.fresh_join
                                and journal.count()==0 and not persisted_ready)
                            else None),
                        max_bytes=args.max_state_gb*1024**3)
                        if room_only and args.state_base and 'generation' in room_manifest else None))
                node.lookup_requested_event=journal.get
                node.lookup_requested_event_async=journal.get_async
                node.lookup_requested_event_size=journal.wire_size
                slot.node=node
                slot.started_at=now
                slot.task=asyncio.create_task(node.run(),name='elastic-'+slot.peer)
                log.info('connecting peer=%s pair=%s retry=%d',slot.peer,slot.room[:12],slot.retries)

    async def send_full_snapshot(slot) -> bool:
        nonlocal optimizer
        node=slot.node
        if node is None or node.snapshot_link is None or not node.snapshot_link.connected.is_set():
            return False
        if node.verified_at == 0:
            return False
        link=node.snapshot_link
        offer_token=link.offer_token()
        request_id=node.snapshot_pending_id
        if link.session.local_data is not None and not link.session.acked_local:
            # Never spin forever ignoring retry requests. The receiver also
            # checks progress, then reconnects to resume cached shards.
            if link.stalled(60.0):
                node.last_error=TimeoutError('snapshot sender stalled without ACK for 60s')
                node.protocol_failure.set()
                print(f'SNAPSHOT ERROR peer={slot.peer}: sender stalled; reconnecting',flush=True)
            return False  # Existing snapshot is still being sent; no overlap.
        # A potentially multi-GB snapshot export is slow; tell the requester
        # what is happening instead of leaving it guessing whether the request
        # was delivered. Control and state channels are independent SCTP streams.
        node.control('snapshot-status', request_id=node.snapshot_pending_id,
                     stage='exporting')
        node.snapshot_tx_stage='exporting'
        print(f'SNAPSHOT EXPORT START peer={slot.peer}',flush=True)
        # Seal every local step before capturing the full effective model.
        if not await seal_if_needed():
            return False
        async with inbound_commit_lock:
            check_live_mutations()
            tip,count,cutoffs=snapshot_inventory(journal)
            from .shards import export_state_sharded
            # Include the snapshot shard layout in the immutable offer name.
            # Upgrading a v131 room from 4 MiB to 2 MiB shards must not reuse
            # an old 4 MiB manifest for the SAME signed event frontier.
            offer_tag=hashlib.sha256(f'{tip}:{args.shard_mb}'.encode('ascii')).hexdigest()[:16]
            path=outgoing_manifests/f'offer-{args.peer_id}-{count}-{offer_tag}.fmanifest'
            path.parent.mkdir(parents=True,exist_ok=True)
            # A manifest is NOT proof that its content-addressed blobs still
            # exist. In particular, a previous outgoing-offer GC/restart can
            # leave a manifest with missing or damaged local objects. Never
            # advertise it until ALL referenced hashes verify. Rebuild from
            # the current model under the existing journal/weight boundary.
            if path.is_symlink() or (path.exists() and not path.is_file()):
                raise PatchError('outgoing manifest must be a regular non-symlink file')
            prepared=None
            if path.is_file():
                try:
                    prepared=await link.prepare_offer(path,store=outgoing_store,verify_objects=True)
                except (PatchError,OSError,ValueError) as exc:
                    log.warning('outgoing snapshot incomplete; re-export: %s',exc)
            if prepared is None:
                # Exporting a full model needs a new disk-resident copy, even
                # with deduplicated sharding. Never consume journal reserve.
                from .shard_runtime import effective_state_sources
                estimated=sum(t.numel()*t.element_size() for t,_ in
                    effective_state_sources(model,adapter).values())
                try:
                    require_space(outgoing_store,additional=estimated,
                                  reserve_mib=getattr(args,'min_free_disk_mib',1024),
                                  action='P2P snapshot export')
                except DiskPressureError as exc:
                    log.warning('P2P snapshot skipped without filling disk: %s',exc)
                    node.snapshot_tx_stage='disk-pressure'
                    node.control('snapshot-status',request_id=node.snapshot_pending_id,
                                 stage='disk-pressure')
                    return False
                # Keep the event loop responsive to SCTP heartbeats while streaming
                # tensors to disk. The training coroutine is paused at this await.
                await model_task(export_state_sharded,model,outgoing_store,path,
                     model_id=adapter.model_id,revision=adapter.revision,
                     peer_id=args.peer_id,seq=count,adapter=adapter,
                     shard_bytes=args.shard_mb*1024**2,max_state_bytes=args.max_state_gb*1024**3,device=execution_device(args))
                # Verify the rebuilt export before advertising it.
                prepared=await link.prepare_offer(path,store=outgoing_store,verify_objects=True)
            # The boundary digest is computed from the exact bytes to be sent.
            digest=prepared[2]
        if (slot.node is not node or node.snapshot_link is not link or
                node.snapshot_pending_id!=request_id or not link.offer_token_valid(offer_token)):
            return False
        if not await send_snapshot_boundary(node, digest, tip, count, cutoffs):
            print(f'SNAPSHOT TIP BACKPRESSURE peer={slot.peer}: retry pending',flush=True)
            return False
        if (slot.node is not node or node.snapshot_link is not link or
                node.snapshot_pending_id!=request_id or not link.offer_token_valid(offer_token)):
            return False
        link.publish_prepared_offer(prepared,signer,store=outgoing_store,token=offer_token)
        node.snapshot_offered_boundary=(digest,tip,count,dict(cutoffs))
        if os.environ.get('KCIA_SNAPSHOT_PRIORITY','0') == '1':
            snapshot_pilot_holds.setdefault(slot.peer,loop.time())
        node.control('snapshot-status', request_id=node.snapshot_pending_id,
                     stage='offered')
        node.snapshot_tx_stage='offered'
        # Training can now resume immediately: the signed vector clock allows
        # recipients to apply post-snapshot events as a suffix without duplicates.
        print(f'SNAPSHOT OFFER peer={slot.peer} events={count} manifest={digest[:16]}',flush=True)
        return True

    auto_roster_sent_at={}
    # Prevent pinning a new two-peer room as permanently solo in the first
    # milliseconds before its second peer finishes authenticating. The roster
    # is nevertheless allowed to bootstrap solo after a stable discovery wait.
    auto_roster_discovery_started=loop.time()
    auto_roster_last_change=auto_roster_discovery_started
    auto_roster_last_members=None
    async def queue_auxiliary_repair(node, lane_journal, requests):
        # Validate the whole request before any disk reads. Auxiliary lanes
        # still use the normal send queue, but the transient read itself is
        # charged against the shared repair pool, including cancellation.
        from .core import PEER_ID
        if not isinstance(requests,list) or len(requests)>16:
            raise PatchError('invalid auxiliary NEED list')
        for entry in requests:
            if (not isinstance(entry,list) or len(entry)!=2 or
                not isinstance(entry[0],str) or not PEER_ID.fullmatch(entry[0]) or
                type(entry[1]) is not int or not 1<=entry[1]<2**63):
                raise PatchError('invalid auxiliary NEED identity')
        for origin,seq in dict.fromkeys(map(tuple,requests)):
            size=lane_journal.wire_size(origin,seq)
            if size is None:continue
            if not 0<size<=node.max_bytes or not allow_speculative_push(node,size):continue
            if not send_budget.reserve_repair(size):break
            try:
                wire=await await_worker_boundary(asyncio.ensure_future(lane_journal.get_async(origin,seq)))
                if wire is None:continue
                if not isinstance(wire,bytes) or len(wire)!=size:
                    raise PatchError('auxiliary NEED size mismatch')
                if not node.try_enqueue(wire):break
            finally:
                wire=None
                send_budget.release_repair(size)

    async def read_peer_events():
        nonlocal carry_relay,auto_roster_last_change,auto_roster_last_members
        if auto_committee is not None:
            if auto_committee.wire is None and auto_committee.private is not None:
                from cryptography.hazmat.primitives.serialization import Encoding,PublicFormat
                from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
                own_raw=base64.b64decode(room_pub,validate=True)
                local_pem=Ed25519PublicKey.from_public_bytes(own_raw).public_bytes(
                    Encoding.PEM,PublicFormat.SubjectPublicKeyInfo)
                active_pems={args.peer_id:local_pem}
                for ps in slots.values():
                    nd=ps.node
                    if (not ps.disabled and nd is not None and nd.verified_at and
                        nd.remote_genesis==genesis and ps.peer in key_bytes):
                        active_pems[ps.peer]=key_bytes[ps.peer]
                observed=frozenset(active_pems)
                now=loop.time()
                if observed != auto_roster_last_members:
                    auto_roster_last_members=observed
                    auto_roster_last_change=now
                # Three independently signed peers pin immediately. With one
                # or two, wait for stable authenticated discovery before an
                # immutable roster. Never downgrade during a disconnect.
                from .auto_committee_v88 import bootstrap_ready
                if bootstrap_ready(online_count=len(observed),
                                   elapsed=now-auto_roster_discovery_started,
                                   stable=now-auto_roster_last_change):
                    if auto_committee.try_create(myself=args.peer_id,peer_pems=active_pems):
                        print(f'V90 AUTO COMMITTEE pinned peers={len(auto_committee.wire["payload"]["keys"])} '
                              f'quorum={len(auto_committee.wire["payload"]["keys"])//2+1}',flush=True)
            if install_auto_committee() and carry_relay is None:
                # The newly pinned peers immediately have the previous-genesis
                # control lane needed for a later certified transition.
                from .epoch_carry_gossip_v53 import AdjacentEpochCarryGossip
                if carry_archive is not None:
                    class _AutoOldCarryView:
                        genesis=carry_archive.source_genesis
                        db=carry_archive.journal.db
                        get=carry_archive.journal.get
                        get_async=carry_archive.journal.get_async
                        has=carry_archive.journal.has
                    source=_AutoOldCarryView()
                else:
                    source=journal
                carry_relay=AdjacentEpochCarryGossip(
                    source_genesis=source.genesis,source_journal=source,
                    spool=epoch_dir/'carry-spool',carry_archive=carry_archive,
                    max_event=args._effective_patch_bytes)
            if auto_committee.wire is not None:
                now=loop.time()
                for ps in slots.values():
                    nd=ps.node
                    if (nd is not None and not ps.disabled and nd.verified_at and
                        now-auto_roster_sent_at.get(ps.peer,-100)>5 and
                        nd.control('generation-auto-roster',wire=auto_committee.wire)):
                        auto_roster_sent_at[ps.peer]=now
        maybe_start_generation_bridge()
        if critic_gossip is not None:
            now=loop.time()
            for ps in slots.values():
                nd=ps.node
                if (nd is None or nd.bridge_only or not nd.verified_at or
                        not nd.remote_supports_critic or now<nd.last_critic_frontier+2.0):
                    continue
                heads=critic_gossip.journal.frontiers()
                # Bound controls even in a room with thousands of origins.
                if heads:
                    k=nd.critic_frontier_offset%len(heads)
                    page=(heads[k:]+heads[:k])[:32]
                    if nd.control('critic-frontier',heads=page):
                        nd.critic_frontier_offset=(k+len(page))%len(heads)
                        nd.last_critic_frontier=now
                else:
                    nd.last_critic_frontier=now
        if trajectory_gossip is not None:
            now=loop.time()
            heads=trajectory_gossip.frontiers()
            for ps in slots.values():
                nd=ps.node
                if (nd is None or nd.bridge_only or not nd.verified_at or
                        not nd.remote_supports_rollout or now<nd.last_rollout_frontier+2.0):
                    continue
                if heads:
                    k=nd.rollout_frontier_offset%len(heads)
                    page=(heads[k:]+heads[:k])[:32]
                    if nd.control('trajectory-frontier',heads=page):
                        nd.rollout_frontier_offset=(k+len(page))%len(heads)
                        nd.last_rollout_frontier=now
                else:
                    nd.last_rollout_frontier=now
        for slot in list(slots.values()):
            node=slot.node
            if node is None: continue
            if node._framer is not None:
                node._framer.expire_idle(time.monotonic())
            if slot.disabled: continue
            if generation_bridge is not None:
                for _ in range(16):
                    if node.generation_controls.empty():break
                    kind, fields=node.generation_controls.get_nowait()
                    try:
                        if kind=='generation-compact-delta-request':
                            if not (delta_live_enabled and node.remote_supports_delta_first
                                    and generation_compact_ledger is not None
                                    and node.snapshot_link is not None):
                                continue
                            epoch=fields['epoch'];manifest_sha=fields['manifest']
                            local_proposal=None
                            cert=generation_compact_ledger.certified_epoch(epoch)
                            if cert is not None:
                                local_proposal=cert['proposal']
                            else:
                                from .pending_snapshot_v90 import verified_pending_candidate
                                local_proposal=verified_pending_candidate(
                                    generation_compact_control,generation_compact_ledger,
                                    epoch,manifest_sha)
                            if local_proposal is None or local_proposal['manifest']!=manifest_sha:
                                continue
                            candidate=delta_candidate_path(delta_root,local_proposal)
                            if not candidate.is_dir() or candidate.is_symlink():continue
                            if any(not t.done() for t in delta_send_tasks):continue
                            async def transmit_delta(link,proposal,source):
                                from .epoch_delta_carrier_v15048 import export_candidate_carrier
                                from .epoch_certificate_v46 import CompactEpochLedger
                                def build():
                                    ledger=CompactEpochLedger(
                                        Path(str(args.journal)+'.generation-compact.sqlite3'),
                                        room=args.room_id,peer=args.peer_id,
                                        committee=generation_committee,signer=signer,
                                        trusted=trusted,genesis=root_genesis)
                                    try:
                                        verify_received_candidate(ledger,proposal,source,
                                            views_root=epoch_dir/'checkpoints'/'views',
                                            incoming=snapshot_recv,snapshot_store=snapshot_store)
                                    finally:ledger.close()
                                    carrier=delta_carrier_root/(proposal['manifest']+'.fmanifest')
                                    store=delta_carrier_root/'store'
                                    if not carrier.is_file():
                                        # A candidate carrier temporarily duplicates only
                                        # compressed deltas, but ENOSPC during a live
                                        # upload must never starve signed journal writes.
                                        import shutil
                                        delta_carrier_root.mkdir(parents=True,exist_ok=True)
                                        candidate_bytes=sum(p.stat().st_size for p in source.rglob('*')
                                                            if p.is_file() and not p.is_symlink())
                                        if shutil.disk_usage(delta_carrier_root).free < candidate_bytes + 512*1024**2:
                                            raise PatchError('delta carrier deferred: disk reserve <512 MiB')
                                        export_candidate_carrier(source,store,carrier,
                                            epoch=proposal['epoch'],manifest_hash=proposal['manifest'],
                                            peer_id=args.peer_id,shard_bytes=args.shard_mb*1024**2,
                                            max_total_bytes=args.max_state_gb*1024**3)
                                    return carrier,store
                                token=link.offer_token()
                                delta_retention.pin(proposal['epoch'],proposal['manifest'])
                                try:
                                    carrier,store=await await_worker_boundary(asyncio.create_task(asyncio.to_thread(build)))
                                    # The existing, signed DataChannel and
                                    # backpressure-enabled ShardSession do the
                                    # high-rate transport with dedup/reconnect.
                                    if link.offer_token_valid(token):
                                        prepared=await link.prepare_offer(carrier,store=store)
                                        if not link.offer_token_valid(token):return
                                        link.publish_prepared_offer(prepared,signer,store=store,token=token)
                                        print(f'KCIA DELTA WEBRTC OFFER epoch={proposal["epoch"]} '
                                              f'manifest={proposal["manifest"][:16]}',flush=True)
                                finally:
                                    delta_retention.unpin(proposal['epoch'],proposal['manifest'])
                            task=asyncio.create_task(transmit_delta(node.snapshot_link,
                                    local_proposal,candidate),name='kcia-delta-webrtc-offer')
                            delta_send_tasks.add(task)
                        elif kind=='generation-compact-snapshot-request':
                            # BEFORE a quorum cert exists, an authenticated
                            # signed candidate + fenced exporter receipt may
                            # authorize only a bounded data-only STAGING fetch.
                            # Active weights/GC still require a real quorum.
                            cert=(generation_compact_ledger.certified_epoch(fields['epoch'])
                                  if generation_compact_ledger is not None else None)
                            p=cert['proposal'] if cert else None
                            if p is None:
                                from .pending_snapshot_v90 import verified_pending_candidate
                                p=verified_pending_candidate(
                                    generation_compact_control,generation_compact_ledger,
                                    fields['epoch'],fields['manifest'])
                            if (p is not None and p['manifest']==fields['manifest']
                                    and node.snapshot_link is not None):
                                path=snapshot_recv/(p['manifest']+'.fmanifest')
                                source_store=snapshot_store
                                if not path.is_file() and not path.is_symlink():
                                    view=epoch_dir/'checkpoints'/'views'/p['manifest']
                                    old=view/'checkpoint.fmanifest'
                                    if old.is_file() and not old.is_symlink() and not view.is_symlink():
                                        path=old;source_store=view
                                if not path.is_symlink() and path.is_file():
                                    link=node.snapshot_link
                                    token=link.offer_token()
                                    prepared=await link.prepare_offer(path,store=source_store,
                                        expected_digest=p['manifest'],expected_semantic=p['semantic'],
                                        verify_objects=True)
                                    if slot.node is node and node.snapshot_link is link and link.offer_token_valid(token):
                                        link.publish_prepared_offer(prepared,signer,store=source_store,token=token)
                        elif kind=='generation-snapshot-request':
                            # Exact certified content only; never serve an
                            # arbitrary file path named by the requesting peer.
                            cert=generation_ledger.latest()
                            p=cert['proposal'] if cert else None
                            if (p and p['epoch']==fields['epoch'] and
                                p['manifest']==fields['manifest'] and node.snapshot_link):
                                # Once hash-verified, a downloaded certified
                                # checkpoint may be re-served by ANY full holder,
                                # not only the initial committee replicas.
                                candidates=[snapshot_recv/(p['manifest']+'.fmanifest')]
                                if getattr(args,'shard_state_manifest',None):
                                    candidates.append(Path(args.shard_state_manifest))
                                for path in candidates:
                                    if not path.is_file() or path.is_symlink():continue
                                    link=node.snapshot_link
                                    token=link.offer_token()
                                    try:
                                        prepared=await link.prepare_offer(path,store=snapshot_store,
                                            expected_digest=p['manifest'],expected_semantic=p['semantic'],
                                            verify_objects=True)
                                    except PatchError as exc:
                                        # A candidate may be a different manifest; try the next.
                                        if str(exc)=='snapshot offer manifest digest mismatch':continue
                                        raise
                                    if slot.node is node and node.snapshot_link is link and link.offer_token_valid(token):
                                        link.publish_prepared_offer(prepared,signer,store=snapshot_store,token=token)
                                    break
                        elif kind.startswith('generation-carry-'):
                            if carry_relay is not None:
                                carry_relay.receive(slot.peer,kind,fields)
                        else:
                            generation_bridge.receive(slot.peer,kind,fields)
                    except (PatchError, ValueError, TypeError, KeyError, OSError, asyncio.QueueFull) as ex:
                        log.warning('reject generation control from %s: %s',slot.peer,ex)
            for _ in range(32):
                if node.snapshot_tip_latch is not None:
                    msg=node.snapshot_tip_latch
                    node.snapshot_tip_latch=None
                elif node.snapshot_boundary_request_latch is not None:
                    msg=node.snapshot_boundary_request_latch
                    node.snapshot_boundary_request_latch=None
                elif node.snapshot_status_latch is not None:
                    msg=node.snapshot_status_latch
                    node.snapshot_status_latch=None
                elif not node.controls.empty():
                    msg=node.controls.get_nowait()
                else:
                    break
                typ=msg.get('type')
                if typ == 'generation-auto-roster':
                    if auto_committee is None:
                        continue
                    try:
                        newly=auto_committee.accept(msg.get('wire'))
                        if newly:
                            install_auto_committee()
                            print('V88 AUTO GENERATION learned immutable owner-signed committee',flush=True)
                    except (PatchError,ValueError,OSError,TypeError) as exc:
                        log.warning('reject automatic committee from %s: %s',slot.peer,exc)
                elif typ == 'hello':
                    node.control('hello-ack')
                    node.inventory_cursor=0
                elif typ == 'inventory':
                    entries=msg.get('events')
                    missing=inventory_missing_bounded(node,journal,entries)
                    # A failed send (SCTP backpressure) MUST NOT cause us to
                    # silently regard the missing events as synchronized.
                    if missing: node.ready=False
                    if msg.get('done') is True: node.inventory_done=True
                    if node.inventory_done and not node.pending:node.ready=True
                elif typ == 'need':
                    # Compatibility for previously queued frames; current
                    # traffic bypasses this queue at authenticated receipt.
                    node.queue_requested_events(validated_need(msg.get('events')))
                elif typ == 'epoch-v2-wire':
                    if epoch_paxos is not None:
                        payload=msg.get('payload')
                        if not isinstance(payload,str) or len(payload)>16000:
                            raise PatchError('invalid epoch proof envelope')
                        try:
                            epoch_paxos.receive(payload)  # verify the ORIGINAL signer's inner signature
                        except PatchError as ex:
                            # Peers that have not yet received this signer's signed
                            # Hello cannot validate relayed packets. Periodic signed
                            # retransmission will retry after the key is pinned.
                            if 'not pinned' not in str(ex):
                                log.warning('invalid epoch evidence from %s: %s',slot.peer,ex)
                elif typ == 'snapshot-boundary-request':
                    # Retry only the exact inventory/manifest digest that
                    # THIS connection already offered. A snapshot-tip is a
                    # signed statement about a particular journal cut, never
                    # infer it from a later or unrelated export.
                    boundary=node.snapshot_offered_boundary
                    if (boundary is not None and not node.bridge_only and
                        node.remote_genesis==genesis and
                        msg.get('manifest_sha256')==boundary[0]):
                        if await send_snapshot_boundary(node,*boundary):
                            print(f'SNAPSHOT BOUNDARY RESENT peer={slot.peer} '
                                  f'manifest={boundary[0][:16]}',flush=True)
                elif typ == 'snapshot-request':
                    # Already authenticated, ACKed and latched in the aiortc
                    # receive callback. The slow training loop must not be
                    # required for control-channel request acknowledgement.
                    pass
                elif typ == 'snapshot-status':
                    request_id=msg.get('request_id','')
                    stage=msg.get('stage')
                    if (not isinstance(request_id,str) or len(request_id)>32 or
                        stage not in ('accepted','waiting-state-channel',
                                      'source-not-ready','exporting','offered')):
                        raise PatchError('invalid snapshot status')
                    if request_id == node.snapshot_request_id:
                        if stage != node.snapshot_remote_stage:
                            print(f'SNAPSHOT SOURCE peer={slot.peer} stage={stage}',flush=True)
                        node.snapshot_remote_stage=stage
                        node.snapshot_remote_stage_at=time.monotonic()
                elif typ == 'snapshot-tip':
                    # The overflow latch is processed before the FIFO queue.
                    # Never let an older queued offer overwrite the newest
                    # signed boundary, or the receiver can wait forever for
                    # a manifest digest which was superseded long ago.
                    if msg['counter'] <= node.latest_snapshot_tip_counter:
                        continue
                    tip=msg.get('inventory_sha256')
                    digest=msg.get('manifest_sha256')
                    count=msg.get('events')
                    cutoffs=msg.get('cutoffs')
                    if (not isinstance(tip,str) or len(tip)!=64 or
                        not isinstance(digest,str) or len(digest)!=64 or
                        type(count) is not int or not 0<=count<2**63):
                        raise PatchError('invalid signed snapshot tip')
                    # Already signed and reassembled; reject invalid ranges
                    # before expensive journal comparison.
                    validate_cutoffs(cutoffs)
                    snapshot_tips[slot.peer]=(digest,tip,count,cutoffs)
                    node.latest_snapshot_tip_counter=msg['counter']
                    print(f'SNAPSHOT TIP peer={slot.peer} events={count}',flush=True)
                elif typ == 'critic-frontier':
                    if critic_gossip is not None and node.remote_supports_critic:
                        needed=critic_gossip.need(msg.get('heads'),limit=16)
                        if needed:
                            node.control('critic-need',events=[list(x) for x in needed])
                elif typ == 'critic-need':
                    if critic_gossip is not None and node.remote_supports_critic:
                        await queue_auxiliary_repair(node,critic_gossip.journal,msg.get('events'))
                elif typ == 'trajectory-frontier':
                    if trajectory_gossip is not None and node.remote_supports_rollout:
                        needed=trajectory_gossip.need(msg.get('heads'),limit=16)
                        if needed:node.control('trajectory-need',events=[list(x) for x in needed])
                elif typ == 'trajectory-need':
                    if trajectory_gossip is not None and node.remote_supports_rollout:
                        await queue_auxiliary_repair(node,trajectory_gossip.journal,msg.get('events'))
                elif typ in ('hello-ack','heartbeat'):
                    if controller is not None:
                        controller.observe(slot.peer,msg.get('cap'))
                else:
                    # This should be unreachable because the signed receive
                    # callback enforces the FIFO allowlist. Preserve details
                    # for diagnosing a version-skewed local queue.
                    raise PatchError('unsupported elastic control type: '
                                     + str(typ)[:64])
            # Never await signature verification / tensor application / disk IO
            # here: keep network and local training responsive to incoming data.
            for _ in range(16):
                if node.incoming.empty() or inbound_pipeline.queue.full():
                    break
                wire=node.incoming.get_nowait()
                node.incoming.task_done()
                try:
                    if not isinstance(wire,bytes):
                        raise PatchError('nonbinary elastic event')
                    if wire.startswith((b'KTR82\0',b'KCP82\0')):
                        if trajectory_gossip is None or not node.remote_supports_rollout:
                            raise PatchError('unexpected v81 trajectory/checkpoint frame')
                        async with auxiliary_model_fence(critic_step_lock, inbound_commit_lock):
                            # This path only verifies bytes and commits the auxiliary
                            # journal; no model lock is needed across the worker await.
                            fresh=await trajectory_gossip.ingest_responsive(wire)
                        if fresh:
                            for ps in slots.values():
                                other=ps.node
                                if (ps.peer!=slot.peer and other is not None and
                                        other.remote_supports_rollout and other.verified_at and
                                        allow_speculative_push(other,len(wire)) and not other.bridge_only):
                                    other.try_enqueue(wire)
                        continue
                    if wire.startswith(b'KTR80\0') and trajectory_gossip is not None:
                        raise PatchError('v81 room rejects unsigned-checkpoint v80 trajectory')
                    if wire.startswith(b'KVC78\0'):
                        if trajectory_gossip is not None:
                            raise PatchError('v81 rollout room must not ingest old Critic parameter deltas')
                        if critic_gossip is None or not node.remote_supports_critic:
                            raise PatchError('unexpected signed Critic frame in a non-v78 room')
                        async with auxiliary_model_fence(critic_step_lock, inbound_commit_lock):
                            with adapter.lock:
                                applied=critic_gossip.ingest(wire)
                        if applied:
                            # Relay on the same bounded RTC queues. A missed
                            # broadcast is recovered via critic-frontier/need.
                            for ps in slots.values():
                                other=ps.node
                                if (ps.peer!=slot.peer and other is not None and
                                        other.remote_supports_critic and other.verified_at and
                                        allow_speculative_push(other,len(wire)) and not other.bridge_only):
                                    other.try_enqueue(wire)
                        continue
                    if not inbound_pipeline.submit(slot.peer,wire):
                        # The byte budget can reject an item even while the
                        # queue has free *slots*. Retain its exact signed bytes
                        # in the source's bounded receive queue for a later tick.
                        # No await occurs between get and put, so the freed queue
                        # slot cannot be stolen by another event-loop callback.
                        node.incoming.put_nowait(wire)
                        break
                finally:
                    del wire

    async def inbound_committed(info,wire,source_peer,was_applied):
        # An event may arrive from any relay. A verified receipt satisfies all
        # outstanding need requests; no early local seal is required.
        for ps in list(slots.values()):
            if ps.node is not None:
                ps.node.pending.discard((info.origin,info.seq))
                if ps.node.inventory_done and not ps.node.pending and not ps.node.bridge_only:
                    ps.node.ready=True
        if was_applied:
            await fanout(wire,exclude_peer=source_peer,origin_peer=info.origin)

    # Build the adjacent-generation carry relay only when authenticated
    # generation control is configured. The relay is a DISK source, not a
    # second model writer; every incoming update still passes AsyncInboundPipeline.
    from .epoch_carry_gossip_v53 import AdjacentEpochCarryGossip
    carry_relay=None
    if generation_committee is not None:
        if carry_archive is not None:
            # Stored carry bodies are old-genesis signed, but the carry journal
            # itself uses a domain-separated archive identity.
            class _OldCarryView:
                genesis=carry_archive.source_genesis
                db=carry_archive.journal.db
                get=carry_archive.journal.get
                get_async=carry_archive.journal.get_async
                has=carry_archive.journal.has
            relay_source=_OldCarryView()
            relay_genesis=carry_archive.source_genesis
        else:
            relay_source=journal
            relay_genesis=genesis
        carry_relay=AdjacentEpochCarryGossip(source_genesis=relay_genesis,
            source_journal=relay_source,spool=epoch_dir/'carry-spool',
            carry_archive=carry_archive,
            max_event=args._effective_patch_bytes)
        startup.defer("carry relay", carry_relay.close_async)

    from .async_ingest import AsyncInboundPipeline
    engine.max_wire_bytes=args._effective_patch_bytes
    inbound_pipeline=AsyncInboundPipeline(engine,inbound_committed,
        max_queue=getattr(args,'inbound_queue',32),commit_lock=inbound_commit_lock,
        carry_archive=carry_archive)

    # v53: certificate-triggered, locally safe auto-adoption. Preparation uses
    # a second model and independent optimizer. It NEVER rewires production
    # state from the asynchronous prewarm task: only the main trainer loop may
    # perform the final step-boundary publication. Missing certificates or
    # checkpoint shards simply defer adoption, without a fabricated vote.
    from .epoch_hot_swap_v45 import TrainerGeneration,TrainerStepRouter
    from .live_epoch_switch_v48 import (LiveEpochSwitchService,PreparedEpoch,
                                        certified_genesis)
    from .epoch_local_stage_v53 import stage_verified_local_view
    from .epoch_live_rebase_v52 import StreamingCertifiedRebase
    from .epoch_carry_v46 import CrossEpochCarryArchive
    from .online_generation import _digest as _epoch_proposal_digest
    auto_epoch_service=None
    auto_epoch_catchup=None
    auto_epoch_prepare=None
    auto_epoch_next=0.0
    auto_epoch_candidate={}
    auto_epoch_prepared={}
    epoch_writer_frozen=False
    # On Apple Metal do NOT allocate a second 0.8B model in either GPU or
    # unified CPU memory. The successor is a verified on-disk checkpoint and
    # authenticated raw Carry until the old writer has been irrevocably
    # fenced. The single live model is rehydrated in-place at that boundary.
    single_resident_epoch=(str(actor_device).startswith('mps') and
        os.environ.get('KCIA_MPS_SINGLE_RESIDENT_EPOCH','1')!='0')
    if single_resident_epoch:
        print('KCIA EPOCH SINGLE RESIDENT enabled: staged shards + signed '
              'carry only; in-place certified switch AFTER old writer fence '
              '(restart required on any post-fence error)',flush=True)
    original_epoch=epoch_boot.epoch if epoch_boot is not None else 0
    original_checkpoint=epoch_boot.manifest_hash if epoch_boot is not None else root_genesis
    trainer_router=TrainerStepRouter(TrainerGeneration(original_epoch,genesis,
        original_checkpoint,model,adapter,optimizer,journal))

    async def build_epoch_shadow(proposal):
        # Resume an unchanged, already loaded shadow when a certified cut was
        # merely incomplete during its first preparation attempt.
        already=auto_epoch_prepared.get(certified_genesis(proposal))
        if already is not None:return already
        # For opt-in certified delta-first, convert the compressed local
        # candidate to ordinary verified Shards BEFORE invoking the existing
        # v52 step-boundary shadow switch/carry logic. Full manifests remain
        # the only inputs to the current model loader.
        if (delta_live_enabled and proposal['epoch']>=2 and
                generation_compact_ledger is not None):
            missing_manifest=snapshot_recv/(proposal['manifest']+'.fmanifest')
            child_delta=delta_candidate_path(delta_root,proposal)
            if (not missing_manifest.is_file() and child_delta.is_dir()
                    and not child_delta.is_symlink()):
                # CompactEpochLedger owns a thread-affine SQLite connection.
                # Open an independent connection inside the hydration worker.
                ledger_path=Path(str(args.journal)+'.generation-compact.sqlite3')
                def hydrate():
                    from .epoch_certificate_v46 import CompactEpochLedger
                    from contextlib import closing
                    with closing(CompactEpochLedger(ledger_path,room=args.room_id,
                        peer=args.peer_id,committee=generation_committee,signer=signer,
                        trusted=trusted,genesis=root_genesis)) as ledger:
                        return restore_certified_candidate(ledger,proposal,child_delta,
                            views_root=epoch_dir/'checkpoints'/'views',
                            incoming=snapshot_recv,snapshot_store=snapshot_store)
                await await_worker_boundary(asyncio.create_task(asyncio.to_thread(hydrate)))
                print(f'KCIA DELTA-FIRST CERTIFIED HYDRATED epoch={proposal["epoch"]}',flush=True)
        # Existing snapshot receiver delivers all objects by content digest.
        # Stage with hardlinks; no new remote API or untrusted file path.
        candidate=await await_worker_boundary(asyncio.create_task(asyncio.to_thread(
            stage_verified_local_view,proposal, root=epoch_dir,incoming=snapshot_recv,
            objects=snapshot_store,max_state_bytes=args.max_state_gb*1024**3)))
        if single_resident_epoch:
            # This path NEVER calls load_model(): the old GPU model stays the
            # ONLY resident model until the certified writer boundary. The
            # source is immutable only within the certified cut; suffix bytes
            # are staged as original signed events, WITHOUT applying them.
            from .epoch_deferred_carry_v15056 import DeferredCertifiedCarry
            next_genesis=certified_genesis(proposal)
            next_journal_path=epoch_dir/'journals'/f'epoch-{proposal["epoch"]:08d}.sqlite3'
            if next_journal_path.is_symlink():
                raise PatchError('unsafe in-place successor journal')
            next_journal=EventJournal(next_journal_path,next_genesis,
                max_bytes=args.max_journal_gb*1024**3,
                sync=getattr(args,'journal_sync','full').upper())
            archive=None
            next_optimizer=None
            try:
                if next_journal.count():
                    raise PatchError('uncommitted single-resident journal has updates')
                archive=CrossEpochCarryArchive(
                    epoch_dir/'carries'/f'epoch-{proposal["epoch"]:08d}.sqlite3',
                    source_genesis=journal.genesis,target_genesis=next_genesis,
                    certified_manifest=proposal['manifest'],epoch=proposal['epoch'],
                    cutoffs=proposal['cutoffs'])
                rebaser=DeferredCertifiedCarry(journal,archive,engine,proposal)
                # A fresh optimizer has no moments and never steps before
                # publication; the old optimizer is separately retained
                # until the certified boundary completes.
                next_optimizer=new_optimizer(adapter,next_genesis)
                # CRITICAL: This shares ACTIVE parameters, so calling
                # zero_grad here would erase uncommitted training gradients.
                # Zeroing is permitted only after the old writer is fenced.
                result=PreparedEpoch(proposal['epoch'],_epoch_proposal_digest(proposal),
                    proposal['manifest'],TrainerGeneration(proposal['epoch'],next_genesis,
                        proposal['manifest'],model,adapter,next_optimizer,next_journal),
                    candidate.manifest,candidate.store,rebaser)
                auto_epoch_candidate[next_genesis]=(archive,None,rebaser)
                auto_epoch_prepared[next_genesis]=result
                print(f'KCIA EPOCH SINGLE RESIDENT STAGED epoch={proposal["epoch"]} '
                      'second_gpu_models=0 second_cpu_models=0 source_writer=active '
                      'signed_history=retained',flush=True)
                return result
            except BaseException:
                from .shutdown_steps import ShutdownSteps
                steps=ShutdownSteps(log)
                for label,resource in (("shadow optimizer",next_optimizer),
                                       ("shadow archive",archive),("shadow journal",next_journal)):
                    close=getattr(resource,"close",None)
                    if callable(close): await steps.run(label,close)
                raise
        fresh_model,fresh_adapter=await model_task(load_model,args,device=execution_device(args))
        await model_task(__import__('patchlib.shards',fromlist=['apply_sharded_effective_state']).apply_sharded_effective_state,
            fresh_model,fresh_adapter,candidate.manifest,candidate.store,
            model_id=fresh_adapter.model_id,revision=fresh_adapter.revision,
            max_state_bytes=args.max_state_gb*1024**3,device=execution_device(args))
        next_genesis=certified_genesis(proposal)
        next_journal_path=epoch_dir/'journals'/f'epoch-{proposal["epoch"]:08d}.sqlite3'
        if next_journal_path.is_symlink():raise PatchError('unsafe successor journal')
        next_journal=EventJournal(next_journal_path,next_genesis,max_bytes=args.max_journal_gb*1024**3,
                                  sync=getattr(args,'journal_sync','full').upper())
        archive=None
        next_optimizer=None
        try:
            if next_journal.count():
                raise PatchError('uncommitted new epoch journal already contains updates')
            next_engine=ContinualElasticEngine(fresh_adapter,args.peer_id,next_genesis,next_journal,
                reinit_every=getattr(args,'reinit_every',20),signer=signer,trusted=trusted,
                unsafe=False,max_delta_rms=args.max_delta_rms,event_public=room_pub,
                max_global_delta_rms=getattr(args,'max_global_delta_rms',1.0),
                staleness_half_life_events=args.staleness_half_life_events)
            next_engine.max_wire_bytes=args._effective_patch_bytes
            archive=CrossEpochCarryArchive(epoch_dir/'carries'/f'epoch-{proposal["epoch"]:08d}.sqlite3',
                source_genesis=journal.genesis,target_genesis=next_genesis,
                certified_manifest=proposal['manifest'],epoch=proposal['epoch'],
                cutoffs=proposal['cutoffs'])
            archive.replay(next_engine) # always on the NEW independently loaded base
            rebaser=StreamingCertifiedRebase(journal,archive,next_engine,proposal)
            next_optimizer=new_optimizer(fresh_adapter,next_genesis)
            next_optimizer.zero_grad(set_to_none=True)
            result=PreparedEpoch(proposal['epoch'],_epoch_proposal_digest(proposal),
                proposal['manifest'],TrainerGeneration(proposal['epoch'],next_genesis,
                    proposal['manifest'],fresh_model,fresh_adapter,next_optimizer,next_journal),
                candidate.manifest,candidate.store,rebaser)
            auto_epoch_candidate[next_genesis]=(archive,next_engine,rebaser)
            auto_epoch_prepared[next_genesis]=result
            return result
        except BaseException:
            from .shutdown_steps import ShutdownSteps
            steps=ShutdownSteps(log)
            for label,resource in (("shadow optimizer",next_optimizer),
                                   ("shadow archive",archive),("shadow journal",next_journal)):
                close=getattr(resource,"close",None)
                if callable(close): await steps.run(label,close)
            raise

    def verify_epoch_local(prepared,proposal):
        return (prepared.generation.genesis==certified_genesis(proposal) and
            prepared.generation.genesis in auto_epoch_candidate and
            prepared.generation.journal.genesis==prepared.generation.genesis)

    async def freeze_old_epoch(_old):
        nonlocal epoch_writer_frozen,network_receiver_task
        # Finish earlier certified retirement before changing its active
        # pointer or closing the successor journal that it verifies.
        if certified_gc_tasks:
            await await_worker_boundary(asyncio.gather(
                *tuple(certified_gc_tasks),return_exceptions=True))
        if generation_compact_vote_task is not None:
            await await_worker_boundary(asyncio.gather(
                generation_compact_vote_task,return_exceptions=True))
        # The main optimizer task calls activate_next ONLY between batches.
        # Seal every partial gradient before preventing future old ingress.
        if not await seal_if_needed():
            raise PatchError("cannot hand off epoch: local signed seal deferred")
        # Mark the fence as soon as irreversible source shutdown begins.
        # Any exception before pointer publication now terminates this trainer
        # instead of resuming with a half-closed old inbound pipeline.
        epoch_writer_frozen=True
        if network_receiver_task is not None:
            network_receiver_task.cancel()
            await asyncio.gather(network_receiver_task,return_exceptions=True)
            network_receiver_task=None
        # Preserve already-received frames before dropping the old session.
        # stop_slot detaches slot.node, so save the bounded receive queues.
        received_nodes=[(slot.peer,slot.node) for slot in slots.values()
                        if slot.node is not None]
        try:
            await asyncio.gather(*(stop_slot(s,preserve_completed=True) for s in tuple(slots.values())))
            retire=[s.retiring for s in slots.values() if s.retiring is not None]
            if retire:
                _,pending=await asyncio.wait(retire,timeout=15.0)
                if pending:
                    raise PatchError('old generation RTC cleanup still running; epoch handoff refused')
                await asyncio.gather(*retire)
            if any(node._channel is not None and node._channel.readyState=='open'
                   for _,node in received_nodes):
                raise PatchError('old generation WebRTC channel did not close')
            # Deliver the bounded pending DataChannel queue through the ORIGINAL
            # signed pipeline; future retransmissions will use carry anti-entropy.
            for peer,node in received_nodes:
                while not node.incoming.empty():
                    wire=node.incoming.get_nowait()
                    node.incoming.task_done()
                    try:
                        if not isinstance(wire,bytes):
                            raise PatchError('malformed old DataChannel event at handoff')
                        if wire.startswith((b'KTR82\0',b'KCP82\0')):
                            if trajectory_gossip is None:
                                raise PatchError('unexpected v81 trajectory/checkpoint at epoch handoff')
                            async with auxiliary_model_fence(critic_step_lock, inbound_commit_lock):
                                with adapter.lock:
                                    trajectory_gossip.ingest(wire)
                            continue
                        if wire.startswith(b'KTR80\0') and trajectory_gossip is not None:
                            raise PatchError('v80 trajectory forbidden in v81 epoch handoff')
                        if wire.startswith(b'KVC78\0'):
                            if trajectory_gossip is not None:
                                raise PatchError('old-generation Critic delta in a v81 rollout room')
                            if critic_gossip is None:
                                raise PatchError('unexpected Critic frame at epoch handoff')
                            async with auxiliary_model_fence(critic_step_lock, inbound_commit_lock):
                                with adapter.lock:
                                    critic_gossip.ingest(wire)
                            continue
                        while not inbound_pipeline.submit(peer,wire):
                            await inbound_pipeline.drain()
                    finally:
                        del wire
        finally:
            for _, node in received_nodes:
                node.retire_receive()
        if delta_send_tasks or delta_receive_tasks:
            await await_worker_boundary(asyncio.gather(
                *tuple(delta_send_tasks | delta_receive_tasks),return_exceptions=True))
        await inbound_pipeline.drain()
        await inbound_pipeline.stop()
        await working_saver.drain()
        await paired_saver.drain()

    async def materialize_epoch_in_place(old,new,prepared,proposal):
        """ONE MPS model: destructive only after authenticated raw carry + fence.

        If any shard read, Metal allocation, delta replay or optimizer schema
        check fails, the router remains FATAL, and a new process rebuilds the
        old model from the unchanged old active pointer and signed journal.
        """
        if (not single_resident_epoch or not epoch_writer_frozen or
                old.model is not new.model or old.adapter is not new.adapter or
                old.journal is new.journal or old.optimizer is new.optimizer):
            raise PatchError('unsafe single-resident epoch materialization order')
        bundle=auto_epoch_candidate.get(new.genesis)
        if bundle is None or bundle[1] is not None or bundle[2] is not prepared.rebaser:
            raise PatchError('single-resident successor changed before publication')
        archive,_,deferred=bundle
        receipt=deferred.verify_handoff_receipt()
        source_rowid=old.journal.db.execute(
            'SELECT COALESCE(MAX(rowid),0) FROM events').fetchone()[0]
        if receipt['source_rowid']!=source_rowid:
            raise PatchError('signed old source changed after irreversible writer fence')
        # Verification and matching certificate have been checked by the
        # service again immediately before entering this destructive phase.
        # The model_task serializes mutations with other MPS worker jobs.
        from .epoch_inplace_model_v15056 import (
            replace_certified_model_in_place,replay_certified_carry_on_model_worker)
        def import_on_single_model():
            return replace_certified_model_in_place(old,new,prepared,archive,
                max_state_bytes=args.max_state_gb*1024**3)
        await model_task(import_on_single_model,device=execution_device(args),model=model)
        # EventJournal.db was created by the EVENT LOOP thread. Reopening or
        # reading that connection in the dedicated Metal worker is invalid on
        # CPython SQLite. GPU anchors were already built by the import step.
        fresh_engine=ContinualElasticEngine(new.adapter,args.peer_id,
            new.genesis,new.journal,
            reinit_every=getattr(args,'reinit_every',20),signer=signer,
            trusted=trusted,unsafe=False,max_delta_rms=args.max_delta_rms,
            event_public=room_pub,anchors_preinstalled=True,
            max_global_delta_rms=getattr(args,'max_global_delta_rms',1.0),
            staleness_half_life_events=args.staleness_half_life_events)
        fresh_engine.max_wire_bytes=args._effective_patch_bytes
        async def apply_signed_carry(info,parts):
            return await model_task(fresh_engine._apply_checked,info,parts,
                device=execution_device(args),model=model)
        count=await replay_certified_carry_on_model_worker(
            archive,fresh_engine,apply_async=apply_signed_carry)
        def reclaim_mps_cache():
            import gc
            gc.collect()
            if getattr(torch.backends,'mps',None) and torch.backends.mps.is_available():
                torch.mps.empty_cache()
        await model_task(reclaim_mps_cache,device=execution_device(args),model=model)
        auto_epoch_candidate[new.genesis]=(archive,fresh_engine,deferred)
        print(f'KCIA EPOCH SINGLE RESIDENT MATERIALIZED epoch={new.epoch} '
              f'carried={count} gpu_model_copies=1 source_frozen=1 '
              'signed_history=retained',flush=True)
        return True

    def attest_new_epoch(new,proposal):
        bundle=auto_epoch_candidate.get(new.genesis)
        if bundle is None:return False
        archive,new_engine,rebaser=bundle
        receipt=rebaser.verify_handoff_receipt()
        if (receipt.get('source_genesis')!=journal.genesis or
                receipt.get('source_rowid')!=journal.db.execute(
                    'SELECT COALESCE(MAX(rowid),0) FROM events').fetchone()[0] or
                new_engine.journal is not new.journal or new.journal.count()!=0):
            return False
        with new.journal.db:
            new.journal.db.execute(
                "INSERT OR REPLACE INTO meta(name,value) VALUES('initial_ready','1')")
        return True

    live_delta_tasks=set()  # optional read-only archives, never optimizer state
    retiring_epoch_resources=[]
    publication_attempted_genesis=None

    async def close_retiring_epoch(label, resource, action):
        if resource is not None:
            result=action()
            if asyncio.iscoroutine(result): await result
            retiring_epoch_resources.remove((label,resource))

    # The WAL worker owns separate SQLite connections. Do not let publication
    # close/retire a journal while maintenance still holds one of them.
    wal_cycle_lock=asyncio.Lock()

    async def publish_new_epoch(old,new,proposal):
        async with wal_cycle_lock:
            return await publish_new_epoch_locked(old,new,proposal)

    async def publish_new_epoch_locked(old,new,proposal):
        nonlocal model,adapter,optimizer,journal,engine,genesis
        nonlocal inbound_pipeline,carry_archive,carry_relay,local_steps,emitted,partial_selected
        nonlocal network_receiver_task,next_checkpoint,epoch_writer_frozen,publication_attempted_genesis
        if publication_attempted_genesis==new.genesis:
            raise PatchError("partial Epoch publication requires certified restart")
        if not epoch_writer_frozen:
            raise PatchError('cannot publish without frozen old epoch writers')
        # Retain the prepared generation until publication succeeds. A
        # failure before rebinding the active writer must not orphan it.
        archive,new_engine,_=auto_epoch_candidate[new.genesis]
        publication_attempted_genesis=new.genesis
        old_archive=carry_archive
        old_relay=carry_relay
        if critic_gossip is not None:
            if archive.source_genesis not in critic_gossip.known_actor_epochs:
                raise PatchError('unknown predecessor for Critic epoch transition')
            # publish_new_epoch executes only after the verified quorum
            # certificate, complete carry handoff, and frozen source writer.
            critic_gossip.register_certified_epoch(new.genesis,archive.source_genesis)
            if trajectory_gossip is not None:
                trajectory_gossip.actor_epoch=new.genesis
                # Keep the shared value head while resetting any optimizer
                # history calculated for a previous Actor epoch.
                trajectory_gossip.persist()
        retiring_epoch_resources.extend((label,resource) for label,resource in (
            ("old carry relay",old_relay),("old carry archive",old_archive),
            ("old optimizer",old.optimizer),("old journal",old.journal))
            if resource is not None)
        model,adapter,optimizer,journal=(new.model,new.adapter,new.optimizer,new.journal)
        for slot in slots.values():
            if slot.node is not None:
                slot.node.inventory_cursor=0
                slot.node.frontier_advertisement_cursor=0
        _storage_budget.journal=journal
        _online_gc_peer.switch_journal(journal)
        await close_retiring_epoch('old optimizer',old.optimizer,
                                   getattr(old.optimizer,'close',lambda:None))
        engine=new_engine;genesis=new.genesis;carry_archive=archive
        if critic_gossip is not None:
            # Keep the independent Critic and its signed history across the
            # verified Actor generation switch; update PPO's Actor reference.
            args._v65_mixer_adapter=adapter
            critic_gossip.lock=adapter.lock
        local_steps=0;pending[0]=0;emitted=journal.next_seq(args.peer_id)-1
        mps_replay.reset()
        mps_replay.last_good_context=None
        context_pressure.reset_evidence()
        if _wan_bandit is not None:
            _wan_bandit.set_training_context(training_context_key(args,genesis))
        partial_selected=partial_target_indices(
            len(adapter.groups),args.partial_loha_fraction,emitted+1)
        apply_training_mask(adapter,partial_selected)
        nonlocal_optimizer[0]=optimizer
        next_checkpoint=(journal.count()//args.checkpoint_every+1)*args.checkpoint_every if args.checkpoint_every else None
        if old_relay is not None:
            await close_retiring_epoch("old carry relay",old_relay,old_relay.close_async)
        if old_archive is not None:
            await close_retiring_epoch("old carry archive",old_archive,old_archive.close)
        if carry_relay is not None:
            class _OldCarryView53:
                genesis=archive.source_genesis
                db=archive.journal.db
                get=archive.journal.get
                get_async=archive.journal.get_async
                has=archive.journal.has
            carry_relay=AdjacentEpochCarryGossip(source_genesis=archive.source_genesis,
                source_journal=_OldCarryView53(),spool=epoch_dir/'carry-spool',
                carry_archive=archive,max_event=args._effective_patch_bytes)
        inbound_pipeline=AsyncInboundPipeline(engine,inbound_committed,
            max_queue=getattr(args,'inbound_queue',32),commit_lock=inbound_commit_lock,
            carry_archive=carry_archive)
        inbound_pipeline.start()
        if generation_bridge is not None:generation_bridge.neighbors.clear()
        network_receiver_task=asyncio.create_task(network_receiver_loop(),
            name='kcia-network-receiver')
        epoch_writer_frozen=False
        await close_retiring_epoch("old journal",old.journal,old.journal.close)
        auto_epoch_candidate.pop(new.genesis,None)
        auto_epoch_prepared.pop(new.genesis,None)
        # V88: the durable new epoch pointer has already been published by
        # TrainerStepRouter. Resolve the locally verified QUORUM chain before
        # scheduling any destructive source-log retirement. A failure or
        # missing certificate leaves the full signed old history intact.
        if auto_committee is not None and generation_trainer_ledger is not None:
            try:
                from .epoch_trainer_boot_v52 import resolve_certified_boot
                from .compact_journal_gc_v88 import collect_certified_compact_source
                verified_gc_boot=resolve_certified_boot(
                    root=epoch_dir,journal_base=Path(args.journal),
                    ledger=generation_trainer_ledger,root_genesis=root_genesis,
                    max_state_bytes=args.max_state_gb*1024**3)
                if verified_gc_boot is None or verified_gc_boot.epoch!=new.epoch:
                    raise PatchError('certified GC target does not match active generation')
                async def gc_old_after_swap():
                    try:
                        done=await asyncio.to_thread(
                            collect_certified_compact_source,verified_gc_boot,
                            active_pointer=epoch_dir/'active-epoch.json')
                        if done:
                            print(f'V88 COMPACT GC retired old signed writer '
                                  f'{verified_gc_boot.source_path}',flush=True)
                    except (PatchError,OSError,ValueError,sqlite3.Error) as exc:
                        log.warning('v88 certified old journal GC safely deferred: %s',exc)
                track_certified_gc(gc_old_after_swap(),'kcia-v88-certified-gc')
            except (PatchError,OSError,ValueError,sqlite3.Error) as exc:
                log.warning('v88 certified source retirement skipped: %s',exc)
        # Non-blocking, read-only archival of an ALREADY certified v2 pair.
        # Never start it on the same disk: that would amplify ENOSPC. No
        # quorum vote, serving behavior, or destructive GC depends on this.
        delta_dir=getattr(args,'live_delta_archive_dir',None)
        if delta_dir is not None and new.epoch>=2 and generation_compact_ledger is not None:
            from .live_delta_archive_v15046 import archive_committed_pair
            archive_trust={peer:generation_compact_ledger.trusted[peer]
                for peer in generation_compact_ledger.committee}
            async def save_committed_delta(epoch=new.epoch):
                try:
                    info=await asyncio.to_thread(
                        archive_committed_pair,
                        ledger_path=Path(str(args.journal)+'.generation-compact.sqlite3'),
                        room=args.room_id,genesis=root_genesis,trusted=archive_trust,
                        epoch=epoch,incoming=snapshot_recv,store=snapshot_store,
                        archive_root=delta_dir)
                    print(f'KCIA LIVE DELTA ARCHIVED epoch={epoch} '
                          f'compressed_bytes={info.get("archive_bytes",0)} '
                          f'status={info["status"]}',flush=True)
                except Exception as exc:
                    log.warning('optional external delta archive deferred: %s',exc)
            task=asyncio.create_task(save_committed_delta(),name='kcia-v15046-external-delta')
            live_delta_tasks.add(task)
            task.add_done_callback(live_delta_tasks.discard)
        print(f'LIVE EPOCH ACTIVATED epoch={new.epoch} genesis={genesis[:16]} '
              f'carried={archive.journal.count()} (new optimizer, journal, WebRTC)',flush=True)
        return True

    def make_auto_epoch_service():
        selected_ledger=(generation_trainer_ledger if getattr(args,'generation_v2_trainer',False)
                         else generation_ledger)
        if selected_ledger is None:return None
        # Reconstruct the active pointer FIRST at startup (v52). Only this
        # verified trainer is allowed to open the v53 publishing service.
        async def old_frozen(_old):return epoch_writer_frozen
        async def carry_complete(old,new,proposal):
            bundle=auto_epoch_candidate.get(new.genesis)
            if not epoch_writer_frozen or bundle is None:
                raise PatchError('attempted carry without old ingress barrier')
            bundle[2].verify_handoff_receipt()
        return LiveEpochSwitchService(ledger=selected_ledger,router=trainer_router,
            root=epoch_dir,build_shadow=build_epoch_shadow,
            verify_local=verify_epoch_local,
            flush_unpublished=freeze_old_epoch,carry_suffix=carry_complete,
            transport_handoff=publish_new_epoch,attest_journal=attest_new_epoch,
            old_ingress_frozen=old_frozen,
            single_resident_materialize=(materialize_epoch_in_place
                if single_resident_epoch else None))

    async def network_receiver_loop():
        # The trainer awaits model forward/backward in a worker thread.  This
        # coroutine continues to drain signed DataChannels throughout that
        # time, rather than processing arrivals only between minibatches.
        next_carry_send=0.0
        while not shutdown.is_set():
            await read_peer_events()
            if carry_relay is not None and generation_bridge is not None:
                if loop.time()>=next_carry_send:
                    next_carry_send=loop.time()+.05
                    carry_relay.tick(((p,s.node) for p,s in slots.items()
                        if not s.disabled and s.node is not None),now=loop.time())
                await carry_relay.flush_completed(inbound_pipeline.submit)
            await asyncio.sleep(.003)

    certified_join_last_attempt={}
    async def maybe_install_snapshot():
        nonlocal optimizer, initial_complete
        if bootstrap.snapshot_installed or not bootstrap.fresh_join:
            return
        from .shards import read_manifest
        for peer,manifest in list(received_snapshots.items()):
            tip=snapshot_tips.get(peer)
            if tip is None:
                # Distinct transport routes exist: a generation-certified
                # data-only checkpoint NEVER comes with a v1 snapshot-tip.
                # The old path waited forever for a tip that may not exist.
                # A completely NEW member may instead adopt this checkpoint
                # via its independently verified QUORUM certificate, using a
                # new generation journal and a crash-atomic pointer. No local
                # signed history is ever discarded or reinterpreted.
                ledger=(generation_trainer_ledger if
                    getattr(args,'generation_v2_trainer',False)
                    else generation_ledger)
                if (room_only and ledger is not None and
                    loop.time()-certified_join_last_attempt.get(peer,-100)>3):
                    certified_join_last_attempt[peer]=loop.time()
                    from .certified_cold_join_v15015 import (
                        promote_certified_join,
                        CertifiedColdJoinReady)
                    # Ledger SQLite is bound to this trainer thread. Complete
                    # shard SHA checks below are offloaded after proof lookup.
                    from .certified_cold_join_v15015 import certified_proposal_for_manifest
                    proposal=certified_proposal_for_manifest(ledger,manifest,
                        original_journal=Path(args.journal),root_genesis=root_genesis,
                        room=args.room_id)
                    if proposal is not None:
                        from types import SimpleNamespace
                        from .live_epoch_switch_v48 import verify_candidate_files,certified_genesis
                        from .shards import read_manifest
                        await asyncio.to_thread(verify_candidate_files,
                            SimpleNamespace(manifest=manifest,store=snapshot_store),proposal,
                            max_state_bytes=args.max_state_gb*1024**3)
                        meta=read_manifest(manifest,max_state_bytes=args.max_state_gb*1024**3)
                        if meta['model_id']!=adapter.model_id or meta['revision']!=adapter.revision:
                            raise PatchError('certified cold-join model identity mismatch')
                        ready=CertifiedColdJoinReady(epoch=proposal['epoch'],
                            genesis=certified_genesis(proposal),manifest=proposal['manifest'],
                            room=args.room_id,root_genesis=root_genesis)
                        # The exact same quorum certificate and all on-disk
                        # shards are rechecked before the durable pointer.
                        promote_certified_join(args,ready,signer=signer,
                            verifier=room_verify,ledger=ledger,
                            max_state_bytes=args.max_state_gb*1024**3)
                        print(f'CERTIFIED COLD-JOIN: epoch={ready.epoch} '
                              f'checkpoint={ready.manifest[:16]} verified; '
                              'restarting in authenticated successor generation',flush=True)
                        raise ready
                continue
            expected_sha,events_digest,event_count,cutoffs=tip
            if received_hashes.get(peer)!=expected_sha:
                continue  # Tip may describe a newer snapshot; request anew.
            meta=read_manifest(manifest,max_state_bytes=args.max_state_gb*1024**3)
            if meta['peer_id']!=peer or meta['model_id']!=adapter.model_id or meta['revision']!=adapter.revision:
                raise PatchError('received snapshot has wrong peer or model identity')
            # Do not rescan the ENTIRE signed journal several times per
            # second while a cold joiner waits for one missing event. The
            # journal is append-only; the same boundary and row count cannot
            # produce a new result. Recheck immediately after any durable
            # incoming event or changed snapshot tip.
            journal_count = journal.count()
            boundary = (expected_sha,events_digest,event_count,journal_count)
            if snapshot_history_still_unchanged(snapshot_history_mismatches.get(peer),
                    manifest_sha=expected_sha,inventory_sha=events_digest,
                    event_count=event_count,journal_count=journal_count):
                continue
            current_digest,current_count,_=snapshot_inventory(journal,cutoffs)
            if (current_digest,current_count)!=(events_digest,event_count):
                snapshot_history_mismatches[peer]=boundary
                # Must not replay the same updates on top of a complete snapshot.
                # The transfer is complete: wait for the missing journal events,
                # rather than downloading the same multi-GB model repeatedly.
                stamp=time.monotonic()
                if stamp-history_reported_at.get(peer,0)>10:
                    print(f'SNAPSHOT HISTORY WAIT peer={peer} '
                          f'verified_model=yes events={current_count}/{event_count} '
                          f'boundary_match={current_digest==events_digest}',flush=True)
                    history_reported_at[peer]=stamp
                continue
            # Any durable, unsealed LoHA + AdamW state must be committed before
            # installing a peer baseline so crash recovery cannot lose it.
            if local_steps or pending[0]:
                # Caller already owns inbound_commit_lock; never re-enter it.
                raise PatchError("snapshot install requires sealed local steps")
            # Install verified shards directly: no giant intermediate .fstate
            # and no second whole-model allocation. This runs off the event
            # loop, at the quiescent training boundary established above.
            from .shards import apply_sharded_effective_state
            await model_task(apply_sharded_effective_state,
                model,adapter,manifest,snapshot_store,
                model_id=adapter.model_id,revision=adapter.revision,
                max_state_bytes=args.max_state_gb*1024**3,device=execution_device(args))
            # Later updates absent from the source's snapshot must be applied
            # AFTER the snapshot. Covered events must not be double-applied.
            from .elastic import unpack_event
            suffix=0
            for wire,weight in journal.events_with_weights():
                origin,meta,_,_=unpack_event(wire,trusted,unsafe=args.unsafe_unsigned)
                if meta['seq']<=cutoffs.get(origin,0):continue
                info,parts=engine._check(wire)
                engine._apply_checked(replace(info,mix_weight=weight),parts)
                suffix+=1
            # Journal remains the complete durable restart authority. On
            # restart, genesis+all signed events reconstruct identical state.
            # A fresh join receives a fully verified GLOBAL model. The importer
            # resets local factors; match its anchor, and restart moments ONLY
            # here (not after ordinary signed gossip updates).
            with adapter.lock, torch.no_grad():
                for g in adapter.groups:
                    for j,part in enumerate(g.overlay.local.parts):
                        getattr(g.overlay.anchor,f'part{j}').copy_(part.detach())
            await working_saver.drain()
            await paired_saver.drain()
            old_optimizer=optimizer
            optimizer=new_optimizer();optimizer.zero_grad(set_to_none=True)
            await trainer_router.replace_optimizer(old_optimizer, optimizer)
            if hasattr(old_optimizer,'close'):old_optimizer.close()
            nonlocal_optimizer[0]=optimizer
            from .localprogress import _tip
            await model_task(save_working,journal,adapter,
                optimizer,0,journal_tip=_tip(journal),device=execution_device(args))
            # The verified model already covers the signed journal cut-off.
            # Inventory-page readiness is *not* a second mandatory initial
            # barrier: the neighbor may be concurrently announcing newer
            # events forever. Elastic anti-entropy handles those asynchronously.
            bootstrap.confirm_verified_snapshot()
            with journal.db:
                journal.db.execute(
                    "INSERT OR REPLACE INTO meta(name,value) VALUES('initial_ready','1')")
            initial_complete=True
            print(f'SNAPSHOT READY: verified full model from {peer}; '
                  f'events={event_count}, suffix_events={suffix}, manifest={manifest}',flush=True)
            print(f'JOIN READY: verified-full-model-snapshot; '
                  f'events={journal.count()} peer={args.peer_id}',flush=True)
            return

    async def compact_vote_worker(p,pages):
        """Verify full checkpoint bytes and journal cut off the asyncio loop."""
        from .epoch_certificate_v46 import CompactEpochLedger
        import sqlite3
        from contextlib import closing
        cut_path=journal.path
        def worker():
            ledger=CompactEpochLedger(Path(str(args.journal)+'.generation-compact.sqlite3'),
                room=args.room_id,peer=args.peer_id,committee=generation_committee,
                signer=signer,trusted=trusted,genesis=root_genesis)
            try:
                with closing(sqlite3.connect(cut_path,timeout=30)) as cut_db:
                    manifest=snapshot_recv/(p['manifest']+'.fmanifest')
                    if not manifest.is_symlink() and manifest.is_file():
                        return ledger.vote(p,pages=pages,journal_db=cut_db,
                                           manifest_path=manifest,shard_store=snapshot_store)
                    candidate=delta_candidate_path(delta_root,p)
                    if delta_live_enabled and candidate.is_dir() and not candidate.is_symlink():
                        parent=delta_parent_location(ledger,p['epoch'],
                            views_root=epoch_dir/'checkpoints'/'views',
                            incoming=snapshot_recv,snapshot_store=snapshot_store)
                        if parent is None:raise PatchError('delta committee still needs verified parent')
                        return ledger.vote(p,pages=pages,journal_db=cut_db,
                            delta_candidate=candidate,parent_manifest=parent[0],parent_store=parent[1])
                    raise PatchError('no full or independently verified delta candidate for quorum vote')
            finally:ledger.close()
        return await await_worker_boundary(asyncio.create_task(asyncio.to_thread(worker)))

    compact_last_export=0
    compact_last_export_bytes=0
    compact_export_task=None
    compact_export_started=0.0
    # V95: the local writer is intentionally paused at 80% pressure. A failed
    # export MUST retry on a monotonic timer, even if no further events or
    # bytes are added to the signed journal.
    from .epoch_export_retry_v95 import EpochExportRetry
    compact_retry=EpochExportRetry()
    async def maybe_propose_compact_epoch():
        nonlocal compact_last_export,compact_last_export_bytes,compact_export_task,compact_export_started
        import sqlite3
        frequency=getattr(args,'generation_v2_propose_every',0)
        if not frequency or not initial_complete:
            return
        # The expensive model+shard I/O runs concurrently with new training
        # steps. Only the short low-rank factor+cut capture needs ingress and
        # optimizer admission locked at a sealed step boundary.
        if compact_export_task is not None:
            if not compact_export_task.done():
                return
            completed=compact_export_task
            compact_export_task=None
            compact_export_started=0.0
            try:
                epoch_at_capture,parent_at_capture,p,pages,receipt=completed.result()
                if (trainer_router.current.epoch!=epoch_at_capture-1 or
                        generation_compact_ledger.head()!=parent_at_capture):
                    log.warning('obsolete compact snapshot ignored after epoch switch')
                else:
                    # Crash during offer() can leave a durable partial candidate.
                    # Only repair it with the EXACT same cut/checkpoint. A new
                    # distinct proposal for the same epoch is forbidden.
                    existing=generation_compact_control.db.execute(
                        'SELECT wire FROM proposals WHERE epoch=?',
                        (p['epoch'],)).fetchone()
                    if existing is not None and json.loads(existing[0]) != p:
                        raise PatchError('V95 checkpoint re-export disagrees with the durable '
                            'candidate for this epoch; refusing to fork a pinned 1/1 certificate')
                    generation_compact_control.receive_export_receipt(receipt,p)
                    generation_compact_control.offer(p,pages)
                    compact_retry.succeeded()
                    print(f'COMPACT EPOCH CANDIDATE epoch={p["epoch"]} '
                          f'origins={p["frontier_header"]["total"]} '
                          f'pages={len(pages)} manifest={p["manifest"][:16]}',flush=True)
            except (PatchError,OSError,sqlite3.Error,ValueError,RuntimeError) as exc:
                delay=compact_retry.failed(loop.time(),exc)
                log.warning('V95 compact checkpoint export failed (retry in %.0fs): %s',delay,exc)
            return
        from .journal_pressure_v87 import should_propose_for_pressure
        log_bytes=journal.total_bytes()
        pressure_due=should_propose_for_pressure(
            log_bytes, journal.max_bytes, compact_last_export_bytes)
        if (generation_compact_control is None or generation_trainer_ledger is None or
                not generation_committee or args.peer_id!=min(generation_committee)):
            return
        # Never retry a failed export in a tight loop, and never require fresh
        # log growth during V89 HOLD (which expressly stops local training).
        if compact_retry.failures and not compact_retry.can_retry(loop.time()):
            return
        if (emitted-compact_last_export<frequency and not pressure_due and
                not compact_retry.can_retry(loop.time())):
            return
        latest=generation_compact_ledger.latest()
        if latest is not None and latest['proposal']['epoch']>trainer_router.current.epoch:
            return
        target_epoch=trainer_router.current.epoch+1
        parent=generation_compact_ledger.head()
        existing_row=generation_compact_control.db.execute(
            'SELECT digest,wire FROM proposals WHERE epoch=? LIMIT 1',
            (target_epoch,)).fetchone()
        if existing_row is not None:
            # For complete candidates, a separate worker validates the full
            # checkpoint and commits the locally signed vote (1/1 in solo
            # rooms). An incomplete candidate may result from a crash halfway
            # through offer(); try to reconstruct *the same exact proposal*.
            existing_digest,raw=existing_row
            candidate=json.loads(raw)
            pages_present=generation_compact_control.db.execute(
                'SELECT COUNT(*) FROM pages WHERE digest=?',
                (existing_digest,)).fetchone()[0]
            has_receipt=generation_compact_control.db.execute(
                'SELECT 1 FROM exporter_receipts WHERE digest=?',
                (existing_digest,)).fetchone() is not None
            has_manifest=(snapshot_recv/(candidate['manifest']+'.fmanifest')).is_file()
            if has_receipt and pages_present==candidate['frontier_header']['pages'] and has_manifest:
                compact_retry.stage='candidate-awaiting-votes-or-activation'
                return
            compact_retry.stage='repairing-incomplete-durable-candidate'
            if compact_retry.failures and not compact_retry.can_retry(loop.time()):
                return
        from types import SimpleNamespace
        from .epoch_export_v57 import export_at_step_boundary
        from .epoch_frozen_export_v58 import (capture as freeze_export,
                                                     finish_deferred_frontier)
        compact_last_export=emitted
        compact_last_export_bytes=log_bytes
        compact_retry.started()
        if pressure_due:
            log.warning('signed journal at %.1f%% of its cap: requesting early certified epoch export',
                        100.0*log_bytes/max(1,journal.max_bytes))
        try:
            if not await seal_if_needed():
                compact_retry.stage="seal-deferred"
                return
            async with inbound_commit_lock:
                check_live_mutations()
                def capture_worker():
                    # Read-only WAL snapshot is pinned BEFORE factors are
                    # captured, while the trainer and ingress are fenced.
                    # The O(history) prefix scan runs only after release.
                    db=sqlite3.connect(journal.path,timeout=30,
                                       check_same_thread=False)
                    try:
                        db.execute('PRAGMA query_only=ON')
                        db.execute('BEGIN')
                        db.execute('SELECT COALESCE(MAX(rowid),0) FROM events').fetchone()
                        frozen=freeze_export(journal=SimpleNamespace(db=db),
                            model=model,adapter=adapter,defer_frontier=True,
                            max_factor_bytes=min(256*1024**2,
                                                 args.max_state_gb*1024**3))
                        return frozen,db
                    except BaseException:
                        db.close()
                        raise
                frozen,snapshot_db=await model_task(capture_worker,device=execution_device(args),model=model)
            captured_model=model
            captured_adapter=adapter
            captured_journal_path=journal.path
            def export_worker():
                try:
                    completed=finish_deferred_frontier(frozen,snapshot_db)
                finally:
                    # Never hold a WAL read transaction while writing a large
                    # checkpoint: it would indefinitely pin the growing WAL.
                    snapshot_db.close()
                with sqlite3.connect(captured_journal_path,timeout=30) as db:
                    db.execute('PRAGMA query_only=ON')
                    view=SimpleNamespace(db=db,count=lambda:db.execute(
                        'SELECT COUNT(*) FROM events').fetchone()[0])
                    # Delta-first is allowed only with a local, fully verified
                    # previous certified checkpoint. Genesis -> epoch 1 still
                    # uses the existing full-shard exporter as its root.
                    use_delta=False
                    if delta_live_enabled and target_epoch>=2:
                        local_ledger=__import__('patchlib.epoch_certificate_v46',
                            fromlist=['CompactEpochLedger']).CompactEpochLedger(
                            Path(str(args.journal)+'.generation-compact.sqlite3'),
                            room=args.room_id,peer=args.peer_id,
                            committee=generation_committee,signer=signer,
                            trusted=trusted,genesis=root_genesis)
                        try:
                            parent_paths=delta_parent_location(local_ledger,target_epoch,
                                views_root=epoch_dir/'checkpoints'/'views',
                                incoming=snapshot_recv,snapshot_store=snapshot_store)
                            if parent_paths is not None:
                                from .epoch_delta_candidate_v15047 import export_delta_candidate
                                archive=delta_candidate_path(delta_root,
                                    {'epoch':target_epoch,'manifest':'0'*64})
                                # Name by final manifest after export; a random
                                # exclusive stage name is already used inside.
                                import secrets
                                temporary=delta_root/('pending-'+secrets.token_hex(12))
                                try:
                                    p,pages,receipt=export_delta_candidate(
                                      ledger=local_ledger,journal=view,model=captured_model,
                                      adapter=captured_adapter,parent_manifest=parent_paths[0],
                                      parent_store=parent_paths[1],archive=temporary,
                                      room=args.room_id,epoch=target_epoch,
                                      replicas=list(generation_committee),
                                      signer=signer,peer=args.peer_id,
                                      max_state_bytes=args.max_state_gb*1024**3,
                                      shard_bytes=args.shard_mb*1024**2,frozen=completed)
                                    archive=delta_candidate_path(delta_root,p)
                                    os.rename(temporary,archive)
                                    use_delta=True
                                finally:
                                    if temporary.exists():
                                        import shutil
                                        shutil.rmtree(temporary)
                        finally:local_ledger.close()
                    if not use_delta:
                        p,pages,receipt=export_at_step_boundary(
                            journal=view,model=captured_model,adapter=captured_adapter,
                            store=snapshot_store,incoming=snapshot_recv,
                            room=args.room_id,epoch=target_epoch,parent=parent,
                            replicas=list(generation_compact_ledger.committee),
                            signer=signer,peer=args.peer_id,
                            max_state_bytes=args.max_state_gb*1024**3,
                            shard_bytes=args.shard_mb*1024**2,frozen=completed)
                    return target_epoch,parent,p,pages,receipt
            compact_export_started=loop.time()
            compact_export_task=asyncio.create_task(
                model_task(export_worker,device=execution_device(args),model=model),name='kcia-v58-cow-shard-export')
        except (PatchError,OSError,sqlite3.Error,ValueError,RuntimeError) as exc:
            # If a capture fails, pressure HOLD will not advance emitted or
            # signed bytes. Retrying solely on the next growth threshold
            # deadlocks a 1/1 room indefinitely.
            delay=compact_retry.failed(loop.time(),exc)
            log.warning('V95 compact checkpoint capture failed (retry in %.0fs): %s',delay,exc)

    async def maybe_checkpoint():
        nonlocal next_checkpoint,optimizer
        if next_checkpoint is None or journal.count()<next_checkpoint:return
        # Make a bounded, durable recovery point of the *committed* base.
        if not await seal_if_needed():
            return
        from .shards import export_state_sharded
        from .optional_checkpoint_guard_v15052 import try_optional_sharded_export
        root=Path(args.checkpoint_dir)
        async with inbound_commit_lock:
            check_live_mutations()
            count=journal.count()
            manifest=root/f'elastic-{count:09d}.fmanifest'
            saved,save_status=await try_optional_sharded_export(
                model=model,adapter=adapter,store=root/'objects-store',
                manifest=manifest,worker=model_task,device=execution_device(args),
                exporter=export_state_sharded,
                max_state_bytes=args.max_state_gb*1024**3,
                reserve_mib=getattr(args,'min_free_disk_mib',512),
                model_id=adapter.model_id,revision=adapter.revision,
                peer_id=args.peer_id,seq=count,shard_bytes=args.shard_mb*1024**2)
            if saved is None:
                # Not an epoch commit; never write a descriptor for a partial
                # model. Back off until the next signed-update threshold.
                next_checkpoint=journal.count()+max(1,args.checkpoint_every)
                return
            # Signed checkpoint descriptor binds manifest+genesis to a complete
            # log inventory. It does not automatically authorize an epoch reset.
            history_hash=hashlib.sha256();offset=0
            # One ordered SQLite cursor rather than repeated OFFSET scans.
            for row in journal.db.execute('SELECT origin,seq,digest FROM events ORDER BY rowid'):
                history_hash.update(_canonical_json(list(row))+b'\n')
                offset+=1
            if offset != count:
                raise PatchError('checkpoint inventory changed during export')
        payload={'protocol':'kcia-elastic-checkpoint-v1',
                 'origin':args.peer_id,'genesis':genesis,'event_count':offset,
                 'event_inventory_sha256':history_hash.hexdigest(),
                 'manifest_sha256':hashlib.sha256(manifest.read_bytes()).hexdigest()}
        contents=_canonical_json(payload)
        if signer:
            payload['signature']=signer(len(contents),hashlib.sha256(contents).hexdigest())
        target=manifest.with_suffix('.checkpoint.json')
        tmp=target.with_suffix('.part')
        with tmp.open('wb') as handle:
            handle.write(_canonical_json(payload));handle.flush();os.fsync(handle.fileno())
        os.replace(tmp,target)
        print(f'elastic recovery checkpoint: {manifest} ({count} journal events)',flush=True)
        next_checkpoint=(journal.count()//args.checkpoint_every+1)*args.checkpoint_every

    async def wal_maintenance():
        # WAL frames are already durable before acknowledgement. This merely
        # transfers them to the main DB outside the latency-critical INSERT.
        while not shutdown.is_set():
            try:
                await asyncio.wait_for(shutdown.wait(), timeout=3.0)
                break
            except asyncio.TimeoutError:
                pass
            async with wal_cycle_lock:
                journals=[journal]
                for lane in (critic_gossip,trajectory_gossip,carry_archive):
                    if lane is not None:
                        journals.append(lane.journal)
                for active in dict.fromkeys(journals):
                    if shutdown.is_set():
                        return
                    try:
                        await await_worker_boundary(asyncio.create_task(asyncio.to_thread(
                            active.maintain_wal)))
                    except (OSError,sqlite3.Error) as exc:
                        # A transient busy/disk error must not kill the periodic
                        # task and leave all future WAL files unmaintained.
                        log.warning('WAL maintenance deferred for %s: %s',active.path,exc)

    # Use one mutable reference when updating optimizer in nested receive handler.
    nonlocal_optimizer=[optimizer]
    heartbeat_task=None
    watchdog_task=None
    network_receiver_task=None
    wal_maintenance_task=None
    last_swarm_report=0.0
    last_snapshot_priority_report=0.0
    next_outgoing_gc=0.0
    last_free_disk_check=0.0
    last_disk_pressure_report=float('-inf')
    disk_pressure_active=False
    last_epoch_pressure_report=0.0
    resource_emergency_stop=False
    resource_last_check=0.0
    rss_pressure_active=False
    rss_pressure_last_log=0.0
    rss_last_reclaim=0.0
    from .memory_runtime_v15026 import (SoftMemoryReclaimer, memory_snapshot)
    memory_reclaimer=SoftMemoryReclaimer(interval_seconds=30.0)
    next_memory_report=0.0

    async def recover_rss_pressure(exc):
        """Cooperatively PAUSE instead of killing a trainer on transient RSS.

        Never drop a signed event or unsealed gradients to satisfy the budget.
        A persistent explicit quota pauses local steps; a genuine host/cgroup
        exhaustion is the only reason to take the old safe-shutdown path.
        """
        nonlocal rss_pressure_active,rss_pressure_last_log,rss_last_reclaim
        now=loop.time()
        if now-rss_last_reclaim >= 5.0:
            rss_last_reclaim=now
            # A checkpoint writer can hold a complete immutable CPU copy.
            # Let it FINISH before sampling RSS again. It is optional, but
            # its already captured tensors must not be mutated or discarded.
            if working_saver.task is not None and not working_saver.task.done():
                await working_saver.drain()
            if paired_saver.task is not None and not paired_saver.task.done():
                await paired_saver.drain()
            import gc
            await asyncio.to_thread(gc.collect)
            # This does not release live tensors; it only clears unused GPU
            # allocator cache. On macOS MPS uses unified host RAM.
            if str(actor_device).startswith('mps') and hasattr(torch.mps,'empty_cache'):
                await asyncio.to_thread(torch.mps.empty_cache)
            # Do NOT raise the frozen post-load RSS quota to follow an
            # unbounded allocation leak. Recover only by freeing memory.
        try:
            resource_guard.check()
        except ResourceBudgetExceeded as still_high:
            rss_pressure_active=True
            if now-rss_pressure_last_log >= 30.0:
                rss_pressure_last_log=now
                print(f'KCIA RSS PRESSURE HOLD: {still_high}; local optimizer paused '
                      'while journal, signed networking and checkpoint writer remain '
                      'available; retrying in 3s',flush=True)
            if resource_guard.critically_low():
                # Do not let the OS OOM-kill the worker and potentially its
                # neighbors. All signed data stays durable on disk.
                print('KCIA RSS CRITICAL: host/cgroup RAM exhausted; safe '
                      'worker shutdown without a new optimizer export',flush=True)
                return 'critical'
            record_telemetry('rss-pressure')
            await asyncio.sleep(3.0)
            return 'hold'
        else:
            if rss_pressure_active:
                print('KCIA RSS PRESSURE RECOVERED: resuming local optimizer',flush=True)
            rss_pressure_active=False
            return 'ready'

    async def service_live_eval():
        if live_eval is None or live_eval.request is None:
            return
        async def evaluate(request):
            if shutdown.is_set() or epoch_writer_frozen or trainer_router.fatal or trainer_router.pending_publication:
                raise RuntimeError('Trainer is stopping or switching certified epochs; retry EVAL')
            if room_manifest is None or (room_only and not initial_complete):
                raise RuntimeError('Verified model is not ready yet; retry EVAL after initial sync')
            # Freeze only weight application and critic mutations, not the RTC
            # loop. The main trainer is already between model operations.
            async with auxiliary_model_fence(critic_step_lock, inbound_commit_lock):
                check_live_mutations()
                if resource_guard.critically_low():
                    raise RuntimeError('Host memory critically low; Live EVAL refused')
                metadata = {'checkpoint_seq': None, 'live_event_count': journal.count(),
                            'live_steps': total_steps, 'live_epoch': trainer_router.current.epoch}
                from functools import partial
                infer = partial(live_eval.evaluate, request, model, adapter, room_manifest,
                                device=actor_device, context=args.max_length, metadata=metadata)
                task = asyncio.create_task(model_task(infer, device=execution_device(args), model=model))
                return await await_live_eval_worker(task, request.cancelled)
        await live_eval.serve_pending(evaluate)

    async def live_eval_during_disk_hold():
        # The unpublished adapter has not been sealed. Read it as-is; do not
        # mutate factors, sequence, optimizer or durable history to run EVAL.
        await service_live_eval()
        return await _storage_budget.recover(force=True)

    try:
        startup.handoff()
        if recover_compact_gc is not None:
            track_certified_gc(recover_compact_gc(),'kcia-v88-recover-certified-gc')
        update_roster()
        heartbeat_task=asyncio.create_task(heartbeat_daemon(),name='kcia-heartbeat')
        watchdog_task=asyncio.create_task(loop_stall_watchdog(shutdown),name='kcia-loop-watchdog')
        inbound_pipeline.start()
        network_receiver_task=asyncio.create_task(network_receiver_loop(),name='kcia-network-receiver')
        wal_maintenance_task=asyncio.create_task(wal_maintenance(),name='kcia-wal-checkpoint')
        while not shutdown.is_set() and (args.rounds == 0 or emitted < args.rounds):
            _online_gc_peer.beat()
            check_live_mutations()
            await service_live_eval()
            # Owner-attested Genesis handoff is allowed only for a completely
            # untrained cold joiner. Verify file+tensor SHA outside the aiortc
            # callback, then close the old journal before selecting new state.
            if bootstrap.fresh_join and journal.count()==0 and not persisted_ready:
                for slot in slots.values():
                    node=slot.node
                    if node is None:
                        continue
                    # Retry a signed request if SCTP backpressure prevented
                    # the initial send immediately after HELLO verification.
                    if (node.bootstrap_only and node.bootstrap_remote_attestation is not None
                            and not node.bootstrap_requested and node.verified_at):
                        node.bootstrap_requested=node.control('genesis-request')
                    if node.bootstrap_downloaded is None:
                        continue
                    incoming=node.bootstrap_downloaded
                    node.bootstrap_downloaded=None
                    if not getattr(args,'auto_state',False) or not args.state_base:
                        raise PatchError('automatic Genesis import requires a new --auto-state room')
                    from .genesis_autosync_v1509 import (check_received_archive,
                        AutoGenesisReceived)
                    await asyncio.to_thread(check_received_archive,incoming,
                        node.bootstrap_remote_attestation,manifest=room_manifest,
                        room=args.room_id,genesis_input=genesis_input,
                        max_bytes=args.max_state_gb*1024**3)
                    print('GENESIS AUTO-SYNC: owner signature and state SHA verified; '
                          'stopping provisional empty journal for safe restart',flush=True)
                    raise AutoGenesisReceived(file=incoming,
                        attestation=node.bootstrap_remote_attestation,
                        original_journal=Path(args.journal).resolve(),
                        original_base=Path(args.state_base).resolve(),
                        manifest=room_manifest,room=args.room_id,
                        context=genesis_input,max_bytes=args.max_state_gb*1024**3)
            # Check RSS even when no gradient step runs (e.g. a slow initial
            # snapshot, data provider stall, or reconnection). Otherwise a
            # background receive/store path could exhaust RAM during HOLD.
            if loop.time() - resource_last_check >= 3.0:
                resource_last_check = loop.time()
                # Proactively reclaim only caches/unreachable objects before
                # a transient expansion becomes a real macOS unified-RAM OOM.
                # Never touch live LoHA factors or signed journal entries.
                reclaimed=await memory_reclaimer.maybe_reclaim(
                    resource_guard,torch_module=torch,device=str(actor_device),now=resource_last_check)
                if reclaimed is not None:
                    old,new=reclaimed
                    print('KCIA MEMORY RECLAIM '
                          f'rss_before_mib={old["rss_bytes"]//1048576} '
                          f'rss_after_mib={new["rss_bytes"]//1048576} '
                          f'available_mib={new["available_bytes"]//1048576 if new["available_bytes"] is not None else -1} '
                          f'mps_driver_before_mib={old["device_driver_bytes"]//1048576 if old["device_driver_bytes"] is not None else -1} '
                          f'mps_driver_after_mib={new["device_driver_bytes"]//1048576 if new["device_driver_bytes"] is not None else -1}',
                          flush=True)
                if resource_last_check >= next_memory_report:
                    next_memory_report = resource_last_check + 30.0
                    memory=memory_snapshot(resource_guard,torch_module=torch,device=str(actor_device))
                    print('KCIA MEMORY '
                          f'rss_mib={memory["rss_bytes"]//1048576} '
                          f'budget_mib={memory["rss_budget_bytes"]//1048576} '
                          f'available_mib={memory["available_bytes"]//1048576 if memory["available_bytes"] is not None else -1} '
                          f'device_allocated_mib={memory["device_allocated_bytes"]//1048576 if memory["device_allocated_bytes"] is not None else -1} '
                          f'device_driver_mib={memory["device_driver_bytes"]//1048576 if memory["device_driver_bytes"] is not None else -1} '
                          f'device_budget_mib={memory["device_budget_bytes"]//1048576 if memory["device_budget_bytes"] is not None else -1}',
                          flush=True)
                try:
                    resource_guard.check()
                except ResourceBudgetExceeded as exc:
                    rss_state=await recover_rss_pressure(exc)
                    if rss_state=='critical':
                        resource_emergency_stop=True
                        shutdown.set()
                        break
                    if rss_state=='hold':
                        continue
            if generation_compact_control is not None:
                # Crash-safe reconciliation of a quorum that was durably
                # signed before certificate persistence.  This performs no
                # new vote, no weight mutation and no unsigned state advance.
                if generation_compact_control.reconcile_quorum():
                    print('V97 COMPACT EPOCH recovered verified certificate from '
                          'previously signed quorum votes', flush=True)
            if generation_compact_vote_task is not None and generation_compact_vote_task.done():
                try:
                    vote= generation_compact_vote_task.result()
                    if generation_compact_control is not None:
                        generation_compact_control.receive('local',{'kind':'compact-vote','data':vote})
                        compact_vote_last_error=''
                        compact_vote_failures=0
                except (PatchError,OSError,ValueError,sqlite3.Error) as exc:
                    compact_vote_last_error=str(exc)[:500]
                    compact_vote_failures+=1
                    # An invalid or unavailable multi-GB checkpoint must not
                    # be rehashed twice a second during journal pressure HOLD.
                    delay=min(120.0, 5.0*(2**min(compact_vote_failures-1,5)))
                    generation_compact_vote_next=loop.time()+delay
                    log.warning('V97 compact committee validation deferred '
                                '(retry in %.0fs): %s',delay,exc)
                generation_compact_vote_task=None
                compact_vote_started_at=0.0
            if delta_live_enabled and generation_compact_control is not None:
                want=trainer_router.current.epoch+1
                if want>=2:
                    row=generation_compact_control.db.execute(
                        'SELECT wire FROM proposals WHERE epoch=?',(want,)).fetchone()
                    if row is not None:
                        proposal=json.loads(row[0]);key=proposal['manifest']
                        local=delta_candidate_path(delta_root,proposal)
                        full=snapshot_recv/(key+'.fmanifest')
                        # An offline/rejoining peer may have the signed v2
                        # parent CERTIFICATE but not its full parent Shards.
                        # Fetch the parent over the ordinary authenticated
                        # high-throughput checkpoint channel first. The
                        # delta voter will not sign without this parent.
                        parent_cert=generation_compact_ledger.certified_epoch(want-1)
                        if parent_cert is not None:
                            parent_hash=parent_cert['proposal']['manifest']
                            parent_view=epoch_dir/'checkpoints'/'views'/parent_hash/'checkpoint.fmanifest'
                            parent_incoming=snapshot_recv/(parent_hash+'.fmanifest')
                            if not parent_view.is_file() and not parent_incoming.is_file():
                                for slot in slots.values():
                                    nd=slot.node
                                    if nd is None or slot.disabled or not nd.verified_at:continue
                                    request_key=(slot.peer,want-1,parent_hash)
                                    if loop.time()-delta_last_requested.get(request_key,-100)<20:continue
                                    if nd.control('generation-compact-snapshot-request',
                                                epoch=want-1,manifest=parent_hash):
                                        delta_last_requested[request_key]=loop.time()
                                        print(f'KCIA DELTA PARENT FETCH epoch={want-1} peer={slot.peer}',flush=True)
                                        break
                        if not local.is_dir() and not full.is_file():
                            now=loop.time()
                            for slot in slots.values():
                                nd=slot.node
                                if (nd is None or slot.disabled or
                                        not nd.remote_supports_delta_first or
                                        nd.snapshot_link is None or
                                        not nd.snapshot_link.connected.is_set()):continue
                                peer_key=(slot.peer,want,key)
                                if now-delta_last_requested.get(peer_key,-100)<15:continue
                                if nd.control('generation-compact-delta-request',
                                    epoch=want,manifest=key):
                                    delta_last_requested[peer_key]=now
                                    print(f'KCIA DELTA WEBRTC REQUEST peer={slot.peer} '
                                          f'epoch={want}',flush=True)
                                    break
            if (generation_compact_vote_task is None and generation_compact_control is not None
                    and getattr(args,'generation_v2_trainer',False)
                    and loop.time()>=generation_compact_vote_next):
                generation_compact_vote_next=loop.time()+.5
                ready=generation_compact_control.ready_for_vote()
                if ready is not None:
                    generation_compact_vote_task=asyncio.create_task(
                        compact_vote_worker(*ready),name='kcia-compact-vote')
                    compact_vote_started_at=loop.time()
                    print(f'V97 COMPACT EPOCH local vote validation started '
                          f'epoch={ready[0]["epoch"]} (full shard and signed cut verification)',
                          flush=True)
            # Only PRIVATE, already superseded delta candidates may be GC'd.
            # Shared model blobs and certified journals remain under their
            # existing independent lease/carry proofs.
            if (delta_live_enabled and generation_compact_ledger is not None and
                    trainer_router.current.epoch>=3 and loop.time()>=delta_last_collect):
                delta_last_collect=loop.time()+300
                busy=any(sl.node and sl.node.snapshot_link and
                    sl.node.snapshot_link.session.local_data is not None and
                    not sl.node.snapshot_link.session.acked_local
                    for sl in slots.values())
                if not busy and not any(not t.done() for t in delta_send_tasks|delta_receive_tasks):
                    active=trainer_router.current
                    cert=generation_compact_ledger.certified_epoch(active.epoch)
                    if cert is not None:
                        folder=epoch_dir/'checkpoints'/'views'/cert['proposal']['manifest']
                        manifest=folder/'checkpoint.fmanifest'
                        if manifest.is_file() and not manifest.is_symlink() and not folder.is_symlink():
                            from .live_epoch_switch_v48 import verify_candidate_files
                            def verify_current():
                                from types import SimpleNamespace
                                return verify_candidate_files(
                                    SimpleNamespace(manifest=manifest,store=folder),
                                    cert['proposal'],max_state_bytes=args.max_state_gb*1024**3)
                            try:
                                if await asyncio.to_thread(verify_current):
                                    n,bytes_=delta_retention.collect(
                                        ledger=generation_compact_ledger,
                                        active_epoch=active.epoch,
                                        verified_active_checkpoint=True)
                                    if n:
                                        print(f'KCIA DELTA SAFE GC candidates={n} '
                                              f'freed_mib={bytes_//1048576}',flush=True)
                            except (PatchError,OSError,ValueError) as exc:
                                log.warning('delta candidate GC deferred: %s',exc)
            # Drain disposable snapshot objects only when no outbound manifest
            # is still being streamed. Owned outgoing store excludes all
            # certified state and received shards by construction.
            now_disk=loop.time()
            if now_disk >= next_outgoing_gc:
                next_outgoing_gc=now_disk+120.0
                busy=any(s.node and s.node.snapshot_link and
                    s.node.snapshot_link.session.local_data is not None and
                    not s.node.snapshot_link.session.acked_local
                    for s in slots.values())
                if not busy:
                    try:
                        deleted=await asyncio.to_thread(gc_snapshot_offers,outgoing_root)
                        if any(deleted):
                            print(f'KCIA V86 outgoing snapshot GC manifests={deleted[0]} '
                                  f'shards={deleted[1]}',flush=True)
                    except (PatchError,OSError,ValueError) as exc:
                        log.warning('outgoing snapshot GC deferred: %s',exc)
            working_saver.check()
            paired_saver.check()
            inbound_pipeline.check()
            if (generation_trainer_ledger if getattr(args,'generation_v2_trainer',False)
                    else generation_ledger) is not None and auto_epoch_service is None:
                auto_epoch_service=make_auto_epoch_service()
                from .epoch_multihop_v56 import MultiEpochCatchup
                auto_epoch_catchup=MultiEpochCatchup(auto_epoch_service,
                    max_hops_per_poll=1,require_prewarmed=True)
            if auto_epoch_service is not None and initial_complete:
                # Prewarm runs in a task without changing ANY active pointers.
                # Main loop alone handles short destructive publication at a
                # safe optimizer boundary (no forward/backward is running).
                if auto_epoch_prepare is not None and auto_epoch_prepare.done():
                    failed_prepare=None
                    try:auto_epoch_prepare.result()
                    except (FileNotFoundError,ConnectionError,PatchError,RuntimeError,OSError) as exc:
                        failed_prepare=str(exc)
                        log.warning('certified epoch prewarm deferred: %s',exc)
                        auto_epoch_next=loop.time()+15.0
                    # Drop the completed Task before releasing retained
                    # exception tracebacks, which can pin MPS tensors.
                    auto_epoch_prepare=None
                    if failed_prepare is not None and (
                            'poisoned shadow' in failed_prepare or
                            'carry event exceeds configured byte cap' in failed_prepare or
                            'MPS backend out of memory' in failed_prepare):
                        if not epoch_writer_frozen and not trainer_router.pending_publication:
                            from .epoch_shadow_cleanup_v15050 import discard_unpublished_shadow
                            count=discard_unpublished_shadow(
                                auto_epoch_service,auto_epoch_prepared,auto_epoch_candidate,
                                reason=failed_prepare)
                            if count:
                                print(f'KCIA EPOCH SHADOW RELEASED candidates={count} '
                                      f'reason={failed_prepare[:140]} signed_history=retained',flush=True)
                            # The shadow may have failed DURING model loading,
                            # before PreparedEpoch was registered (count=0).
                            # A completed failed async task can still pin a
                            # second model through Python GC cycles/allocator.
                            # Collect in both cases after dropping task refs.
                            def _release_shadow_mps():
                                import gc
                                gc.collect()
                                if getattr(torch.backends,'mps',None) and torch.backends.mps.is_available():
                                    torch.mps.empty_cache()
                            try:
                                await model_task(_release_shadow_mps,
                                    device=execution_device(args),model=model)
                            except RuntimeError as cleanup_exc:
                                log.warning('MPS shadow allocator cleanup deferred: %s',cleanup_exc)
                            # A corrupt/oversized carry cannot heal on a timer;
                            # never repeatedly allocate huge shadows for the
                            # unchanged certified proposal. Restart after repair.
                            if 'carry event exceeds configured byte cap' in failed_prepare:
                                auto_epoch_next=loop.time()+1800.
                                print('KCIA CERTIFIED EPOCH HOLD: an oversized signed carry '                                       'requires verified offline recovery; not retrying a '                                       'poisoned shadow every 15 seconds',flush=True)
                            else:
                                auto_epoch_next=loop.time()+120.
                # A low-memory peer must not construct a SECOND full GPU
                # model while the main optimizer is already held for OOM.
                if not single_resident_epoch and mps_capacity_hold.active and auto_epoch_prepared:
                    if auto_epoch_prepare is None and not epoch_writer_frozen and not trainer_router.pending_publication:
                        from .epoch_shadow_cleanup_v15050 import discard_unpublished_shadow
                        n=discard_unpublished_shadow(
                            auto_epoch_service,auto_epoch_prepared,auto_epoch_candidate,
                            reason='mps-capacity-hold',allow_ready=True)
                        if n:
                            print(f'KCIA EPOCH SHADOW RELEASED candidates={n} '
                                  'reason=MPS-capacity-hold signed_history=retained',flush=True)
                            def _release_hold_shadow():
                                import gc
                                gc.collect()
                                if getattr(torch.backends,'mps',None) and torch.backends.mps.is_available():
                                    torch.mps.empty_cache()
                            try:
                                await model_task(_release_hold_shadow,
                                    device=execution_device(args),model=model)
                            except RuntimeError as cleanup_exc:
                                log.warning('MPS shadow allocator cleanup deferred: %s',cleanup_exc)
                if (auto_epoch_prepare is None and auto_epoch_service.shadow_ready):
                    try:
                        await auto_epoch_catchup.poll()
                    except BaseException:
                        # If source receivers were fenced already, an uncertain
                        # pointer/transport outcome must stop the trainer.
                        if (epoch_writer_frozen or trainer_router.pending_publication
                                or trainer_router.fatal):
                            # In-place weights may be partly overwritten even
                            # if the old writer fence raised. No training on
                            # this runtime until durable clean restart.
                            raise
                        log.exception('certified epoch activation deferred')
                        auto_epoch_next=loop.time()+15.0
                if (auto_epoch_prepare is None and not auto_epoch_service.shadow_ready and
                        loop.time()>=auto_epoch_next and
                        auto_epoch_service.ledger.certified_epoch(trainer_router.current.epoch+1) is not None):
                    from .mps_prewarm_guard_v15052 import can_allocate_mps_epoch_shadow
                    if (not single_resident_epoch and
                            (not can_allocate_mps_epoch_shadow(
                                mps_capacity_hold,torch,device=execution_device(args))
                             or mps_numeric_hold.active)):
                        auto_epoch_next=loop.time()+60.
                        print('KCIA EPOCH PREWARM MEMORY DEFERRED: no safe capacity '
                              'for second model or optimizer numeric hold active; '
                              'certified Epoch and signed history retained; '
                              'existing trainer has priority',flush=True)
                    else:
                        auto_epoch_next=loop.time()+2.0
                        auto_epoch_prepare=asyncio.create_task(
                            auto_epoch_service.activate_next(prepare_only=True),
                            name='kcia-epoch-prewarm')
            # Update local queue/connection gauges even during network catch-up.
            record_telemetry('training' if initial_complete else 'waiting')
            if network_receiver_task.done(): network_receiver_task.result()
            if room_only and lobby.fatal_error is not None:
                raise PatchError('permanent room signaling rejection: '+str(lobby.fatal_error))
            now=loop.time()
            if now-last_config >= 2.0:
                update_roster();last_config=now
            await start_slots(now)
            frontier_cache=None
            for slot in slots.values():
                node=slot.node
                if node is None or slot.disabled or not node.connected.is_set():continue
                # Signed compact high-water marks allow all old holes to be
                # discovered without waiting for 60+ inventory pages to cycle.
                paused=bool(getattr(args,'swarm_pause_file',None) and
                            Path(args.swarm_pause_file).exists())
                if (now>=node.next_frontier_at and node.verified_at>0 and
                        node.remote_supports_frontier):
                    if frontier_cache is None:
                        frontier_cache=journal.frontiers()
                    page,next_cursor=frontier_advertisement_page(
                        frontier_cache,node.frontier_advertisement_cursor)
                    if page and node.control('frontier',heads=page):
                        node.frontier_advertisement_cursor=next_cursor
                        # At 4096 origins, 48/page and 0.3s/page advertise
                        # the full vector clock in ~26 seconds per neighbor.
                        node.next_frontier_at=now+(
                            .15 if paused else frontier_advertisement_delay(
                                living_count(),catchup=not node.ready))
                    elif not page:
                        node.next_frontier_at=now+2.5
                    else:
                        node.next_frontier_at=now+0.2
                if now >= node.next_inventory_at and now-node.last_inventory>=(
                    min(args.inventory_interval,0.25) if (
                        getattr(args,'swarm_pause_file',None) and
                        Path(args.swarm_pause_file).exists()) else args.inventory_interval):
                    ids,done,next_rowid=journal.inventory_after(node.inventory_cursor,INVENTORY_PAGE)
                    if node.control('inventory',events=ids,done=done):
                        node.inventory_cursor=next_rowid
                        node.last_inventory=now
                        if done:
                            node.inventory_cursor=0
                            node.next_inventory_at=now+(
                                min(args.inventory_cycle,.3) if (
                                    getattr(args,'swarm_pause_file',None) and
                                    Path(args.swarm_pause_file).exists()) else
                                inventory_cycle_delay(args.inventory_cycle,living_count(),
                                    peer_synced=node.ready,
                                    has_frontier=node.remote_supports_frontier))
            # Background network_receiver_loop runs even DURING model steps.
            # No receive-side barrier or forced early local seal.
            if epoch_paxos is not None:
                # This probe checks the full production signed control path,
                # including reconnect and durable Paxos promises. It does NOT
                # apply v2 weights or reinterpret v1 updates as v2.
                pause_path=(Path(args.swarm_pause_file) if
                    getattr(args,'swarm_pause_file',None) else None)
                paused=bool(pause_path and pause_path.exists())
                # A pre-join bootstrap barrier is NOT an epoch commit request.
                # The post-training quiesce sentinel is a separate, explicit
                # phase even though it shares the training-pause mechanism.
                epoch_quiesce=False
                if paused and not epoch_probe_started:
                    try:
                        epoch_quiesce=pause_path.read_text(
                            encoding='utf-8').startswith('stop optimization;')
                    except OSError:
                        # The simulator may remove the bootstrap flag between
                        # exists() and read_text(). That is normal, not fatal.
                        pass
                if epoch_quiesce and not epoch_probe_started and initial_complete:
                    epoch_probe_started=True
                    if epoch_paxos.committee[0]==args.peer_id and not epoch_paxos.committed:
                        epoch_paxos.propose(epoch_probe_value,view=0)
                # Self-delivery is mandatory for leader's durable promise/accept.
                for _ in range(32):
                    if not epoch_paxos.outbox:break
                    packet=epoch_paxos.outbox.pop(0)
                    epoch_paxos.receive(packet)
                # Re-transmit immutable, individually signed envelopes over
                # actual WebRTC P2P DataChannels. At most two per link/tick;
                # relays never forge a sender's signature or deliver unchecked
                # model bytes. Every packet is persisted in WAL before relay.
                if now-epoch_last_tx>=0.12:
                    packets=epoch_paxos.messages()
                    for slot in slots.values():
                        node=slot.node
                        if (slot.disabled or node is None or not node.connected.is_set() or
                            node.verified_at==0 or not packets):continue
                        cursor=epoch_peer_cursors.get(slot.peer,0)
                        for _ in range(min(2,len(packets))):
                            packet=packets[cursor%len(packets)]
                            if not node.control('epoch-v2-wire',payload=packet):break
                            cursor+=1
                        epoch_peer_cursors[slot.peer]=cursor
                    epoch_last_tx=now
                if epoch_paxos.committed and not epoch_probe_reported:
                    epoch_probe_reported=True
                    print(f'EPOCH V2 CERTIFIED peer={args.peer_id} '
                          f'digest={epoch_paxos.committed["digest"][:16]} '
                          f'quorum={epoch_paxos.majority} '
                          f'ballot={epoch_paxos.committed["ballot"]}',flush=True)

            if generation_bridge is not None:
                try:
                    generation_bridge.tick(((p,s.node) for p,s in slots.items()
                           if not s.disabled and s.node is not None),now=now)
                except (PatchError,ValueError,OSError) as ex:
                    # A malformed/missing generation packet must never stop
                    # the existing signed v1 learning and gossip loop.
                    log.warning('generation gossip deferred: %s',ex)
            for finished in tuple(delta_send_tasks | delta_receive_tasks):
                if finished.done():
                    try:finished.result()
                    except (PatchError,OSError,ValueError,RuntimeError) as exc:
                        log.warning('delta-first authenticated transfer deferred: %s',exc)
                    delta_send_tasks.discard(finished)
                    delta_receive_tasks.discard(finished)
            if generation_gc_task is not None and generation_gc_task.done():
                try:
                    removed=generation_gc_task.result()
                    if removed:print(f'VERIFIED EPOCH GC completed={removed}',flush=True)
                except (PatchError,OSError,sqlite3.Error) as ex:
                    log.warning('verified epoch GC deferred: %s',ex)
                generation_gc_task=None
            if (generation_gc_runtime is not None and now >= generation_gc_next
                    and generation_gc_task is None):
                generation_gc_next=now+30.0
                # Constant-cost index lookup when no verified transition is
                # installed: normal learning never needs an archive scan.
                if generation_gc_runtime.db.execute(
                    "SELECT 1 FROM handoffs WHERE state='installed' LIMIT 1").fetchone():
                    generation_gc_task=asyncio.create_task(
                        asyncio.to_thread(generation_gc_background),
                        name='kcia-verified-epoch-gc')
            # Every durably verified participant is an equal snapshot source:
            # the first peer has no special authority after genesis. Broadcast
            # a signed availability transition immediately, so if the original
            # peer leaves just after handing off state, other joiners can use
            # its successor without waiting for a periodic heartbeat.
            source_ready=can_supply_snapshot(room_only=room_only,bootstrap=bootstrap)
            for slot in slots.values():
                node=slot.node
                if node is not None and node.can_serve_snapshot != source_ready:
                    node.can_serve_snapshot=source_ready
                    if source_ready and node.connected.is_set():
                        node.control('heartbeat',serves_snapshot=True)
            # Any verified holder can answer an authenticated snapshot request.
            await service_snapshot_requests(
                slots, source_allowed=source_ready,
                send_snapshot=send_full_snapshot,now=now)
            # Pull completed, authenticated shard snapshots from the separate
            # kcia-state DataChannel without buffering model tensors in RAM.
            for slot in slots.values():
                link=slot.node.snapshot_link if slot.node is not None else None
                if link is None:continue
                if link.error is not None:
                    # Fail the peer link and reconnect rather than silently
                    # waiting forever after an exception in an aiortc callback.
                    if slot.node is not None and not slot.node.protocol_failure.is_set():
                        slot.node.last_error=ConnectionError(
                            f'snapshot channel error: {type(link.error).__name__}: {link.error}')
                        slot.node.protocol_failure.set()
                        print(f'SNAPSHOT ERROR peer={slot.peer}: '
                              f'{type(link.error).__name__}: {link.error}; reconnecting',flush=True)
                    continue
                while not link.completed.empty():
                    just_received=link.completed.get_nowait()
                    if delta_live_enabled:
                        from .epoch_delta_carrier_v15048 import carrier_identity
                        from .shards import read_manifest
                        def identify_carrier(path):
                            return carrier_identity(read_manifest(path,
                                max_state_bytes=args.max_state_gb*1024**3))
                        candidate_info=await await_worker_boundary(asyncio.create_task(
                            asyncio.to_thread(identify_carrier,just_received)))
                        if candidate_info is not None:
                            if generation_compact_ledger is None or generation_compact_control is None:
                                raise PatchError('delta carrier without pinned quorum ledger')
                            epoch,manifest_hash=candidate_info
                            # NO model publication here. Candidate remains
                            # untrusted until the pinned compact ledger and
                            # certified parent independently validate it.
                            if len([t for t in delta_receive_tasks if not t.done()])>=2:
                                continue
                            async def accept_delta_file(path,ep,digest):
                                from .epoch_delta_carrier_v15048 import import_candidate_carrier
                                # Imports ShardSession-verified bytes into a
                                # private candidate folder, not the model store.
                                proposal=None
                                cert=generation_compact_ledger.certified_epoch(ep)
                                if cert:proposal=cert['proposal']
                                else:
                                    row=generation_compact_control.db.execute(
                                        'SELECT wire FROM proposals WHERE epoch=?',(ep,)).fetchone()
                                    if row is not None:proposal=json.loads(row[0])
                                if proposal is None or proposal['manifest']!=digest:
                                    raise PatchError('unrecognized remote delta proposal')
                                target=delta_candidate_path(delta_root,proposal)
                                if target.is_dir():return
                                await await_worker_boundary(asyncio.create_task(asyncio.to_thread(
                                    import_candidate_carrier,path,snapshot_store,target,
                                    max_total_bytes=args.max_state_gb*1024**3)))
                                # Ledger is thread-affine; open a separate
                                # read/verify connection in the disk worker.
                                def verify_received():
                                    from .epoch_certificate_v46 import CompactEpochLedger
                                    ledger=CompactEpochLedger(
                                        Path(str(args.journal)+'.generation-compact.sqlite3'),
                                        room=args.room_id,peer=args.peer_id,
                                        committee=generation_committee,signer=signer,
                                        trusted=trusted,genesis=root_genesis)
                                    try:
                                        return verify_received_candidate(ledger,proposal,target,
                                            views_root=epoch_dir/'checkpoints'/'views',
                                            incoming=snapshot_recv,snapshot_store=snapshot_store)
                                    finally:ledger.close()
                                try:await await_worker_boundary(asyncio.create_task(asyncio.to_thread(verify_received)))
                                except PatchError as exc:
                                    # Candidate is kept but never voted on.
                                    # Parent availability may change; retry on
                                    # the signed anti-entropy request timer.
                                    log.warning('received delta requires certified parent: %s',exc)
                                print(f'KCIA DELTA WEBRTC RECEIVED epoch={ep} '
                                      f'manifest={digest[:16]}',flush=True)
                            task=asyncio.create_task(accept_delta_file(
                                just_received,epoch,manifest_hash),name='kcia-delta-webrtc-receive')
                            delta_receive_tasks.add(task)
                            continue
                    received_snapshots[slot.peer]=just_received
                    # Hash verified manifests incrementally, independent of model size.
                    with received_snapshots[slot.peer].open('rb') as manifest_stream:
                        received_hashes[slot.peer]=hashlib.file_digest(
                            manifest_stream,'sha256').hexdigest()
                    print(f'SNAPSHOT DOWNLOADED peer={slot.peer}',flush=True)
            # Snapshot installation and asynchronous applied updates are
            # mutually exclusive. Signed suffix events are replayed once.
            if bootstrap.fresh_join and not bootstrap.snapshot_installed and local_steps:
                if not await seal_if_needed():
                    break
            async with inbound_commit_lock:
                check_live_mutations()
                await maybe_install_snapshot()
            # Request/re-request until a verified *full* state is installed.
            # An authenticated DataChannel can outlive Mummy signaling. A
            # cold joiner must still request state over that live channel.
            has_snapshot_source=any(not s.disabled and s.node is not None and
                s.node.connected.is_set() and s.node.verified_at>0
                for s in slots.values())
            from .join_guard import should_request_snapshot
            if should_request_snapshot(
                    fresh_join=bootstrap.fresh_join,
                    snapshot_installed=bootstrap.snapshot_installed,
                    signaling_has_members=bool(lobby is not None and lobby.online and lobby.members),
                    authenticated_transport=has_snapshot_source):
                # One source per joining peer, rather than simultaneously
                # exporting a multi-GB checkpoint from all eight neighbors.
                # Signed source readiness propagates outward along the overlay
                # after each successful bootstrap.
                previous=snapshot_pool.current
                selected=snapshot_pool.select(slots,args.peer_id,now)
                if selected is not None and selected.peer != previous:
                    print(f'SNAPSHOT SOURCE HANDOFF: {previous or "none"} -> '
                          f'{selected.peer} (authenticated, verified holder)',flush=True)
                # One verified source at a time. Abandoned peers cannot block
                # later joiners merely because they once founded the room.
                for slot in ([selected] if selected is not None else []):
                    node=slot.node
                    if node.snapshot_link is None or not node.snapshot_link.connected.is_set():
                        if now-node.connected_since > 25 and not node.protocol_failure.is_set():
                            node.last_error=TimeoutError('full-model DataChannel never opened')
                            node.protocol_failure.set()
                            snapshot_pool.failed(slot.peer,now)
                            print(f'SNAPSHOT ERROR peer={slot.peer}: state channel unavailable; '
                                  f'rotating to another verified holder',flush=True)
                        continue
                    link=node.snapshot_link
                    # A COMPLETED verified transfer may still await old signed
                    # journal events. Do not reset/download the same full model
                    # every 30s while its vector-clock boundary catches up.
                    downloaded=received_snapshots.get(slot.peer)
                    signed_tip=snapshot_tips.get(slot.peer)
                    if (link.session.remote_complete and downloaded is not None and
                        signed_tip is not None and
                        received_hashes.get(slot.peer)==signed_tip[0]):
                        continue
                    # Manifest and every shard are already verified. Retrying
                    # the full snapshot would waste WAN bandwidth and may
                    # invalidate a perfectly good download. Ask only for the
                    # exact signed vector-clock boundary (same-genesis only).
                    if (link.session.remote_complete and downloaded is not None
                            and signed_tip is None):
                        digest=received_hashes.get(slot.peer)
                        if (digest and not node.bridge_only and
                                node.remote_genesis==genesis):
                            if (node.snapshot_tip_request_first_at and
                                    now-node.snapshot_tip_request_first_at>30.0):
                                # The original source may have reconnected and
                                # forgotten the previously offered cut. Reuse
                                # verified content-addressed shards while
                                # obtaining a NEW authenticated manifest+tip.
                                if link.reset_receiver():
                                    retry=secrets.token_hex(8)
                                    if node.control('snapshot-request',request_id=retry):
                                        node.snapshot_request_id=retry
                                        node.snapshot_requested_at=now
                                        node.snapshot_tip_request_at=now
                                        node.snapshot_tip_request_first_at=now
                                        node.snapshot_remote_stage=''
                                        print(f'SNAPSHOT BOUNDARY RECOVERY peer={slot.peer}: '
                                              'source did not replay its signed cut; '
                                              'requesting fresh verified offer',flush=True)
                                continue
                            if now-node.snapshot_tip_request_at>=5.0:
                                if node.control('snapshot-boundary-request',manifest_sha256=digest):
                                    node.snapshot_tip_request_at=now
                                    if not node.snapshot_tip_request_first_at:
                                        node.snapshot_tip_request_first_at=now
                                    print(f'SNAPSHOT BOUNDARY REQUEST peer={slot.peer} '
                                          f'manifest={digest[:16]}',flush=True)
                        continue
                    busy=link.session.remote_meta is not None and not link.session.remote_complete
                    # This applies to both a stalled manifest and a partially
                    # downloaded shard. Disconnect the broken transport; the
                    # next peer link will reuse already verified disk shards.
                    if node.snapshot_requested_at and not link.session.remote_complete and link.stalled(60.0):
                        node.last_error=TimeoutError(
                            'full-model snapshot transfer had no progress for 60s')
                        node.protocol_failure.set()
                        snapshot_pool.failed(slot.peer,now)
                        print(f'SNAPSHOT STALLED peer={slot.peer}: '
                              f'stage={"shards" if busy else "manifest"} '
                              f'missing={len(link.session.outstanding)}; '
                              f'rotating to another verified holder',flush=True)
                        continue
                    if node.snapshot_remote_stage=='source-not-ready':
                        snapshot_pool.failed(slot.peer,now)
                        print(f'SNAPSHOT SOURCE UNAVAILABLE peer={slot.peer}: '
                              'rotating to another verified holder',flush=True)
                        continue
                    # Retransmit requests if the sender has not acknowledged
                    # them. A 30-second blind retry hid dropped requests.
                    # Acknowledged exporting requests wait longer, but continue
                    # displaying the source stage to distinguish slow export.
                    acked = node.snapshot_remote_stage in ('accepted','exporting',
                                                           'waiting-state-channel','offered')
                    interval = 20.0 if acked else 5.0
                    if not busy and now-node.snapshot_requested_at>=interval:
                        if link.session.remote_complete:
                            link.reset_receiver()
                        if not node.snapshot_request_id:
                            node.snapshot_request_id=secrets.token_hex(8)
                        if node.control('snapshot-request',request_id=node.snapshot_request_id):
                            node.snapshot_requested_at=now
                            print(f'SNAPSHOT REQUEST peer={slot.peer} '
                                  f'id={node.snapshot_request_id} '
                                  f'source_stage={node.snapshot_remote_stage or "no-ack"}',flush=True)
            # Independent compact frontier reconciliation: detect gaps below
            # a peer's advertised highest sequence, not only missing entries
            # seen on an eventually completed inventory page.
            for slot in slots.values():
                node=slot.node
                if node is not None and node.connected.is_set() and not slot.disabled:
                    if now >= node.next_frontier_scan_at:
                        node.reconcile_frontiers(journal, budget=FRONTIER_WINDOW)
                        node.next_frontier_scan_at=now+0.15
            # Repeated, bounded requests recover from lost backpressured need
            # frames and DataChannel reconnects. Missing items remain pending
            # until their SHA-256 verified signed event has been ingested.
            for slot in slots.values():
                node=slot.node
                if node is not None:
                    node.retry_missing(now)
            if controller is not None:
                # Only mutate safe runtime pacing. Patch rank/layout never change.
                args.local_steps=max(min_publish,args.diloco_inner_steps,
                                     min(getattr(args,'max_sync_steps',64),controller.tune(timeout=args.peer_timeout).local_steps))
            await maybe_checkpoint()
            # Remote-only / carry-only rooms would not hit the local-seal
            # snapshot counter. Persist a dual-lane checkpoint periodically.
            await maybe_materialize_resume_periodically()
            # Explicit EVAL request: snapshot the CURRENT effective, converged-local
            # weights at a safe step boundary. A snapshot is data-only; external
            # Python source is never imported from another peer. Keep WebRTC up.
            eval_request=getattr(args,'eval_snapshot_request_file',None)
            if eval_request is not None and Path(eval_request).exists():
                request=Path(eval_request)
                status_path=request.with_suffix('.status.json')
                def write_snapshot_status(state, **data):
                    payload={'state':state,'checkpoint':str(args.shard_state_manifest or ''),
                             'timestamp':time.time(),**data}
                    tmp=status_path.with_name(status_path.name+'.tmp')
                    with tmp.open('w',encoding='utf8') as stream:
                        json.dump(payload,stream,ensure_ascii=False)
                        stream.flush();os.fsync(stream.fileno())
                    os.replace(tmp,status_path)
                # The marker is consumed only after the export is tracked.
                # Capture failures independently from network worker health.
                try:
                    write_snapshot_status('saving')
                    request.unlink(missing_ok=True)
                    if not (args.shard_state_manifest and args.shard_store):
                        raise PatchError('no sharded checkpoint output configured')
                    if not await seal_if_needed():
                        raise PatchError("Eval snapshot deferred: local signed seal incomplete")
                    nonlocal_optimizer[0]=optimizer
                    from .shards import export_state_sharded
                    from .optional_checkpoint_guard_v15052 import try_optional_sharded_export
                    print('EVAL SNAPSHOT START:',args.shard_state_manifest,flush=True)
                    async with inbound_commit_lock:
                        check_live_mutations()
                        saved,_save_status=await try_optional_sharded_export(
                            model=model,adapter=adapter,store=args.shard_store,
                            manifest=args.shard_state_manifest,worker=model_task,
                            device=execution_device(args),exporter=export_state_sharded,
                            max_state_bytes=args.max_state_gb*1024**3,
                            reserve_mib=getattr(args,'min_free_disk_mib',512),
                            model_id=adapter.model_id,revision=adapter.revision,
                            peer_id=args.peer_id,seq=journal.count(),
                            shard_bytes=args.shard_mb*1024**2)
                    if saved is None:
                        raise DiskPressureError('EVAL snapshot deferred: insufficient '
                                                'disk for full model; signed training continues')
                    # A successful write() is not sufficient for EVAL. Check
                    # the manifest and every immutable object before marking
                    # the snapshot complete. Never certify partial/stale data.
                    from .shards import read_manifest, verify_shards
                    def verify_eval_export():
                        manifest=read_manifest(args.shard_state_manifest,
                            max_state_bytes=args.max_state_gb*1024**3)
                        if ((manifest['model_id'],manifest['revision'],manifest['seq']) !=
                            (adapter.model_id,adapter.revision,saved['seq'])):
                            raise PatchError('EVAL export identity changed')
                        verify_shards(manifest,args.shard_store)
                    await asyncio.to_thread(verify_eval_export)
                    write_snapshot_status('complete',bytes=saved['total_tensor_bytes'],
                                          seq=saved['seq'])
                    print('EVAL SNAPSHOT COMPLETE:',args.shard_state_manifest,flush=True)
                except Exception as exc:
                    # A full disk can prevent the error-status write too;
                    # never crash P2P relay just because EVAL export failed.
                    try:
                        write_snapshot_status('error',error=str(exc)[:1500],
                                              error_type=type(exc).__name__)
                    except OSError:
                        pass
                    print(f'EVAL SNAPSHOT ERROR: {type(exc).__name__}: {exc}',flush=True)
            optimizer=nonlocal_optimizer[0]
            # Wait briefly for catch-up when a known peer is reachable; do NOT
            # wait forever for offline peers (permanent departures).
            catchup=any(s.node and s.node.connected.is_set() and not s.node.ready
                        and time.monotonic()-s.node.connected_since < args.sync_timeout
                        for s in slots.values() if not s.disabled)
            if room_only:
                if lobby.online and not signaling_seen:
                    with journal.db:
                        journal.db.execute(
                            "INSERT OR REPLACE INTO meta(name,value) VALUES('room_confirmed','1')")
                    signaling_seen=True
                live_neighbors = {
                    peer: bool(s.node is not None and not s.disabled and
                               s.node.connected.is_set() and s.node.ready)
                    for peer,s in slots.items() if not s.disabled
                }
                decision = initial_join_decision(
                    initial_complete=initial_complete,
                    lobby_online=lobby.online, lobby_members=set(lobby.members),
                    neighbors=live_neighbors,
                    durable_history=journal.count()>0 or restored_steps>0,
                    signaling_seen=signaling_seen)
                # Crash recovery is NOT a cold join.  A previously verified
                # member reconstructs its committed base by replaying its
                # durable journal (and its local unfinished adapter checkpoint)
                # before entering this loop.  Waiting for *all* neighbors to
                # announce inventory-ready while they keep producing events
                # can deadlock a restarted member of an active swarm.
                # Its missing remote events are reconciled by anti-entropy;
                # the final swarm barrier checks identical inventories and
                # effective weights separately.
                from .join_guard import established_member_decision
                recovered_decision=established_member_decision(
                    persisted_ready=persisted_ready,
                    fresh_join=bootstrap.fresh_join,
                    lobby_online=lobby.online,
                    signaling_seen=signaling_seen)
                if recovered_decision is not None:
                    decision=recovered_decision
                # Preserve the existing emergency-mode guarantee: a known,
                # locally verified peer can keep training without Mummy.
                elif bootstrap.snapshot_installed and not bootstrap.fresh_join and not lobby.online:
                    from .join_guard import JoinDecision
                    decision=JoinDecision(True,'verified-model-emergency-offline')
                # One-time empty-room genesis initialization MUST happen before
                # evaluating the snapshot wait guard. Persist first so an
                # immediate crash/restart does not turn the founder into a
                # newcomer. This is a one-way transition for this process.
                became_founder=bootstrap.confirm_genesis_founder(
                    decision=decision, lobby_online=lobby.online,
                    lobby_members=set(lobby.members),
                    first_roster_was_empty=(lobby.first_roster_was_empty is True and not lobby.room_existing))
                if became_founder:
                    # A peer may have joined after our first authoritative
                    # group-members=[] but before the trainer's first loop.
                    # This is the verified genesis source, not a permanent admin.
                    from .join_guard import JoinDecision
                    decision=JoinDecision(True,'room-founder-from-first-roster')
                    with journal.db:
                        journal.db.execute(
                            "INSERT OR REPLACE INTO meta(name,value) VALUES('initial_ready','1')")
                        # Founder provenance is LOCAL only; it is not a
                        # permission token and cannot change signed history.
                        journal.db.execute(
                            "INSERT OR REPLACE INTO meta(name,value) VALUES('genesis_founder_v15043','1')")
                    print('ROOM GENESIS READY (no permanent admin): baseline is verified; '
                          'new arrivals will download OUR verified snapshot',flush=True)
                if bootstrap.fresh_join and not bootstrap.snapshot_installed:
                    from .join_guard import JoinDecision
                    if lobby.online and lobby.room_existing and not lobby.members:
                        decision=JoinDecision(False,
                            'room-has-persisted-metadata-but-no-verified-model-source; '
                            'wait for a former participant to return')
                    if lobby.first_roster_was_empty is False and not lobby.members:
                        # The only model sources went offline before we got a
                        # verified snapshot. An empty CURRENT roster does not
                        # make this new participant the genesis owner.
                        decision=JoinDecision(False,
                            'waiting-for-original-model-source: prior peers disconnected; '
                            'do not restart from genesis')
                    elif lobby.members:
                        decision=JoinDecision(False,'waiting-for-verified-full-model-snapshot')
                if decision.can_train and lobby.online and not initial_complete:
                    initial_complete=True
                    if not bootstrap.fresh_join or not lobby.members or bootstrap.snapshot_installed:
                        with journal.db:
                            journal.db.execute(
                                "INSERT OR REPLACE INTO meta(name,value) VALUES('initial_ready','1')")
                    marker=('REJOIN READY' if persisted_ready else 'JOIN READY')
                    print(f'{marker}: {decision.reason}; synced_events={journal.count()} '
                          f'living={living_count()} active={active_count()} '
                          f'peer={args.peer_id}',flush=True)
                if not decision.can_train:
                    if now-last_join_report>3.0:
                        failures={peer:{'error':str(slot.node.last_error)[:120] if slot.node.last_error is not None else '',
                                        'phase':slot.node.phase,'role':slot.node.role,
                                        'ice':slot.node.ice_state,'rtc':slot.node.rtc_state,
                                        'since_s':round(now-slot.started_at,1)}
                                  for peer,slot in slots.items()
                                  if slot.node is not None}
                        # Make a stuck snapshot transfer actionable without
                        # printing private keys, room credentials or weights.
                        transfers={}
                        if bootstrap.fresh_join:
                            for peer,slot in slots.items():
                                node=slot.node
                                link=node.snapshot_link if node else None
                                if link is None: continue
                                transfers[peer]={
                                    'state_channel':link.connected.is_set(),
                                    'tip_received':peer in snapshot_tips,
                                    'bridge_only':node.bridge_only,
                                    'remote_genesis':(node.remote_genesis or '')[:16],
                                    'generation_certified_epoch':(
                                        (generation_trainer_ledger if getattr(args,'generation_v2_trainer',False)
                                         else generation_ledger).latest()['proposal']['epoch']
                                        if (generation_trainer_ledger if getattr(args,'generation_v2_trainer',False)
                                            else generation_ledger) is not None and
                                        (generation_trainer_ledger if getattr(args,'generation_v2_trainer',False)
                                            else generation_ledger).latest() is not None else 0),
                                    'manifest_received':link.session.remote_meta is not None,
                                    'snapshot_downloaded':peer in received_snapshots,
                                    'requested':node.snapshot_requested_at>0,
                                    'source_stage':node.snapshot_remote_stage or 'no-ack',
                                    'request_age_s':round(max(0,now-node.snapshot_requested_at),1) if node.snapshot_requested_at else None,
                                    'missing_shards':len(link.session.outstanding),
                                    'error':str(link.error)[:160] if link.error else ''}
                        print(f'JOIN WAIT: {decision.reason}; '
                              f'lobby_online={lobby.online} '
                              f'living={living_count()} active={active_count()} '
                              f'journal_events={journal.count()} '
                              f'neighbors={len(live_neighbors)} '
                              f'peer_errors={failures} '
                              f'snapshot_progress={transfers}',flush=True)
                        last_join_report=now
                    record_telemetry('waiting')
                    await asyncio.sleep(.1)
                    continue
            # Swarm E2E barrier: seal in-flight local updates once, but keep
            # signed WebRTC heartbeats, gossip, snapshot service and inventory
            # reconciliation running. This is NOT a change to normal training.
            pause_file=getattr(args,'swarm_pause_file',None)
            if pause_file is not None and Path(pause_file).exists():
                if local_steps:
                    if not await seal_if_needed():
                        break
                    nonlocal_optimizer[0]=optimizer
                if now-last_swarm_report>=5.0:
                    pending_total=sum(len(s.node.pending) for s in slots.values() if s.node)
                    congested=sum(s.node.backpressure_drops for s in slots.values() if s.node)
                    queued=sum(s.node.outgoing.qsize() for s in slots.values() if s.node)
                    demands=sum(len(s.node.requested_events) for s in slots.values() if s.node)
                    responses=sum(s.node.request_responses_sent for s in slots.values() if s.node)
                    frontiers=sum(s.node.frontier_scanned for s in slots.values() if s.node)
                    needs=sum(s.node.need_received for s in slots.values() if s.node)
                    print(f'SWARM CATCHUP peer={args.peer_id} events={journal.count()} '
                          f'pending={pending_total} queued={queued} demand={demands} '
                          f'demand_sent={responses} need_rx={needs} frontier_scanned={frontiers} '
                          f'backpressure_drops={congested} active={active_count()} '
                          f'gossip_deferred={sum(s.node.gossip_deferred_pushes for s in slots.values() if s.node)} '
                          f'gossip_waiters={gossip_budget.waiters}',flush=True)
                    last_swarm_report=now
                # The swarm convergence phase is NOT a passive wait: increase
                # opportunity to process incoming signed updates and inventory.
                record_telemetry('swarm-paused')
                await asyncio.sleep(.02)
                continue
            # Bound generated load only in the explicit swarm test. The
            # production train-live path has no cap by default.
            swarm_cap=getattr(args,'swarm_max_events',0)
            if swarm_cap > 0 and emitted >= swarm_cap:
                if local_steps:
                    if not await seal_if_needed():
                        break
                    nonlocal_optimizer[0]=optimizer
                record_telemetry('swarm-paused')
                await asyncio.sleep(.02)
                continue
            # Bounded-staleness pacing (SSP) over real WebRTC gossip:
            # wait until round `emitted - max_staleness + 1` commits from signed peer events.
            max_staleness = int(getattr(args, 'max_staleness', 1) or 0)
            staleness_timeout = float(getattr(args, 'staleness_timeout', 30.0) or 30.0)
            if (local_steps == 0 and getattr(engine, 'outer_enabled', False)
                    and engine.outer_peers > 1 and max_staleness > 0
                    and emitted - engine.committed_round >= max_staleness):
                if staleness_wait_since == 0.0:
                    staleness_wait_since = now
                if now - staleness_wait_since < staleness_timeout:
                    record_telemetry('waiting')
                    await asyncio.sleep(.02)
                    continue
            else:
                staleness_wait_since = 0.0
            if now-first_boot<args.boot_grace or catchup:
                record_telemetry('waiting')
                await asyncio.sleep(.03)
                continue
            # Snapshot/housekeeping may have sealed a local block during this
            # iteration. Never run another step after reaching the event cap.
            if args.rounds and emitted >= args.rounds:
                break
            # V89: on automatic certified rooms, reserve 20% of the journal
            # quota for incoming signed updates and the real quorum rollover.
            # Continue network/certificate progress but stop creating local
            # deltas. Never delete or silently re-anchor an uncertified room.
            if auto_committee is not None and journal.max_bytes:
                from .journal_pressure_v87 import should_pause_local_training_for_epoch
                if should_pause_local_training_for_epoch(journal.total_bytes(), journal.max_bytes):
                    if local_steps:
                        if not await seal_if_needed():
                            break
                        nonlocal_optimizer[0]=optimizer
                    await maybe_propose_compact_epoch()
                    await maybe_materialize_resume_periodically(pressure_hold=True)
                    if loop.time()-last_epoch_pressure_report>=10.0:
                        last_epoch_pressure_report=loop.time()
                        if generation_committee is not None:
                            required=len(generation_committee)//2+1
                            state=(f'waiting for verified epoch export and '
                                   f'{required}/{len(generation_committee)} pinned signatures')
                        else:
                            state='discovering authenticated peers before immutable 1..3 member bootstrap' 
                        stage = compact_retry.status(loop.time())
                        if compact_export_task is not None and not compact_export_task.done():
                            stage = 'checkpoint-export-task-running'
                        elif generation_compact_control is None:
                            stage = 'committee-bridge-not-initialized'
                        else:
                            progress = generation_compact_control.vote_progress(
                                trainer_router.current.epoch+1)
                            stage = progress['stage']
                            counts = (f' votes={progress.get("votes",0)}/'
                                      f'{progress.get("required",0)} '
                                      f'pages={progress.get("pages",0)}/'
                                      f'{progress.get("required_pages",0)} '
                                      f'export_receipt={progress.get("receipt",False)}')
                            stage += counts
                            if generation_compact_vote_task is not None and not generation_compact_vote_task.done():
                                elapsed=max(0,loop.time()-compact_vote_started_at)
                                stage += f'; local-vote-worker-running={elapsed:.0f}s'
                            if compact_vote_last_error:
                                stage += (f'; local-vote-retry-in='
                                          f'{max(0.,generation_compact_vote_next-loop.time()):.0f}s'
                                          f'; last_vote_error={compact_vote_last_error}')
                            if progress['stage']=='certified-awaiting-activation':
                                stage += (f'; shadow_ready={bool(auto_epoch_service and auto_epoch_service.shadow_ready)}'
                                          f'; prepare_running={bool(auto_epoch_prepare and not auto_epoch_prepare.done())}')
                        print(f'V97 EPOCH PRESSURE HOLD: signed log '
                              f'{journal.total_bytes()/max(1,journal.max_bytes):.1%} full; '
                              f'{state}; stage={stage}; no signed history was dropped. '
                              f'Run python kcia.py journal-status --journal {shlex.quote(str(args.journal))}',
                              flush=True)
                    record_telemetry('journal-pressure')
                    await asyncio.sleep(.1)
                    continue
            # Optional WAN pilot policy: keep large snapshot and signed patch
            # traffic from competing with simultaneous new local updates.
            # Network receiving, verified snapshot serving and epoch housekeeping
            # all ran above this branch. This only defers NEW optimizer steps.
            if os.environ.get('KCIA_SNAPSHOT_PRIORITY','0') == '1':
                # A completed shard transfer is acknowledged by the receiver.
                # Only that authenticated ACK releases the cross-reconnect
                # freeze; losing the SCTP channel must NOT change the offer.
                for peer, started in list(snapshot_pilot_holds.items()):
                    ps=slots.get(peer)
                    if (ps is not None and ps.node is not None and
                            ps.node.snapshot_link is not None and
                            ps.node.snapshot_link.session.acked_local):
                        del snapshot_pilot_holds[peer]
                        print(f'SNAPSHOT PRIORITY RELEASE peer={peer} '
                              'receiver acknowledged full snapshot',flush=True)
                    elif now-started>=900.0:
                        del snapshot_pilot_holds[peer]
                        print(f'SNAPSHOT PRIORITY EXPIRED peer={peer} '
                              '15-minute pilot freeze limit; local training resumes',flush=True)
                serving=[s for s in slots.values()
                         if (not s.disabled and s.node is not None and
                             s.node.snapshot_link is not None and
                             s.node.snapshot_link.bulk_transfer_active)]
                if serving or snapshot_pilot_holds:
                    if local_steps:
                        if not await seal_if_needed():
                            break
                        nonlocal_optimizer[0]=optimizer
                    if now-last_snapshot_priority_report>=10.0:
                        print(f'SNAPSHOT PRIORITY HOLD peer={args.peer_id} '
                              f'active_transfers={len(serving)} '
                              f'pending_reconnects={len(snapshot_pilot_holds)} '
                              f'journal_events={journal.count()} '
                              'optimizer steps temporarily paused',flush=True)
                        last_snapshot_priority_report=now
                    record_telemetry('snapshot-sync')
                    await asyncio.sleep(.05)
                    continue
            if loop.time()-last_free_disk_check>=3.0:
                last_free_disk_check=loop.time()
                if _storage_budget.pressure()['shortfall_bytes']:
                    recovery=await _storage_budget.recover()
                    if recovery.get('status') not in ('cooldown','healthy'):
                        print('KCIA STORAGE BUDGET GC: '+str(recovery)[:800],flush=True)
                try:
                    require_space(journal.path, reserve_mib=getattr(args,'min_free_disk_mib',1024),
                                  action='next optimizer training step')
                except DiskPressureError as exc:
                    # Recover only old, unreferenced GUI shards while all v150.57
                    # checkpoint publishers cooperate under the object barrier.
                    result=await _storage_budget.recover(force=True)
                    if result.get('status') not in ('cooldown','healthy'):
                        print('KCIA ONLINE STORAGE GC: '+str(result)[:800],flush=True)
                    try:
                        require_space(journal.path,
                                      reserve_mib=getattr(args,'min_free_disk_mib',1024),
                                      action='optimizer step after online GC')
                    except DiskPressureError:
                        pass
                    else:
                        disk_pressure_active=False
                        print('KCIA DISK PRESSURE RECOVERED via online GC',flush=True)
                        continue
                    # Unlike a corrupt journal, low free space may be transient.
                    # Leave the worker and signed history alive and retry.
                    # Never begin another local update below the reserve.
                    disk_pressure_active=True
                    if loop.time()-last_disk_pressure_report>=30.0:
                        print('KCIA DISK PRESSURE HOLD: %s; local optimizer paused; '
                              'checking again in 5s (do NOT delete signed history)' % exc,
                              flush=True)
                        last_disk_pressure_report=loop.time()
                    record_telemetry('disk-pressure')
                    await asyncio.sleep(5.0)
                    continue
                if disk_pressure_active:
                    print('KCIA DISK PRESSURE RECOVERED: resuming local optimizer',flush=True)
                    disk_pressure_active=False
            # Numeric instability is NOT a Metal headroom signal.  Retrying
            # the same malformed/nonfinite window would never help.  Drop it
            # before the next (different) dataset batch; use capped backoff
            # so chronic Qwen3.5 MPS nonfinites do not masquerade as training.
            if mps_numeric_hold.active:
                if not mps_numeric_hold.ready():
                    if loop.time()-mps_numeric_hold.last_report>=30.:
                        mps_numeric_hold.last_report=loop.time()
                        remaining=max(0.,mps_numeric_hold.next_check-time.monotonic())
                        print('KCIA QWEN NUMERIC STILL HELD: '
                              f'consecutive_failures={mps_numeric_hold.failures} '
                              f'retry_in_s={remaining:.0f} '
                              'signed_history=retained optimizer=unchanged; '
                              'numeric instability is NOT GPU headroom',flush=True)
                    record_telemetry('numeric-pressure')
                    await asyncio.sleep(5.)
                    continue
                print('KCIA QWEN NUMERIC RETRY: testing NEXT batch after '
                      f'cooldown; effective_context={int(args.max_length)} '
                      'signed_history=retained',flush=True)
            # Persistent MPS OOM is not a reason to crash the network/RTC
            # process.  Keep serving verified gossip and epoch certificates;
            # resume only if there is measured Metal headroom, not on a timer
            # alone.  The previous gradient window was fully discarded.
            if mps_capacity_hold.active:
                if not mps_capacity_hold.ready(torch):
                    if loop.time()-mps_capacity_hold.last_report>=30.:
                        mps_capacity_hold.last_report=loop.time()
                        available=mps_capacity_hold.last_available_mib
                        print('KCIA MPS CAPACITY STILL HELD: '
                              f'free_headroom_mib={available} '
                              f'needed_mib={mps_capacity_hold.minimum_mib}; '
                              'signed events and WebRTC remain alive',flush=True)
                    record_telemetry('mps-pressure')
                    await asyncio.sleep(5.)
                    continue
                # Causal PT now uses gradual, committed-window-gated recovery.
                # Keep the legacy helper for other supported PT tasks only.
                restored=(mps_replay.recover_context_after_transient_oom(
                    headroom_mib=mps_capacity_hold.last_available_mib)
                    if getattr(args,'hf_task',None)!='causal-lm' else None)
                if restored is not None:
                    print('KCIA MPS STABLE CONTEXT RESTORED: '
                          f'{restored[0]} -> {restored[1]} tokens '
                          'after headroom recovery; this context previously '
                          'completed a full backward; signed history unchanged',flush=True)
                print('KCIA MPS CAPACITY RECOVERED: hardware headroom available; '
                      f'retrying effective_context={args.max_length}',flush=True)
            # Resource pressure is checked at the training-step boundary.
            # Do not try to materialize another huge signed snapshot if RAM
            # is already at its configured ceiling.
            try:
                resource_guard.check()
            except ResourceBudgetExceeded as exc:
                rss_state=await recover_rss_pressure(exc)
                if rss_state=='critical':
                    resource_emergency_stop=True
                    shutdown.set()
                    break
                if rss_state=='hold':
                    continue
            # Only local causal PT, at a clean gradient boundary. Never
            # change signed policy or interrupt a mixed/RL accumulation.
            if mps_replay.enabled and pending==[0] and critic_gossip is None and trajectory_gossip is None:
                headroom=mps_headroom(torch,mps_capacity_hold.fraction)
                probe_time=loop.time()
                change=context_pressure.adjust(args,device=actor_device,pending=pending,
                    pt_only=True,headroom=headroom,now=probe_time)
                if change is not None:
                    print(f'KCIA MPS PROACTIVE CONTEXT {change[0]} -> {change[1]} '
                          f'headroom_mib={headroom//1048576} signed_history=unchanged',flush=True)
                else:
                    accum_change=context_pressure.restore_accum(args,device=actor_device,
                        pending=pending,pt_only=True,now=probe_time)
                    if accum_change is not None:
                        print(f'KCIA MPS ACCUMULATION RESTORED {accum_change[0]} -> {accum_change[1]} '
                              'signed_history=unchanged',flush=True)
            if _wan_bandit is not None:
                _wan_bandit.set_training_context(training_context_key(args,genesis))
                bandit_inbound_before=inbound_pipeline.applied
                # Apply the current external floor before collecting a new arm.
                # Mid-block changes remain safety floors, not new arm trials.
                if local_steps == 0:
                    _wan_cadence_target=_wan_bandit.constrain(runtime_publish_floor())
            # Training wall time excludes idle network/snapshot waits from
            # the published cumulative training-hours metric.
            training_block_started=time.monotonic()
            if trajectory_gossip is not None:
                # Each receiver chooses its own CURRENT target Actor and
                # independently evaluates the signed sample. No sender Critic
                # gradient or parameter delta is accepted in this mode.
                async def trajectory_model_worker(fn):
                    def locked():
                        with adapter.lock:
                            return fn()
                    return await model_task(locked,device=execution_device(args),model=model)
                async with auxiliary_model_fence(critic_step_lock, inbound_commit_lock):
                    from .cli import input_device
                    await trajectory_gossip.apply_pending_responsive(model,input_device(model,args.device),
                        model_worker=trajectory_model_worker,limit=1)
            if critic_gossip is not None:
                # Prevent network ingestion between the local Critic optimizer
                # step and durable commit of its signed delta.
                # Fetch slow HF streaming rows OUTSIDE the Critic publication
                # fence; authenticated value traffic must remain responsive
                # while the remote data provider is slow.
                def _fetch_v77_batch():
                    try:
                        return next(batch_iter)
                    except StopIteration as exc:
                        raise RuntimeError('training dataset exhausted before distributed Critic step') from exc
                batch=await await_worker_boundary(asyncio.create_task(
                    asyncio.to_thread(_fetch_v77_batch)))
                async with critic_step_lock:
                    loss=await run_step_offloop(run_step,model,adapter,optimizer,batch_iter,args,
                                                supplied_batch=batch)
                    before=getattr(args,'_v77_critic_before',None)
                    args._v77_critic_before=None
                    if trajectory_gossip is not None:
                        sample=getattr(args,'_v80_rollout_pending',None)
                        args._v80_rollout_pending=None
                        async with inbound_commit_lock:
                            if sample is not None:
                                from .localprogress import _tip
                                rollout,checkpoint=sample
                                # Forward verification has no SQLite dependency.
                                # Take the adapter lock on the model worker, never
                                # on-loop while awaiting it. Keep both async gates
                                # through verification AND durable publication.
                                def verify_behavior():
                                    with adapter.lock:
                                        from .behavior_checkpoint_v82 import replay_logps
                                        from .cli import input_device
                                        replay_logps(model,checkpoint,rollout,args,input_device(model,args.device))
                                await model_task(verify_behavior,device=execution_device(args),model=model)
                                signed=await trajectory_gossip.local_responsive(rollout,checkpoint=checkpoint,
                                    actor_tip=_tip(journal),fanout_pages=2,model_worker=trajectory_model_worker)
                            else:
                                await trajectory_gossip.persist_responsive(trajectory_model_worker)  # repeated PPO step
                        if sample is not None:
                            for ps in slots.values():
                                nd=ps.node
                                if nd is not None and nd.remote_supports_rollout and nd.verified_at and not nd.bridge_only:
                                    for frame in signed:
                                        if not allow_speculative_push(nd,len(frame)):break
                                        if not nd.try_enqueue(frame):break
                            # Remaining pages are recovered via durable v81
                            # trajectory frontier/need instead of unbounded queues.
                        # v81 substitutes recipient-side Critic training for
                        # weight delta gossip (avoid duplicated experience).
                        before=None
                    if before is not None:
                        from .localprogress import _tip
                        async with inbound_commit_lock:
                            with adapter.lock:
                                critic_wire=critic_gossip.record_local(before,actor_tip=_tip(journal))
                        for ps in slots.values():
                            nd=ps.node
                            if (nd is not None and nd.remote_supports_critic and
                                    nd.verified_at and allow_speculative_push(nd,len(critic_wire)) and not nd.bridge_only):
                                nd.try_enqueue(critic_wire)
            else:
                try:
                    loss=await mps_replay.step(
                        lambda recorder: run_step_offloop(
                            run_step,model,adapter,optimizer,batch_iter,args,
                            prefetch=batch_prefetch,on_batch=recorder),
                        model=model,adapter=adapter,optimizer=optimizer,run_step=run_step)
                except (MpsOOMExhausted, MpsNumericExhausted) as exc:
                    if _wan_bandit is not None:
                        _wan_bandit.invalidate_block()
                    context_pressure.note_failure(numeric=(isinstance(exc,MpsNumericExhausted)
                        or mps_replay.last_failure_kind=='nonfinite'),now=loop.time())
                    # Replay already zeroed all uncommitted gradients.  A
                    # failed window must NOT advance optimizer counters, nor
                    # may a nonfinite gradient ever reach a signed update.
                    local_steps,dropped,hold_state=handle_uncommitted_mps_failure(
                        exc,local_steps,pending,mps_replay,
                        mps_capacity_hold,mps_numeric_hold)
                    # The previous successful backward calls in this partial
                    # accumulation window were never optimizer commits.
                    # Roll back the GUI's cumulative microbatch counter too.
                    total_steps=rewind_discarded_telemetry_steps(total_steps,dropped)
                    if hold_state=='mps-pressure':
                        from .mps_accum_fallback_v15052 import lower_mps_accum_after_exhausted_oom
                        change=lower_mps_accum_after_exhausted_oom(
                            args,pending=pending,discarded=dropped)
                        if change is not None:
                            context_pressure.note_accum_reduction()
                            print('KCIA MPS ADAPTIVE ACCUMULATION: '
                                  f'{change[0]} -> {change[1]} '
                                  'after exhausted PT OOM; no incomplete '
                                  'gradients carried, existing AdamW moments '
                                  'and signed history retained; effective '
                                  'batch size decreased',flush=True)
                    if hold_state=='numeric-pressure':
                        print('KCIA QWEN NUMERIC HOLD: nonfinite PT window '
                              f'context={int(args.max_length)} '
                              f'discarded_unsaved_microbatches={dropped} '
                              f'consecutive_failures={mps_numeric_hold.failures} '
                              'optimizer_state=unchanged signed_events=unchanged; '
                              'retrying with a NEW batch after cooldown; '
                              'persistent failures require CPU or a '
                              'numerically supported model. '
                              f'reason={str(exc)[:350]}',flush=True)
                    else:
                        print('KCIA MPS CAPACITY HOLD: PT-only model cannot fit '
                              f'even at context={int(args.max_length)}; '
                              f'discarded_unsaved_microbatches={dropped} '
                              'optimizer_state=unchanged signed_events=unchanged; '
                              'waiting for physical memory headroom; try CPU '
                              'or a smaller model if this persists. '
                              f'reason={str(exc)[:350]}',flush=True)
                    record_telemetry(hold_state,force=True)
                    await asyncio.sleep(5.)
                    continue
                if mps_replay.last_failure_kind is not None:
                    if _wan_bandit is not None:
                        _wan_bandit.invalidate_block()
                    context_pressure.note_failure(
                        numeric=mps_replay.last_failure_kind=='nonfinite',now=loop.time())
            check_live_mutations()
            local_steps+=1; pending[0]+=1; recent_loss=loss
            total_steps+=1
            if _wan_bandit is not None:
                # Replay may have reduced context during this very step.
                _wan_bandit.set_training_context(training_context_key(args,genesis))
                if bandit_inbound_before != inbound_pipeline.applied:
                    _wan_bandit.invalidate_block()
                _wan_bandit.step(loss,inbound_applied=inbound_pipeline.applied)
            record_telemetry()
            if pending[0]>=args.grad_accum:
                def advance_optimizer():
                    with adapter.lock:
                        from .accumulation import commit_actor_window
                        commit_actor_window(adapter,optimizer,args,pending[0])
                await model_task(advance_optimizer,device=execution_device(args),model=model)
                pending[0]=0
                mps_replay.reset()
                # Only a fully completed optimizer window demonstrates that
                # the numeric fault was transient; a single finite
                # microbatch does not reset our exponential backoff.
                mps_numeric_hold.reset_on_committed_optimizer_step()
                mps_capacity_hold.reset_on_committed_optimizer_step()
                context_pressure.note_commit()
            step_elapsed=time.monotonic()-training_block_started
            resource_guard.observe_step(step_elapsed)
            if lobby is not None:
                lobby.note_training(step_elapsed)
            # Durable local-only adapter+AdamW state: an abrupt process death
            # must not reset every unsealed optimizer step to genesis.
            publish_target=max(runtime_publish_floor(),_wan_cadence_target)
            if (pending[0] == 0 and local_steps < publish_target
                and getattr(args,'durable_every',4)
                and local_steps % getattr(args,'durable_every',4) == 0):
                # Preserve sqlite3's same-thread contract: capture the journal
                # tip on-loop and serialize safetensors/AdamW buffers off-loop.
                from .localprogress import _tip
                save_started=time.monotonic()
                async with inbound_commit_lock:
                    check_live_mutations()
                    tip=_tip(journal)
                    mixer=getattr(args,'_v65_mixer',None)
                    if _v75_paired_active and mixer is not None and mixer.critic is not None:
                        await paired_saver.checkpoint(journal,adapter,optimizer,mixer,
                                                     local_steps,journal_tip=tip,
                                                     memory_guard=resource_guard)
                    else:
                        await working_saver.checkpoint(journal,adapter,optimizer,
                                                       local_steps,journal_tip=tip,
                                                       memory_guard=resource_guard)
                last_working_save_ms=(time.monotonic()-save_started)*1000
            if local_steps>=publish_target:
                if not await seal_if_needed():
                    break
                nonlocal_optimizer[0]=optimizer
                await maybe_checkpoint()
                await maybe_propose_compact_epoch()
            if local_steps==1 or local_steps%args.log_steps==0:
                channels=sum(bool(s.node and s.node.connected.is_set())
                             for s in slots.values() if not s.disabled)
                authed=sum(bool(s.node and s.node.verified_at)
                           for s in slots.values() if not s.disabled)
                print(f'elastic steps={local_steps} emitted={emitted} loss={recent_loss:.5g} '
                      f'active={active_count()} living={living_count()} '
                      f'async_inbound={inbound_pipeline.queue.qsize()} applied={inbound_pipeline.applied} '
                      f'channels={channels} authed={authed} synced={synced_count()} '
                      f'publish_target={publish_target} grad_accum={args.grad_accum} '
                      f'local_minibatches_total={total_steps} '
                      f'gossip_queue_mib={sum(queued_payload_bytes(s.node.outgoing) for s in slots.values() if s.node)/1048576:.2f} '
                      f'gossip_deferred={sum(s.node.gossip_deferred_pushes for s in slots.values() if s.node)} '
                      f'gossip_waiters={gossip_budget.waiters} '
                      f'egress_rate_mib_s={gossip_budget.bytes_per_second/1048576:.2f} '
                      f'gossip_charged_mib={gossip_budget.traffic_bytes["gossip"]/1048576:.2f} '
                      f'egress_charged_mib={gossip_budget.charged_bytes/1048576:.2f} '
                      f'snapshot_charged_mib={gossip_budget.traffic_bytes["snapshot"]/1048576:.2f} '
                      f'genesis_charged_mib={gossip_budget.traffic_bytes["genesis"]/1048576:.2f} '
                      f'rtc_send_reserved_mib={send_budget.used/1048576:.2f} '
                      f'rtc_send_peak_mib={send_budget.peak/1048576:.2f} '
                      f'rtc_send_rejected={send_budget.rejected} '
                      f'rtc_send_repair_mib={send_budget.repair/1048576:.2f} '
                      f'rtc_send_repair_peak_mib={send_budget.repair_peak/1048576:.2f} '
                      f'rtc_send_workspace_mib={send_budget.workspace/1048576:.2f} '
                      f'rtc_receive_reserved_mib={receive_budget.used/1048576:.2f} '
                      f'rtc_receive_peak_mib={receive_budget.peak/1048576:.2f} '
                      f'rtc_receive_rejected={receive_budget.rejected} '
                      f'rtc_receive_expired={receive_budget.expired} '
                      f'peer={args.peer_id}',flush=True)
                ppo_metrics=getattr(args,'_v65_ppo_metrics',None)
                if isinstance(ppo_metrics,dict):
                    # The Actor norm includes PT/SFT accumulation in mixed
                    # runs, so label it accurately and never claim it is an
                    # isolated PPO gradient or a confirmed optimizer update.
                    def number(key):
                        try:return f'{float(ppo_metrics[key]):.5g}'
                        except (KeyError,ValueError,TypeError):return 'n/a'
                    print('KCIA '+str(ppo_metrics.get('algorithm','ppo')).upper()+' DIAG '
                          f'reward={number("reward")} '
                          f'actor_loss={number("actor_loss")} critic_loss={number("critic_loss")} '
                          f'kl={number("kl")} clipfrac={number("clipfrac")} '
                          f'actor_accum_grad_norm={number("actor_grad_norm")} '
                          f'zero_reward_streak={int(ppo_metrics.get("zero_reward_streak",0))} '
                          f'rollouts={int(ppo_metrics.get("rollouts",0))} '
                          f'optimizer_pending={pending[0]}',flush=True)
            await asyncio.sleep(0)
        final_sealed = not local_steps
        if local_steps and not resource_emergency_stop:
            final_sealed = await seal_if_needed()
        elif resource_emergency_stop and local_steps:
            print('KCIA RESOURCE GUARD: unsealed gradients discarded; signed journal '
                  'and last committed state preserved',flush=True)
        if not final_sealed:
            print('KCIA FINAL EXPORT DEFERRED: unsigned local state; last durable checkpoints retained',flush=True)
        record_telemetry('done',force=True)
        # Stop network submissions before draining pending signed updates,
        # otherwise busy live peers can refill the queue forever.
        if network_receiver_task is not None:
            network_receiver_task.cancel()
            await asyncio.gather(network_receiver_task,return_exceptions=True)
        await inbound_pipeline.drain()
        await working_saver.drain()
        # Clean shutdown: leave a current optimizer snapshot even if the
        # performance-oriented periodic working-save interval did not hit.
        from .localprogress import _tip
        if final_sealed and not resource_emergency_stop:
            async with inbound_commit_lock:
                check_live_mutations()
                final_tip=_tip(journal)
                mixer=getattr(args,'_v65_mixer',None)
                if _v75_paired_active and mixer is not None and mixer.critic is not None:
                    await paired_saver.checkpoint(journal,adapter,optimizer,mixer,0,
                                                  journal_tip=final_tip,force=True,
                                                  memory_guard=resource_guard)
                    await paired_saver.drain()
                else:
                    from .localprogress import estimate_working_capture_bytes
                    if not resource_guard.allows_optional_capture(
                            estimate_working_capture_bytes(adapter,optimizer)):
                        print('KCIA RSS FINAL CHECKPOINT DEFERRED: insufficient '
                              'headroom; signed journal preserved',flush=True)
                    else:
                        try:
                            await model_task(save_working,journal,adapter,optimizer,0,
                                             device=execution_device(args),journal_tip=final_tip)
                        except DiskPressureError as exc:
                            log.warning('optional final optimizer snapshot deferred: %s',exc)
        if final_sealed and not resource_emergency_stop and getattr(args,'fast_resume_every',32)>0:
            await save_fast_resume_cache()
        if final_sealed and not resource_emergency_stop and args.shard_state_manifest and args.shard_store:
            from .shards import export_state_sharded
            from .optional_checkpoint_guard_v15052 import try_optional_sharded_export
            print(f'CHECKPOINT SAVE START: manifest={args.shard_state_manifest} '
                  f'objects={args.shard_store}',flush=True)
            saved,save_status=await try_optional_sharded_export(
                model=model,adapter=adapter,store=args.shard_store,
                manifest=args.shard_state_manifest,worker=model_task,
                device=execution_device(args),exporter=export_state_sharded,
                max_state_bytes=args.max_state_gb*1024**3,
                reserve_mib=getattr(args,'min_free_disk_mib',512),
                model_id=adapter.model_id,revision=adapter.revision,
                peer_id=args.peer_id,seq=journal.count(),
                shard_bytes=args.shard_mb*1024**2)
            if saved is not None:
                print(f'CHECKPOINT SAVE COMPLETE: {args.shard_state_manifest} '
                      f'bytes={saved["total_tensor_bytes"]}',flush=True)
                # Never sign a missing or partial checkpoint. Signed journal
                # remains durable even when this optional full copy is skipped.
                if signer is not None and room_only:
                    from .generation_rollover import sign_live_checkpoint
                    descriptor=sign_live_checkpoint(journal,args.shard_state_manifest,
                                                    signer=signer)
                    print(f'KCIA GENERATION CHECKPOINT SIGNED: {descriptor}',flush=True)
            else:
                print('KCIA CHECKPOINT ON SHUTDOWN SKIPPED: '
                      f'reason={save_status} existing_verified_checkpoint_retained=1 '
                      'signed_journal_retained=1',flush=True)
        if final_sealed and not resource_emergency_stop and args.full_state_output:
            from .state import export_state
            export_state(model,args.full_state_output,model_id=adapter.model_id,
                revision=adapter.revision,peer_id=args.peer_id,seq=journal.count(),
                adapter=adapter,max_bytes=args.max_state_gb*1024**3)
    finally:
        import sys
        from .shutdown_steps import ShutdownSteps
        from .genesis_autosync_v1509 import AutoGenesisReceived
        from .certified_cold_join_v15015 import CertifiedColdJoinReady
        primary_error = sys.exc_info()[1]
        exceptional_exit = primary_error is not None
        restart_eval = isinstance(primary_error, (AutoGenesisReceived, CertifiedColdJoinReady))
        shutdown.set()
        if room_only:
            room_stop.set()

        async def cleanup():
            steps = ShutdownSteps(log)
            # Stop producers before draining consumers and releasing shared stores.
            await steps.join('network receiver', [network_receiver_task], cancel=True)
            await steps.join('heartbeat/watchdog', [heartbeat_task, watchdog_task], cancel=True)
            if room_only:
                await steps.join('lobby', [lobby_task], cancel=True)
            if live_eval is not None and not restart_eval:
                await steps.run('live eval', live_eval.close)
                args._live_eval_service = None
            if batch_prefetch is not None:
                await steps.run('batch prefetch', batch_prefetch.close)
            else:
                close_batch = getattr(batch_iter, "close", None)
                if callable(close_batch):
                    await steps.run("training iterator", close_batch)
            if compact_export_task is not None:
                async def finish_export():
                    await await_worker_boundary(compact_export_task)
                    if not exceptional_exit and not local_steps and not pending[0]:
                        await maybe_propose_compact_epoch()
                await steps.run('compact export', finish_export, optional=True)
            await steps.join('epoch prepare', [auto_epoch_prepare], cancel=True)
            if auto_epoch_service is not None:
                await steps.run('epoch service', auto_epoch_service.close)
            await steps.run('paired snapshot', paired_saver.drain, optional=True)
            await steps.run('inbound pipeline', inbound_pipeline.stop,
                            drain_timeout=0. if exceptional_exit else 20.)
            await steps.run('working snapshot', working_saver.drain, optional=True)
            await steps.run('telemetry', telemetry.close)
            # WAL maintenance may be in a non-cancellable filesystem worker.
            await steps.join('WAL maintenance', [wal_maintenance_task])
            await steps.join('RTC stop', [asyncio.create_task(stop_slot(slot))
                                        for slot in tuple(slots.values())])
            await steps.join('RTC retirement', [slot.retiring for slot in slots.values()])
            # Every background user of ledgers/stores must finish before close.
            await steps.join('delta carriers', tuple(delta_send_tasks | delta_receive_tasks))
            await steps.join('compact vote', [generation_compact_vote_task])
            await steps.join('generation GC', [generation_gc_task])
            await steps.join('certified GC', tuple(certified_gc_tasks))
            await steps.join('external delta archives', tuple(live_delta_tasks))
            local_critic=getattr(args,'_v65_mixer',None)
            if local_critic is not None:
                async def close_critic():
                    try:
                        if exceptional_exit:
                            from .mutation_guard import mark_optimizer_failed
                            mark_optimizer_failed(getattr(local_critic,'critic_optim',None))
                    finally:
                        try:
                            await await_worker_boundary(asyncio.create_task(
                                asyncio.to_thread(local_critic.close)))
                        finally:
                            args._v65_mixer_adapter=None
                await steps.run('mixed critic', close_critic)
            await steps.run('signal handlers', restore_signals)
            if carry_relay is not None:
                await steps.run('carry relay', carry_relay.close_async)
            active_ids={id(x) for x in (carry_relay,carry_archive,optimizer,journal)}
            # Retain old resources if publication failed after rebinding.
            # Close old relay before its archive/journal.
            for label,resource in retiring_epoch_resources:
                if id(resource) in active_ids:
                    continue
                close=getattr(resource,'close_async' if label=='old carry relay' else 'close',None)
                if callable(close): await steps.run(label,close)
            retiring_epoch_resources.clear()
            for label, resource in (
                ('epoch paxos', epoch_paxos),
                ('generation GC runtime', generation_gc_runtime),
                ('generation ledger', generation_ledger),
                ('compact control', generation_compact_control),
                ('compact ledger', generation_compact_ledger),
                ('trajectory gossip', trajectory_gossip),
                ('critic gossip', critic_gossip),
                ('journal', journal),
                ('optimizer', optimizer),
            ):
                close = getattr(resource, 'close', None)
                if close is not None:
                    await steps.run(label, close)
            # Keep the stable room GC lease until ALL shadow writers and
            # archives have been closed, not just the active journal.
            closed_resources={id(optimizer),id(journal)}
            for prepared in tuple(auto_epoch_prepared.values()):
                shadow=prepared.generation
                for label,resource in (('shadow optimizer',shadow.optimizer),
                                       ('shadow journal',shadow.journal)):
                    if id(resource) not in closed_resources:
                        closed_resources.add(id(resource))
                        close=getattr(resource,'close',None)
                        if close is not None:
                            await steps.run(label,close)
            closed_archives=set()
            for bundle in tuple(auto_epoch_candidate.values()):
                archive=bundle[0]
                if archive is not carry_archive and id(archive) not in closed_archives:
                    closed_archives.add(id(archive))
                    await steps.run('shadow archive', archive.close)
            auto_epoch_prepared.clear()
            auto_epoch_candidate.clear()
            if carry_archive is not None:
                await steps.run('carry archive', carry_archive.close)
            await steps.run('online GC lease', _online_gc_peer.close)
            steps.finish(exceptional_exit=exceptional_exit and not restart_eval)

        # Shield the whole ordered teardown, not just individual workers.
        # SQLite connections still close on their owning event-loop thread.
        try:
            await await_worker_boundary(asyncio.create_task(cleanup(), name='kcia-terminal-cleanup'))
        except asyncio.CancelledError:
            if not exceptional_exit:
                raise
            # Preserve the original failure or intentional restart exception.
        except Exception:
            if not exceptional_exit or restart_eval:
                raise
            log.exception('terminal cleanup failed while handling another error')
