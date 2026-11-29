"""Signed, resumable *full model* sync on a second DataChannel of an Elastic link.

The data stream is never forwarded by Mummy. Snapshot manifests are authenticated
with the room peer's Ed25519 key (established on the elastic control channel).
Blob hashes are checked by ShardSession. An event-inventory tip is separately
signed on that control channel before any snapshot may be installed.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from pathlib import Path

from .error_diagnostics import detached_error
from .core import PatchError, _canonical_json
from .shards import read_manifest, shard_map, manifest_bytes, verify_shards, _atomic_write, has_object
from .shardp2p import ShardSession, send_manifest, send_shard, ctrl, snapshot_window, REQUEST_WINDOW, CONTROL_LIMIT
from .p2p import bulk_rate
from .mps_runtime_v91 import await_worker_boundary

log = logging.getLogger("kcia.snapshot")


def journal_tip(journal) -> tuple[str, int]:
    """Order independent across peer journals (SQLite insertion order differs)."""
    cursor = journal.db.execute('SELECT origin,seq,digest FROM events ORDER BY origin,seq')
    hash_ = hashlib.sha256()
    count = 0
    for origin, seq, digest in cursor:
        hash_.update(_canonical_json([origin,seq,digest])+b'\n')
        count += 1
    return hash_.hexdigest(),count


def snapshot_inventory(journal, cutoffs=None):
    """Content-addressed journal vector clock for a consistent snapshot cut.

    A receiver may possess *later* events: only rows at or before each
    origin's signed cut-off are hashed, so those later events can be replayed
    over the received state without double-applying committed earlier ones.
    """
    from .snapshot_boundary import validate_cutoffs
    if cutoffs is None:
        cutoffs = {origin:seq for origin,seq in journal.db.execute(
            'SELECT origin,MAX(seq) FROM events GROUP BY origin')}
    validate_cutoffs(cutoffs)
    digest=hashlib.sha256()
    count=0
    from .scalable_sync_v15020 import validate_mix_weight
    for origin,seq,value,weight in journal.db.execute(
            'SELECT origin,seq,digest,mix_weight FROM events ORDER BY origin,seq'):
        if seq<=cutoffs.get(origin,0):
            weight=validate_mix_weight(weight)
            # Preserve the original digest exactly for ordinary FedSum. A
            # receiver-local weighted prefix is not the same effective base.
            row=[origin,seq,value] if weight==1.0 else [origin,seq,value,weight]
            digest.update(_canonical_json(row)+b'\n')
            count+=1
    return digest.hexdigest(),count,cutoffs


def prepare_snapshot_offer(path, store, max_state_bytes, *, expected_digest=None,
                           expected_semantic=None, verify_objects=False):
    """Disk/CPU-only preparation. No channel/session state is touched here."""
    from .shards import semantic_shard_sha256
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise PatchError('snapshot offer requires an ordinary manifest')
    meta=read_manifest(path,max_state_bytes=max_state_bytes)
    raw=manifest_bytes(meta)
    digest=hashlib.sha256(raw).hexdigest()
    if expected_digest is not None and digest!=expected_digest:
        raise PatchError('snapshot offer manifest digest mismatch')
    if expected_semantic is not None and semantic_shard_sha256(meta)!=expected_semantic:
        raise PatchError('snapshot offer semantic mismatch')
    if verify_objects:
        verify_shards(meta,store)
    return raw,meta,digest,shard_map(meta)


class LiveSnapshotLink:
    def __init__(self, store: Path, recv_dir: Path, max_state_bytes: int, verifier_ready, *, outgoing_store=None, egress_budget=None, egress_peer=None):
        self.store=Path(store)
        self.default_outgoing_store=Path(outgoing_store) if outgoing_store is not None else self.store
        self.outgoing_store=self.default_outgoing_store
        self.recv_dir=Path(recv_dir)
        self.max_state_bytes=max_state_bytes
        self.verifier_ready=verifier_ready
        self.session=self._new_session()
        self.outbox=asyncio.Queue(maxsize=32)
        self.completed=asyncio.Queue(maxsize=2)
        self.channel=None
        self.worker=None
        self.verify_task=None
        self.scan_task=None
        self._retired_tasks=set()
        self._retired=False
        self.connected=asyncio.Event()
        self.error=None
        self.last_activity=time.monotonic()
        self.last_received=self.last_activity
        # Auto starts fast but yields every ~512 KiB; the separate
        # snapshot send window is bounded and SCTP congestion control remains
        # authoritative. Neither signed payloads nor wire format change.
        self.pacer=bulk_rate('KCIA_SNAPSHOT_RATE_MIB',default='auto',
                             initial_mib=64.0,default_max_mib=256.0)
        if egress_budget is not None:
            self.pacer=egress_budget.link(self.pacer,traffic='snapshot',peer=egress_peer)
        self.send_window=snapshot_window()
        log.info('snapshot bulk settings initial_mib_s=%.1f max_mib_s=%.1f window_kib=%d burst_kib=%d',
                 self.pacer.bytes_per_second/1048576,
                 getattr(self.pacer,'max_bytes_per_second',self.pacer.bytes_per_second)/1048576,
                 self.send_window//1024,512)
        self.compress_outgoing=False  # enabled only after signed peer hello
        self.tx_bytes=0
        self.tx_original_bytes=0
        self.tx_started=time.monotonic()
        self.rx_bytes=0
        self._last_tx_report=self.last_activity
        self._last_rx_report=self.last_activity
        self._last_tx_bytes=0
        self._last_rx_bytes=0

    def _new_session(self):
        # Keep content-addressed, SHA-256-verified files on disk, but never
        # carry one SCTP connection's partial manifest/shard state into another.
        return ShardSession(self.store,self.recv_dir,
            max_state_bytes=self.max_state_bytes,
            verifier=self._verify,request_remote=True,defer_verify=True,
            allow_delta_carrier=True,defer_scan=True)

    @property
    def bulk_transfer_active(self) -> bool:
        """Activity indicator for optional local optimizer pause (not egress starvation)."""
        if not self.connected.is_set():return False
        s=self.session
        return bool((s.local_data is not None and not s.acked_local) or
                    (s.remote_meta is not None and not s.remote_complete) or
                    s.reading == 'manifest' or not self.outbox.empty())

    def _sent_payload(self, amount: int):
        self.tx_original_bytes+=amount

    def _sent_bytes(self, amount: int):
        self.tx_bytes+=amount
        now=time.monotonic()
        if now-self._last_tx_report>=5:
            interval=max(.001,now-self._last_tx_report)
            interval_rate=(self.tx_bytes-self._last_tx_bytes)/interval/1048576
            print(f'SNAPSHOT TX sent_mib={self.tx_bytes/1048576:.1f} '
                  f'buffered_kib={getattr(self.channel,"bufferedAmount",0)/1024:.0f} '
                  f'current_pacing_mib_s={self.pacer.bytes_per_second/1048576:.2f} '
                  f'interval_mib_s={interval_rate:.2f} '
                  f'average_payload_mib_s={self.tx_bytes/max(.001,now-self.tx_started)/1048576:.2f} '
                  f'compression_saved_pct={100*(1-self.tx_bytes/max(1,self.tx_original_bytes)):.1f}',flush=True)
            self._last_tx_bytes=self.tx_bytes
            self._last_tx_report=now

    def _received_bytes(self, amount: int):
        self.rx_bytes+=amount
        now=time.monotonic()
        if now-self._last_rx_report>=5:
            interval=max(.001,now-self._last_rx_report)
            interval_rate=(self.rx_bytes-self._last_rx_bytes)/interval/1048576
            print(f'SNAPSHOT RX received_mib={self.rx_bytes/1048576:.1f} '
                  f'interval_mib_s={interval_rate:.2f} '
                  f'verified_shards={self.session.received_objects} '
                  f'reused_shards={self.session.reused_objects} '
                  f'outstanding={len(self.session.outstanding)}',flush=True)
            self._last_rx_bytes=self.rx_bytes
            self._last_rx_report=now

    def mark_failed(self, exc):
        if self.error is None:
            self.error=detached_error(exc)
            log.error('snapshot transport failed: %s: %s',type(exc).__name__,exc,
                      exc_info=exc if exc.__traceback__ else False)
        channel=self.channel
        if channel is not None and channel.readyState!='closed':
            channel.close()

    def stalled(self, timeout: float) -> bool:
        """A connection may be active while no snapshot bytes move."""
        return self.connected.is_set() and time.monotonic()-self.last_activity > timeout

    def _verify(self, signed_header):
        verifier = self.verifier_ready()
        if verifier is None:
            raise PatchError('snapshot manifest before peer identity authentication')
        verifier(signed_header)

    def _cancel_workers(self):
        for name in ('worker','verify_task','scan_task'):
            task=getattr(self,name)
            setattr(self,name,None)
            if task is None:
                continue
            self._retired_tasks.add(task)
            def finished(done):
                self._retired_tasks.discard(done)
                if not done.cancelled():
                    done.exception()
            task.add_done_callback(finished)
            if not task.done():
                task.cancel()

    def retire(self):
        """Invalidate every channel callback before tearing down its state."""
        if self._retired:
            return
        self._retired=True
        channel,self.channel=self.channel,None
        self.connected.clear()
        self._cancel_workers()
        self.outbox=asyncio.Queue(maxsize=32)
        try:
            self.session.close()
        finally:
            if channel is not None and channel.readyState!='closed':
                channel.close()

    async def wait_retired(self):
        if self._retired_tasks:
            await await_worker_boundary(asyncio.gather(
                *tuple(self._retired_tasks),return_exceptions=True))

    def attach(self,ch):
        if self._retired:
            ch.close()
            return
        # A reconnection MUST re-negotiate compression on the signed control
        # channel. A previously capable peer may have downgraded to v145.
        if self.channel is ch:
            return
        self.compress_outgoing=False
        # A reconnection MUST reset in-flight frames. Retaining the old
        # ShardSession causes the new manifest-start to be rejected as a
        # duplicate and permanently strands a new participant.
        previous=self.channel
        if previous is not None and previous is not ch:
            self.channel=None  # old close callback cannot mutate the new session
            self._cancel_workers()
            self.session.close()
            self.session=self._new_session()
            self.outbox=asyncio.Queue(maxsize=32)
            self.connected.clear()
            self.worker=None
            self.error=None
            if previous.readyState!='closed':
                previous.close()
        self.channel=ch
        self.last_activity=time.monotonic()

        @ch.on('open')
        def opened():
            if self.channel is not ch or self.connected.is_set() or ch.readyState!='open':
                return
            self.last_activity=time.monotonic()
            self.connected.set()
            log.info('full-model state DataChannel ready label=%s id=%s',
                     ch.label if hasattr(ch,'label') else 'kcia-state',
                     getattr(ch,'id',None))
            self.worker=asyncio.create_task(self._sender(ch))

        @ch.on('close')
        def closed():
            if self.channel is not ch: return
            self.connected.clear()
            self._cancel_workers()
            self.outbox=asyncio.Queue(maxsize=32)
            self.session.close()

        @ch.on('message')
        def message_received(data):
            if self.channel is not ch or ch.readyState != 'open': return
            try:
                # A completed signed file stream may be followed by another
                # verified carrier/full checkpoint on the SAME WebRTC channel.
                # Reset only a finished receiver, never an in-flight Shard.
                if (isinstance(data,str) and len(data)<=CONTROL_LIMIT and self.session.remote_complete and
                        self.session.reading is None):
                    import json
                    try: header=json.loads(data)
                    except (ValueError,TypeError):header={}
                    if isinstance(header,dict) and header.get('type')=='manifest-start':
                        self.reset_receiver()
                replies,asks=self.session.feed(data)
                if isinstance(data,bytes):self._received_bytes(len(data))
                self.last_activity=time.monotonic()
                self.last_received=self.last_activity
                for rep in replies:
                    self.outbox.put_nowait(('frame',rep))
                for digest in asks:
                    self.outbox.put_nowait(('shard',digest))
                if self.session.received_manifest:
                    self.completed.put_nowait(self.session.received_manifest)
                    self.session.received_manifest=None
                self._advance_receiver(ch, self.session)
            except Exception as exc:
                # aiortc event callbacks must not leak exceptions into the
                # event dispatcher: an AttributeError/NoneType previously left
                # the joiner waiting forever, with no actionable error.
                self.mark_failed(exc)

        # aiortc sets incoming remote-created DataChannels to 'open' BEFORE
        # RTCPeerConnection emits its 'datachannel' callback. In that case the
        # open event has *already happened*: merely registering on('open')
        # leaves connected false for the lifetime of an otherwise healthy SCTP
        # stream. The explicit state check also handles both event orders.
        if ch.readyState == 'open':
            opened()
        else:
            log.info('full-model state DataChannel attached; awaiting open state=%s',
                     ch.readyState)

    def _advance_receiver(self, channel, session):
        """Schedule at most one cache scan or final verification per session."""
        if self.channel is not channel or self.session is not session or channel.readyState != 'open':
            return
        if session.remote_iterator is not None:
            if (len(session.outstanding) < REQUEST_WINDOW and
                    (self.scan_task is None or self.scan_task.done())):
                self.scan_task = asyncio.create_task(self._scan_receiver(channel, session))
            return
        if (session.remote_meta is not None and not session.outstanding and
                session.reading is None and not session.remote_complete and session.request_remote and
                (self.verify_task is None or self.verify_task.done())):
            self.verify_task=asyncio.create_task(self._finish_receiver(channel,session))

    async def _scan_receiver(self, channel, session):
        """Hash reused shards offloop; mutate request state only on the RTC loop.

        Up to one request-window of hashes per worker call. No unbounded jobs,
        and a cancelled worker can only finish read-only checks of old blobs.
        """
        try:
            while session.remote_iterator is not None:
                capacity = REQUEST_WINDOW - len(session.outstanding)
                if capacity <= 0:
                    return
                candidates = []
                exhausted = False
                for _ in range(capacity):
                    try:
                        candidates.append(next(session.remote_iterator))
                    except StopIteration:
                        exhausted = True
                        break
                if candidates:
                    def check(items):
                        return [(h, size, has_object(session.store,h,size)) for h,size in items]
                    checked = await await_worker_boundary(asyncio.create_task(asyncio.to_thread(check, candidates)))
                else:
                    checked = []
                if (self.channel is not channel or self.session is not session or
                        channel.readyState != 'open'):
                    return
                missing = []
                for h, size, present in checked:
                    if present:
                        session.reused_objects += 1
                    else:
                        session.outstanding[h] = size
                        session.requested_payload_bytes += size
                        missing.append(h)
                if exhausted:
                    session.remote_iterator = None
                if missing:
                    self.outbox.put_nowait(('frame', ctrl('need',manifest=session.remote_hash,hashes=missing)))
                # Verified local progress counts even when no bytes cross RTC.
                self.last_activity = time.monotonic()
            self._advance_receiver(channel, session)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.channel is channel and self.session is session:
                self.mark_failed(exc)

    async def _finish_receiver(self,channel,session):
        """Verify a complete snapshot outside the signaling/event-loop thread."""
        try:
            meta=session.remote_meta
            data=session.remote_data
            digest=session.remote_hash
            if meta is None or data is None or digest is None:
                raise PatchError('snapshot receiver has no complete manifest')
            dest=self.recv_dir / f'{digest}.fmanifest'
            def verify_and_commit():
                verify_shards(meta,self.store)
                _atomic_write(dest,data)
            await await_worker_boundary(asyncio.create_task(asyncio.to_thread(verify_and_commit)))
            if (self.channel is not channel or self.session is not session or
                    channel.readyState != 'open'):
                return  # Do not publish an obsolete, disconnected transfer.
            if self.completed.full() or self.outbox.full():
                raise PatchError('snapshot completion queue full')
            session.received_manifest=dest
            session.remote_complete=True
            self.completed.put_nowait(dest)
            session.received_manifest=None
            self.outbox.put_nowait(('frame',ctrl('complete',manifest=digest)))
            self.last_activity=time.monotonic()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.channel is channel and self.session is session:
                self.mark_failed(exc)

    async def _sender(self,channel):
        def progressed():
            if self.channel is channel:
                self.last_activity=time.monotonic()
        try:
            while self.channel is channel and channel.readyState == 'open':
                queue=self.outbox
                kind,data=await queue.get()
                try:
                    if self.channel is not channel or channel.readyState!='open':
                        return
                    progressed()
                    if kind=='frame':
                        if channel.readyState!='open':raise ConnectionError('snapshot channel closed')
                        channel.send(data)
                    elif kind=='manifest':
                        await send_manifest(channel,data,self.signer,on_progress=progressed,
                                            pacer=self.pacer,on_bytes=self._sent_bytes,
                                            on_payload=self._sent_payload,
                                            compress=self.compress_outgoing,
                                            window=self.send_window)
                    elif kind=='shard':
                        await send_shard(channel,self.outgoing_store,data,self.session.local_objects[data],
                                         on_progress=progressed,pacer=self.pacer,
                                         on_bytes=self._sent_bytes,
                                         on_payload=self._sent_payload,
                                         compress=self.compress_outgoing,
                                         window=self.send_window)
                finally:
                    queue.task_done()
                    del kind,data
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self.channel is channel:
                self.mark_failed(exc)

    def offer(self, path: Path, signer, *, store: Path | None = None):
        """Announce a manifest with its matching immutable shard store.

        Normal live exports are in the private outgoing store; verified
        certified snapshots are in the incoming store. Never silently mix
        these namespaces when servicing a remote shard request.
        """
        if not Path(path).is_file():raise FileNotFoundError(path)
        source=Path(store) if store is not None else self.default_outgoing_store
        prepared=prepare_snapshot_offer(path,source,self.max_state_bytes)
        return self.publish_prepared_offer(prepared,signer,store=source)

    def offer_token(self):
        return self.session,self.channel

    def offer_token_valid(self,token):
        return (not self._retired and self.session is token[0] and
                self.channel is token[1] and self.connected.is_set())

    async def prepare_offer(self,path,*,store=None,expected_digest=None,
                            expected_semantic=None,verify_objects=False):
        source=Path(store) if store is not None else self.default_outgoing_store
        return await await_worker_boundary(asyncio.create_task(asyncio.to_thread(
            prepare_snapshot_offer,path,source,self.max_state_bytes,
            expected_digest=expected_digest,expected_semantic=expected_semantic,
            verify_objects=verify_objects)))

    def publish_prepared_offer(self,prepared,signer,*,store=None,token=None):
        if token is not None and not self.offer_token_valid(token):
            raise PatchError('snapshot connection changed during offer preparation')
        if self._retired or self.outbox.full():
            raise PatchError('snapshot outbox unavailable; retry offer later')
        if self.session.local_data is not None and not self.session.acked_local:
            raise PatchError('previous snapshot offer still awaiting completion')
        raw,meta,digest,objects=prepared
        self.outgoing_store=Path(store) if store is not None else self.default_outgoing_store
        self.session.local_data=raw
        self.session.local_meta=meta
        self.session.local_hash=digest
        self.session.local_objects=objects
        self.session.acked_local=False
        self.session.served.clear()
        self.session.requested_shards.clear()
        self.signer=signer
        self.outbox.put_nowait(('manifest',raw))
        self.last_activity=time.monotonic()
        return self.session.local_hash

    def reset_receiver(self):
        """Restart a finished download; verified content-addressed blobs persist."""
        if (self.session.reading is not None or self.session.outstanding or
                self.session.remote_iterator is not None or
                (self.scan_task is not None and not self.scan_task.done()) or
                (self.verify_task is not None and not self.verify_task.done())):
            return False
        s=self.session
        s.remote_meta=s.remote_hash=s.remote_data=s.remote_iterator=None
        s.remote_complete=False
        s.received_manifest=None
        s.reused_objects=s.received_objects=0
        s.requested_payload_bytes=s.received_payload_bytes=0
        return True

    def on_authenticated(self, signer):
        self.signer=signer
