"""Resumable, authenticated shard transfer over the existing Mummy/aiortc channel.

The receiver requests only hashes it does not already possess. Completed shard
files survive a disconnected WebRTC session; partial .part files do not. There
is a bounded in-flight request window and at most one streaming incoming shard.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import os
import tempfile
from contextlib import aclosing
from pathlib import Path

from .error_diagnostics import detached_error
from .core import PatchError
from .mps_runtime_v91 import await_worker_boundary
from .p2p import CHUNK, WINDOW, PatchNode, PayloadBurst, paced_send_window, _enumerate_patch_frames
from .wire_chunks import CODEC, RAW_CHUNK, AdaptiveChunkEncoder, decode_chunk
from .shards import (MAX_SHARD_MANIFEST, _blob_path, _check_hash, _check_object,
                     _atomic_write, has_object, parse_manifest,
                     shard_map, verify_shards)

log = logging.getLogger('kcia.shards')
V = 2
CONTROL_LIMIT = 8192
REQUEST_WINDOW = 4
# Up to 512 KiB of 16 KiB frames per cooperative pacing wait. Limits the
# Python scheduling overhead without changing the on-wire shard protocol.
SNAPSHOT_BURST = 512 * 1024


def snapshot_window() -> int:
    # Unlike patch/control traffic, large immutable snapshots can use a
    # deeper but bounded queue to cover WAN RTT without stopping ICE callbacks.
    raw = os.environ.get('KCIA_SNAPSHOT_WINDOW_KIB', '4096')
    try:
        value = int(raw)
        if not 256 <= value <= 16384:
            raise ValueError('out of range')
    except ValueError as exc:
        raise ValueError('KCIA_SNAPSHOT_WINDOW_KIB must be 256..16384') from exc
    return value * 1024


def ctrl(kind, **kwargs) -> str:
    result = json.dumps({'v':V,'type':kind,**kwargs},separators=(',',':'))
    if len(result) > CONTROL_LIMIT:
        raise PatchError('oversized shard control message')
    return result


async def _wait_buffer(channel, *, stall_seconds: float = 45.0,
                       window: int = WINDOW):
    """Use common event-driven SCTP backpressure on both shard and patch streams."""
    from .p2p import wait_send_window
    return await wait_send_window(channel,stall_seconds=stall_seconds,window=window)


async def _shard_frames(file, *, compress: bool):
    """Ordered, memory-bounded disk-to-compression pipeline.

    Only compressed shards use a worker: 64 frames are read+compressed on a
    background thread while WebRTC sends the preceding batch. Neither the
    content-addressed blob nor the 16-KiB negotiated wire framing changes.
    The uncompressed path avoids the extra thread scheduling entirely.
    """
    if not compress:
        while raw := file.read(CHUNK):
            yield raw, len(raw)
        return

    encoder=AdaptiveChunkEncoder()
    # Exactly one lookahead worker owns the file and the stateful encoder;
    # there cannot be concurrent file.read() or out-of-order frames.
    def prepare():
        frames=[]
        for _ in range(64):
            raw=file.read(RAW_CHUNK)
            if not raw:
                break
            frames.append((encoder.encode(raw),len(raw)))
        return frames

    pending=asyncio.create_task(asyncio.to_thread(prepare),name='kcia-shard-encode')
    try:
        while True:
            batch=await await_worker_boundary(pending)
            if not batch:
                pending=None
                return
            pending=asyncio.create_task(asyncio.to_thread(prepare),name='kcia-shard-encode')
            for frame in batch:
                yield frame
    finally:
        if pending is not None:
            # to_thread cancellation does not stop file.read(). Keep the file
            # alive until the bounded lookahead has actually finished.
            await await_worker_boundary(asyncio.gather(pending,return_exceptions=True))


async def send_manifest(channel, payload: bytes, signer=None, on_progress=None,
                        *, pacer=None, on_bytes=None, on_payload=None, compress=False,
                        window: int = WINDOW):
    if not 0 < len(payload) <= MAX_SHARD_MANIFEST:
        raise PatchError('bad outgoing manifest')
    digest = (await await_worker_boundary(asyncio.create_task(
        asyncio.to_thread(lambda: hashlib.sha256(payload).hexdigest())))
        if len(payload)>=1024*1024 else hashlib.sha256(payload).hexdigest())
    start = {'size':len(payload),'sha256':digest}
    if compress:
        start['codec']=CODEC
    if signer is not None:
        start['sig'] = signer(len(payload),digest)
    await _wait_buffer(channel,window=window)
    channel.send(ctrl('manifest-start',**start))
    burst=PayloadBurst(pacer, getattr(pacer, 'burst_bytes', SNAPSHOT_BURST))
    async with aclosing(_enumerate_patch_frames(payload,compress=compress)) as frames:
        async for frame_idx, piece in frames:
            if pacer is None and frame_idx % 16 == 0:
                await asyncio.sleep(0)
            if (frame_idx % 16 == 0 or
                    channel.readyState != 'open' or channel.bufferedAmount > window):
                await paced_send_window(channel,pacer,window=window)
            channel.send(piece)
            due = burst.sent(len(piece))
            if on_bytes: on_bytes(len(piece))
            if on_payload:
                raw_len=min((RAW_CHUNK if compress else CHUNK),
                            len(payload)-frame_idx*(RAW_CHUNK if compress else CHUNK))
                on_payload(raw_len)
            if on_progress: on_progress()
            if due:
                await burst.flush()
    await burst.flush()
    await _wait_buffer(channel,window=window)
    channel.send(ctrl('manifest-end',sha256=digest))


async def send_shard(channel, store: Path, digest: str, size: int, on_progress=None,
                     *, pacer=None, on_bytes=None, on_payload=None, compress=False,
                     window: int = WINDOW):
    path = _blob_path(store,digest)
    # Detect poisoned/corrupt local store before emitting even a header.
    # Hashing a 64 MiB shard can block SCTP keepalives if executed on the
    # asyncio thread. Authentication/integrity stays mandatory, but runs offloop.
    if not await await_worker_boundary(asyncio.create_task(
            asyncio.to_thread(_check_object,path,digest,size))):
        raise PatchError('requested local shard absent/corrupted')
    await _wait_buffer(channel,window=window)
    channel.send(ctrl('shard-start',sha256=digest,size=size,
                      **({'codec':CODEC} if compress else {})))
    with path.open('rb',buffering=512*1024) as f:
        frame_idx=0
        burst=PayloadBurst(pacer, getattr(pacer, 'burst_bytes', SNAPSHOT_BURST))
        async with aclosing(_shard_frames(f,compress=compress)) as frames:
            async for piece, raw_len in frames:
                if pacer is None and frame_idx % 16 == 0:
                    await asyncio.sleep(0)
                frame_idx+=1
                if (frame_idx % 16 == 0 or
                        channel.readyState != 'open' or channel.bufferedAmount > window):
                    await paced_send_window(channel,pacer,window=window)
                channel.send(piece)
                due = burst.sent(len(piece))
                if on_bytes: on_bytes(len(piece))
                if on_payload: on_payload(raw_len)
                if on_progress: on_progress()
                if due:
                    await burst.flush()
        await burst.flush()
    await _wait_buffer(channel,window=window)
    channel.send(ctrl('shard-end',sha256=digest))


class ShardSession:
    """Synchronous ordered DataChannel receiver state machine; fake-channel testable."""
    def __init__(self, store: Path, recv_dir: Path, *, local_manifest: Path | None = None,
                 max_state_bytes: int = 32*1024**3, verifier=None,
                 require_model_match: bool = True, request_remote: bool = True,
                 defer_verify: bool = False, allow_delta_carrier: bool = False,
                 defer_scan: bool = False):
        self.store, self.recv_dir = Path(store),Path(recv_dir)
        self.defer_verify = bool(defer_verify)
        self.defer_scan = bool(defer_scan)
        self.max_state_bytes,self.verifier = max_state_bytes,verifier
        self.require_model_match = require_model_match
        self.request_remote = request_remote
        self.allow_delta_carrier = bool(allow_delta_carrier)
        self.local_data = (Path(local_manifest).read_bytes() if local_manifest else None)
        self.local_meta = (parse_manifest(self.local_data,max_state_bytes=max_state_bytes)
                           if self.local_data is not None else None)
        self.local_hash = hashlib.sha256(self.local_data).hexdigest() if self.local_data else None
        self.local_objects = shard_map(self.local_meta) if self.local_meta else {}
        self.remote_meta = None
        self.remote_hash = None
        self.remote_data = None
        self.received_manifest: Path | None = None
        self.remote_iterator = None
        self.outstanding: dict[str,int] = {}
        self.remote_complete = False
        self.acked_local = False
        self.reading = None
        self.head = None
        self.raw = None
        self.file = None
        self.part_path = None
        self.sha = None
        self.written = 0
        self.served = set()
        self.requested_shards: list[str] = []
        self.requested_payload_bytes = 0
        self.received_payload_bytes = 0
        self.reused_objects = 0
        self.received_objects = 0
        self.recv_dir.mkdir(parents=True,exist_ok=True)

    def close(self):
        from contextlib import ExitStack
        file,self.file=self.file,None
        part,self.part_path=self.part_path,None
        raw,self.raw=self.raw,None
        self.reading = None
        self.head = None
        self.sha = None
        self.written = 0
        self.remote_iterator = None
        self.outstanding.clear()
        if not self.remote_complete:
            self.remote_data = None
            self.remote_meta = None
            self.remote_hash = None
        with ExitStack() as cleanup:
            if raw is not None:cleanup.callback(raw.close)
            if part is not None:cleanup.callback(part.unlink,missing_ok=True)
            if file is not None:cleanup.callback(file.close)

    def _fill_requests(self):
        if self.remote_iterator is None:
            return self._finish_if_ready()
        if self.defer_scan:
            return []  # live link verifies cached shards off the RTC event loop
        missing = []
        while len(self.outstanding) < REQUEST_WINDOW:
            try:
                h, size = next(self.remote_iterator)
            except StopIteration:
                self.remote_iterator = None
                break
            if has_object(self.store,h,size):
                self.reused_objects += 1
                continue
            self.outstanding[h] = size
            self.requested_payload_bytes += size
            missing.append(h)
        if missing:
            return [ctrl('need',manifest=self.remote_hash,hashes=missing)]
        return self._finish_if_ready()

    def _finish_if_ready(self):
        if self.remote_meta is None or self.outstanding or self.remote_iterator is not None:
            return []
        if not self.remote_complete:
            # LiveSnapshotLink runs the final hash verification in a worker
            # thread: multi-GB synchronous hashing would stall all aiortc
            # callbacks, keepalives, and peer event processing.
            if self.defer_verify:
                return []
            verify_shards(self.remote_meta,self.store)
            path = self.recv_dir / f'{self.remote_hash}.fmanifest'
            _atomic_write(path,self.remote_data)
            self.received_manifest = path
            self.remote_complete = True
        return [ctrl('complete',manifest=self.remote_hash)]

    def feed(self, message: bytes | str) -> tuple[list[str],list[str]]:
        """Returns (control replies to send immediately, shard hashes to send)."""
        if isinstance(message,bytes):
            if self.reading is None or not 0 < len(message) <= CHUNK:
                raise PatchError('unsolicited shard binary data')
            if self.head.get('codec') == CODEC:
                message=decode_chunk(message)
            self.written += len(message)
            if self.written > self.head['size']:
                raise PatchError('incoming transfer larger than declared')
            self.sha.update(message)
            if self.reading == 'manifest':
                self.raw.write(message)
            else:
                self.file.write(message)
            return [],[]
        if not isinstance(message,str) or len(message) > CONTROL_LIMIT:
            raise PatchError('bad shard control frame')
        try:
            msg = json.loads(message)
        except ValueError as exc:
            raise PatchError('invalid control JSON') from exc
        if not isinstance(msg,dict) or type(msg.get('v')) is not int or msg['v'] != V:
            raise PatchError('incorrect shard protocol version')
        kind = msg.get('type')
        if kind == 'manifest-start':
            if self.reading is not None or self.remote_meta is not None:
                raise PatchError('duplicate/overlapping manifest')
            size, digest = msg.get('size'),_check_hash(msg.get('sha256'))
            if msg.get('codec') not in (None,CODEC):
                raise PatchError('unsupported manifest chunk codec')
            if type(size) is not int or not 0 < size <= MAX_SHARD_MANIFEST:
                raise PatchError('oversized manifest')
            if self.verifier is not None:
                self.verifier(msg)   # authenticate manifest bytes BEFORE trusting tensor metadata
            self.head = {'size':size,'sha256':digest,'codec':msg.get('codec')}
            self.reading = 'manifest'
            self.raw = io.BytesIO()
            self.written = 0
            self.sha = hashlib.sha256()
            return [],[]
        if kind == 'manifest-end':
            if self.reading != 'manifest' or msg.get('sha256') != self.head['sha256']:
                raise PatchError('invalid manifest end')
            if self.written != self.head['size'] or self.sha.hexdigest() != self.head['sha256']:
                raise PatchError('manifest hash/size mismatch')
            self.remote_data = self.raw.getvalue()
            self.raw.close()
            self.raw = None
            self.remote_meta = parse_manifest(self.remote_data,max_state_bytes=self.max_state_bytes)
            self.remote_hash = self.sha.hexdigest()
            if self.local_meta is not None and self.require_model_match:
                # A signed, transport-only delta carrier is not a model
                # checkpoint. Its actual parent/certification is validated by
                # the v2 quorum layer before model publication, never by a
                # superficial model_id match in this transport layer.
                carrier='kcia.delta.candidate.transport.v1'
                bypass=(self.allow_delta_carrier and carrier in
                        (self.local_meta['model_id'],self.remote_meta['model_id']))
                if not bypass:
                    for key in ('model_id','revision'):
                        if self.local_meta[key] != self.remote_meta[key]:
                            raise PatchError('incompatible peer state: '+key)
                if self.local_meta['peer_id'] == self.remote_meta['peer_id']:
                    raise PatchError('same peer_id on both P2P endpoints')
            self.reading = None
            self.raw = None
            self.head = None
            if not self.request_remote:
                # A send-only node may inspect the peer announcement but must
                # never fetch remote model bytes or falsely ACK receipt.
                return [],[]
            self.remote_iterator = iter(shard_map(self.remote_meta).items())
            return self._fill_requests(),[]
        if kind == 'need':
            if self.local_meta is None or self.acked_local or msg.get('manifest') != self.local_hash:
                raise PatchError('request for unknown local manifest')
            hashes = msg.get('hashes')
            if not isinstance(hashes,list) or not 1 <= len(hashes) <= REQUEST_WINDOW:
                raise PatchError('invalid shard request window')
            if any(not isinstance(h,str) for h in hashes):
                raise PatchError('invalid shard request hash')
            if len(set(hashes)) != len(hashes):
                raise PatchError('duplicate hashes in shard request')
            for h in hashes:
                if not isinstance(h,str) or h not in self.local_objects:
                    raise PatchError('request for foreign shard')
                if h in self.served:
                    raise PatchError('duplicate shard transfer request')
            self.served.update(hashes)
            self.requested_shards.extend(hashes)
            return [],hashes
        if kind == 'complete':
            if self.local_hash is None or msg.get('manifest') != self.local_hash:
                raise PatchError('unexpected shard completion ACK')
            self.acked_local = True
            return [],[]
        if kind == 'shard-start':
            if self.reading is not None or self.remote_meta is None or self.remote_complete:
                raise PatchError('unexpected shard start')
            digest, size = _check_hash(msg.get('sha256')),msg.get('size')
            if msg.get('codec') not in (None,CODEC):
                raise PatchError('unsupported shard chunk codec')
            if digest not in self.outstanding or type(size) is not int or self.outstanding[digest] != size:
                raise PatchError('unrequested shard or incorrect length')
            directory = _blob_path(self.store,digest).parent
            directory.mkdir(parents=True,exist_ok=True)
            fd, filename = tempfile.mkstemp(prefix='.incoming-',suffix='.part',dir=directory)
            self.part_path = Path(filename)
            self.file = os.fdopen(fd,'wb')
            self.reading = 'shard'
            self.head = {'size':size,'sha256':digest,'codec':msg.get('codec')}
            self.written = 0
            self.sha = hashlib.sha256()
            return [],[]
        if kind == 'shard-end':
            if self.reading != 'shard' or msg.get('sha256') != self.head['sha256']:
                raise PatchError('invalid shard end')
            if self.written != self.head['size'] or self.sha.hexdigest() != self.head['sha256']:
                raise PatchError('corrupted/incomplete incoming shard')
            self.file.close()
            self.file = None
            dest = _blob_path(self.store,self.head['sha256'])
            os.replace(self.part_path,dest)
            self.part_path = None
            del self.outstanding[self.head['sha256']]
            self.received_objects += 1
            self.received_payload_bytes += self.written
            self.reading = self.head = None
            self.sha = None
            return self._fill_requests(),[]
        raise PatchError('unrecognized shard control frame')


class ShardNode(PatchNode):
    def __init__(self, signal_url: str, room: str, token: str, *,
                 store: Path, recv_dir: Path, local_manifest: Path | None = None,
                 max_state_bytes: int = 32*1024**3, signer=None, verifier=None,
                 request_remote: bool = True):
        super().__init__(signal_url,room,token,max_bytes=max_state_bytes,
                         signer=signer,verifier=verifier)
        self.session = ShardSession(store,recv_dir,local_manifest=local_manifest,
                                    max_state_bytes=max_state_bytes,verifier=verifier,
                                    request_remote=request_remote)
        self.requests = asyncio.Queue(maxsize=REQUEST_WINDOW * 2)
        self.local_acked = asyncio.Event()
        self.failed = asyncio.Event()

    def _attach_channel(self,ch):
        if self._channel is ch:
            return
        if self._channel is not None:
            # This is a one-shot exchange, not the reconnectable live link.
            self.last_error = ConnectionError('shard channel replaced during one-shot exchange')
            self.failed.set()
            ch.close()
            return
        self._channel = ch
        opened_once = False

        @ch.on('open')
        def on_open():
            nonlocal opened_once
            if self._channel is not ch or opened_once:
                return
            opened_once = True
            self.connected.set()
            self._send_task = asyncio.create_task(self._sender())
            def on_sender_done(t):
                if not t.cancelled():
                    exc = t.exception()
                    if exc is not None:
                        self.last_error = detached_error(exc)
                        self.failed.set()
                        ch.close()
            self._send_task.add_done_callback(on_sender_done)

        @ch.on('close')
        def on_close():
            self.connected.clear()
            self.session.close()
            if not self.failed.is_set() and not self.stopped.is_set():
                self.last_error = ConnectionError('P2P channel closed before shard exchange completed')
                self.failed.set()
            if self._send_task:
                self._send_task.cancel()

        @ch.on('message')
        def on_message(msg):
            if self._channel is not ch or ch.readyState != 'open':
                return
            try:
                replies, asks = self.session.feed(msg)
                for reply in replies:
                    ch.send(reply)
                for digest in asks:
                    self.requests.put_nowait(digest)
                if self.session.received_manifest is not None and not self.incoming.full():
                    self.incoming.put_nowait(self.session.received_manifest)
                    # Ensure exactly one inbound completion event.
                    self.session.received_manifest = None
                if self.session.acked_local:
                    self.local_acked.set()
            except (PatchError, asyncio.QueueFull, OSError, ValueError) as exc:
                self.last_error = detached_error(exc)
                self.session.close()
                log.error('Shard transfer rejected: %s',exc)
                self.failed.set()
                ch.close()

        if ch.readyState == 'open':
            on_open()

    async def _sender(self):
        if self.session.local_data is not None:
            await send_manifest(self._channel,self.session.local_data,self.signer)
        while True:
            digest = await self.requests.get()
            try:
                await send_shard(self._channel,self.session.store,digest,
                                 self.session.local_objects[digest])
            finally:
                self.requests.task_done()


async def exchange_shards(node: ShardNode, *, receive: bool = True,
                          timeout: float = 3600) -> Path | None:
    """One connection, optionally send and/or receive a sharded model manifest."""
    if node.session.local_data is None and not receive:
        raise ValueError('exchange would neither send nor receive')
    task = asyncio.create_task(node.run())
    futures = []
    all_jobs = failure = None
    try:
        if receive:
            futures.append(asyncio.create_task(node.incoming.get()))
        if node.session.local_data is not None:
            futures.append(asyncio.create_task(node.local_acked.wait()))
        all_jobs = asyncio.gather(*futures)
        failure = asyncio.create_task(node.failed.wait())
        done, pending = await asyncio.wait((all_jobs,task,failure),timeout=timeout,
                                            return_when=asyncio.FIRST_COMPLETED)
        if failure in done and node.failed.is_set():
            raise (detached_error(node.last_error) if node.last_error is not None
                   else ConnectionError('shard protocol terminated'))
        if task in done:
            await task
            raise ConnectionError('WebRTC disconnected before shard sync completed')
        if all_jobs not in done:
            raise TimeoutError('shard sync timed out')
        results = all_jobs.result()
        # Completion ACK must flush before this one-shot peer closes transport.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + 15.0
        while (node._channel is not None and node._channel.readyState == 'open'
               and node._channel.bufferedAmount > 0 and loop.time() < deadline):
            await asyncio.sleep(.05)
        await asyncio.sleep(.2)
        return next((x for x in results if isinstance(x,Path)),None)
    finally:
        children = [task, *futures, *[x for x in (all_jobs, failure) if x is not None]]
        for child in children:
            if not child.done(): child.cancel()
        await asyncio.gather(*children, return_exceptions=True)
        node.session.close()
