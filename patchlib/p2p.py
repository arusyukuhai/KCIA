"""P2P transfer of .fpatch archives over aiortc DataChannel.

Mummy is only used for SDP / ICE signaling. Patch bytes go through DTLS/SCTP
end-to-end (direct ICE or TURN relay). aiortc currently uses complete SDP
rather than genuine outgoing Trickle ICE; browser peers can trickle to it.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import logging
import time
import secrets
import os
import tempfile
from contextlib import aclosing
from pathlib import Path

from .error_diagnostics import detached_error
from .core import MAX_PATCH, PatchError, decode_patch
from .state import inspect_state
from .transport_keepalive import signaling_keepalive
from .mps_runtime_v91 import await_worker_boundary
from .wire_chunks import CODEC, RAW_CHUNK, AdaptiveChunkEncoder, decode_chunk

log = logging.getLogger('kcia.p2p')
CHUNK = 16 * 1024
WINDOW = 256 * 1024
# Keep standalone PatchNode's legacy limit; authenticated ElasticNode uses a
# larger, separately bounded window to cover WAN RTT on live LoHA patches.
PATCH_BURST = 256 * 1024


def patch_window() -> int:
    """Bounded SCTP queue depth for regular signed LoHA updates (not snapshots)."""
    raw = os.environ.get('KCIA_PATCH_WINDOW_KIB', '2048')
    try:
        kib = int(raw)
        if not 256 <= kib <= 8192:
            raise ValueError('out of range')
    except ValueError as exc:
        raise ValueError('KCIA_PATCH_WINDOW_KIB must be 256..8192') from exc
    return kib * 1024


class PayloadBurst:
    """Record successful sends before any callback/await; pace in batches."""
    def __init__(self, pacer, burst=PATCH_BURST):
        self.pacer = pacer
        self.burst = burst
        self.pending = 0
        self.deadline = None
        self.charge = getattr(pacer, 'charge', None)
        self.pace_charged = getattr(pacer, 'pace_charged', None)

    def sent(self, size):
        if self.pacer is None:
            return False
        self.pending += size
        if self.charge is not None and self.pace_charged is not None:
            deadline = self.charge(size)
            self.deadline = deadline if self.deadline is None else max(self.deadline, deadline)
        return self.pending >= self.burst

    async def flush(self):
        if not self.pending:
            return
        size, deadline = self.pending, self.deadline
        self.pending, self.deadline = 0, None
        if deadline is not None:
            await self.pace_charged(size, deadline)
        else:
            await self.pacer.pace(size)


class BulkPacer:
    """Cooperative, bounded bandwidth pacing for large TURN/SCTP transfers.

    A limit on bufferedAmount alone is not a network rate limit: a healthy local
    SCTP queue can drain while the remote ICE consent requests are starved.
    Callers must yield at bounded intervals even when the send window is empty.
    """

    def __init__(self, mebibytes_per_second: float):
        rate=float(mebibytes_per_second)
        if not 0.125 <= rate <= 256.0:
            raise ValueError('bulk transfer rate must be 0.125..256 MiB/s')
        self.bytes_per_second=rate*1024*1024
        self.next_at=0.0

    async def pace(self, length: int):
        loop=asyncio.get_running_loop()
        now=loop.time()
        self.next_at=max(now,self.next_at)+length/self.bytes_per_second
        await asyncio.sleep(max(0.0,self.next_at-now))


class AdaptiveBulkPacer(BulkPacer):
    """AIMD pacing bounded by SCTP backpressure and an operator max rate.

    This is a conservative *application* congestion controller, NOT a
    replacement for SCTP congestion control. It keeps cooperative event-loop
    yields for ICE timers, increases slowly on a draining queue and reduces
    aggressively when bufferedAmount persists / flow-control waits occur.
    """
    def __init__(self, *, initial_mib=1.0, maximum_mib=16.0):
        super().__init__(min(initial_mib, maximum_mib))
        if not 0.5 <= maximum_mib <= 256.0:
            raise ValueError('adaptive maximum rate must be 0.5..256 MiB/s')
        self.max_bytes_per_second=maximum_mib*1024*1024
        self.min_bytes_per_second=.25*1024*1024
        self._last_change=0.0
        self._low_samples=0
        self._congestion_samples=0
        self.auto=True

    def feedback(self, *, buffered: int, waited: float, window: int = WINDOW):
        # Drain/backpressure feedback is not an RTT or a verified remote ACK.
        now=time.monotonic()
        if waited > .035 or buffered >= window * 2:
            self._congestion_samples += 1
            self._low_samples=0
        elif buffered <= window // 4 and waited < .005:
            self._low_samples += 1
            self._congestion_samples=0
        else:
            self._low_samples=0
            self._congestion_samples=0
        if now-self._last_change < 2.0:
            return
        if self._congestion_samples >= 2:
            self.bytes_per_second=max(self.min_bytes_per_second,self.bytes_per_second*.65)
            self._last_change=now
            self._congestion_samples=0
        elif self._low_samples >= 8:
            self.bytes_per_second=min(self.max_bytes_per_second,self.bytes_per_second*1.5)
            self._last_change=now
            self._low_samples=0


def bulk_rate(name: str, *, default: str | float = 'auto', initial_mib: float = 1.0,
              default_max_mib: float = 16.0) -> BulkPacer:
    """'auto' follows backpressure; a numeric env value keeps legacy fixed rate."""
    value=os.environ.get(name,str(default))
    if value.strip().lower() == 'auto':
        raw_max=os.environ.get('KCIA_BULK_RATE_MAX_MIB',str(default_max_mib))
        try:
            max_rate=float(raw_max)
            if not 0.5 <= max_rate <= 256.0:
                raise ValueError('out of range')
            return AdaptiveBulkPacer(initial_mib=min(initial_mib,max_rate),maximum_mib=max_rate)
        except ValueError as exc:
            raise ValueError(f'KCIA_BULK_RATE_MAX_MIB must be 0.5..256 MiB/s, got {raw_max!r}') from exc
    try:
        return BulkPacer(float(value))
    except ValueError as exc:
        raise ValueError(f'{name} must be auto or 0.125..256 MiB/s, got {value!r}') from exc


async def paced_send_window(channel, pacer=None, *, window: int = WINDOW):
    start=time.monotonic()
    before=channel.bufferedAmount
    await wait_send_window(channel,window=window)
    if pacer is not None and hasattr(pacer,'feedback'):
        pacer.feedback(buffered=max(before,channel.bufferedAmount),
                       waited=time.monotonic()-start,window=window)


async def wait_send_window(channel, *, stall_seconds: float = 45.0,
                           window: int = WINDOW):
    """Event-driven SCTP flow control, with bounded fallback polling.

    Older aiortc / fake channels may not emit bufferedamountlow; in that case
    poll at 2ms instead of the former 15ms. Do not busy-spin, retain a hard
    no-progress deadline, and unregister transient callbacks on cancellation.
    """
    if not WINDOW <= window <= 16 * 1024 * 1024:
        raise ValueError('SCTP send window outside safe limits')
    previous=None
    deadline=time.monotonic()+stall_seconds
    while channel.readyState == 'open' and channel.bufferedAmount > window:
        remaining=channel.bufferedAmount
        if previous is None or remaining < previous:
            deadline=time.monotonic()+stall_seconds
        if time.monotonic()>=deadline:
            raise TimeoutError('SCTP send buffer stalled; reconnect transport')
        previous=remaining
        # aiortc's bufferedamountlow signal avoids 15ms fixed sleeps during
        # normal high-bandwidth transfers. The fallback also works on test
        # channels without a pyee event emitter.
        signal=asyncio.Event()
        callback=signal.set
        subscribed=False
        try:
            if hasattr(channel,'once') and hasattr(channel,'remove_listener'):
                try:
                    # Wake at the *actual* send window, not half of it.
                    # The old 128-KiB threshold unnecessarily delayed a
                    # healthy channel that had already drained below 256 KiB.
                    threshold = min(window, remaining - 1)
                    channel.bufferedAmountLowThreshold=threshold
                    channel.once('bufferedamountlow',callback)
                    subscribed=True
                except (AttributeError,ValueError,RuntimeError):
                    subscribed=False
            if subscribed:
                if channel.readyState!='open' or channel.bufferedAmount<=window:
                    continue
                try:
                    await asyncio.wait_for(signal.wait(),timeout=.25)
                except asyncio.TimeoutError:
                    pass
            else:
                await asyncio.sleep(.002)
        finally:
            if subscribed:
                try: channel.remove_listener('bufferedamountlow',callback)
                except (AttributeError,ValueError,RuntimeError,KeyError): pass
    if channel.readyState!='open':
        raise ConnectionError('DataChannel closed during transfer')


class FrameReceiver:
    """At most one incoming patch at a time; bounded by max_bytes."""
    def __init__(self, max_bytes: int = MAX_PATCH, verifier=None, *, receive_budget=None):
        from .large_event_budget_v15020 import event_limit_bytes
        self.max_bytes = event_limit_bytes(0) if max_bytes is None else max_bytes
        self.verifier = verifier
        self.receive_budget = receive_budget
        self._reservation = 0
        self._discard = False
        self._last_progress = 0.0
        self.head: dict | None = None
        # BytesIO.getvalue() can expose a complete immutable bytes payload
        # without the additional full-size bytes(bytearray) allocation.  A
        # 158-MiB signed patch used to peak near 2x its received payload size.
        self.data = io.BytesIO()
        self.received = 0
        self._digest = hashlib.sha256()

    def _release_reservation(self):
        if self._reservation:
            self.receive_budget.release(self._reservation)
            self._reservation = 0

    def expire_idle(self, now: float, timeout: float = 120.0) -> bool:
        """Discard a stalled body but keep frame boundaries until END."""
        if not self._reservation or now - self._last_progress < timeout:
            return False
        self.data.close()
        self._release_reservation()
        self._discard = True
        self.receive_budget.expired += 1
        return True

    def close(self):
        """Release a partially received large signed event on RTC retirement.

        The old RTC channel can remain referenced by aiortc listeners while
        ICE/DTLS shut down.  Its BytesIO must not pin hundreds of MiB until
        those references are eventually garbage-collected.
        """
        self.data.close()
        self._release_reservation()
        self._discard = False
        self._last_progress = 0.0
        self.data = io.BytesIO()
        self.head = None
        self.received = 0
        self._digest = hashlib.sha256()

    def feed(self, message: str | bytes) -> bytes | None:
        if isinstance(message, str):
            # A data frame must not smuggle an unbounded JSON allocation into
            # aiortc's synchronous callback; legitimate START/END fit easily.
            if len(message) > 4096:
                raise PatchError('oversized patch transfer control frame')
            try:
                msg = json.loads(message)
            except (ValueError, TypeError) as exc:
                raise PatchError('invalid frame JSON') from exc
            if not isinstance(msg, dict) or msg.get('v') != 1:
                raise PatchError('invalid frame version')
            if msg.get('type') == 'start':
                if self.head is not None:
                    raise PatchError('overlapping patch transmissions')
                size, digest = msg.get('size'), msg.get('sha256')
                if msg.get('codec') not in (None, CODEC):
                    raise PatchError('unsupported patch wire compression')
                if type(size) is not int or not 0 < size <= self.max_bytes:
                    raise PatchError('invalid patch size')
                if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                    raise PatchError('invalid checksum')
                if self.verifier is not None:
                    self.verifier(msg)
                # Authenticate START before allowing it to claim shared RAM.
                self._discard = False
                if self.receive_budget is not None:
                    if self.receive_budget.reserve(size):
                        self._reservation = size
                    else:
                        # Do not reset the SCTP link for local memory pressure.
                        # Consume the bounded chunks and END without retaining
                        # the body; signed frontier/NEED repairs missed delivery.
                        self._discard = True
                self._last_progress = time.monotonic()
                self.head = msg
                self.data = io.BytesIO()
                self.received = 0
                self._digest = hashlib.sha256()
            elif msg.get('type') == 'end':
                if self.head is None or msg.get('id') != self.head.get('id'):
                    raise PatchError('invalid patch end marker')
                if self.received != self.head['size']:
                    raise PatchError('truncated patch')
                if self._digest.hexdigest() != self.head['sha256']:
                    raise PatchError('checksum mismatch')
                result = None if self._discard else self.data.getvalue()
                # ElasticNode admits the returned wire into its shared-budget
                # queue synchronously, with no event-loop yield in between.
                self.close()
                return result
            else:
                raise PatchError('unknown frame type')
        elif isinstance(message, bytes):
            if self.head is None or not message or len(message) > CHUNK:
                raise PatchError('unexpected binary patch frame')
            raw=decode_chunk(message) if self.head.get('codec') == CODEC else message
            if self.received + len(raw) > self.head['size']:
                raise PatchError('decompressed patch exceeds announced size')
            if not self._discard:
                self.data.write(raw)
            self.received += len(raw)
            self._digest.update(raw)
            self._last_progress = time.monotonic()
        else:
            raise PatchError('invalid message data type')
        return None


# One prefetched batch is at most 64 transport frames (~1 MiB). This is
# deliberately bounded: large FPEL patches can exceed 150 MiB, and preparing
# their entire compressed representation before send would double peak memory.
_PATCH_ENCODE_BATCH = 64
_PATCH_ENCODE_OFFLOOP_MIN = 1024 * 1024


async def _patch_frames(data: bytes, *, compress: bool):
    """Produce byte-identical 16-KiB frames without blocking ICE consent timers.

    Large compressed updates use a one-batch lookahead: a background worker
    compresses the next 64 frames while SCTP drains the current 64. Only one
    worker touches AdaptiveChunkEncoder, preserving its state across batches.
    A cancelled send cancels / joins the lookahead; no unbounded task fanout.
    """
    block_size = RAW_CHUNK if compress else CHUNK
    if not compress or len(data) < _PATCH_ENCODE_OFFLOOP_MIN:
        encoder = AdaptiveChunkEncoder() if compress else None
        for start in range(0, len(data), block_size):
            raw = data[start:start+block_size]
            yield encoder.encode(raw) if encoder is not None else raw
        return

    encoder = AdaptiveChunkEncoder()
    batch_bytes = block_size * _PATCH_ENCODE_BATCH

    def make_batch(start: int) -> list[bytes]:
        end = min(start+batch_bytes, len(data))
        return [encoder.encode(data[pos:pos+block_size])
                for pos in range(start,end,block_size)]

    pending = asyncio.create_task(asyncio.to_thread(make_batch,0),
                                  name='kcia-patch-encode')
    try:
        for start in range(0, len(data), batch_bytes):
            frames = await await_worker_boundary(pending)
            next_start = start+batch_bytes
            pending = (asyncio.create_task(asyncio.to_thread(make_batch,next_start),
                                           name='kcia-patch-encode')
                       if next_start<len(data) else None)
            for frame in frames:
                yield frame
    finally:
        if pending is not None:
            # A cancelled to_thread future does not stop its compressor.
            # Drain the lookahead before releasing the owning wire's budget.
            await await_worker_boundary(asyncio.gather(pending, return_exceptions=True))


async def _enumerate_patch_frames(data: bytes, *, compress: bool):
    index = 0
    async with aclosing(_patch_frames(data,compress=compress)) as frames:
        async for chunk in frames:
            yield index, chunk
            index += 1


async def transmit(channel, data: bytes, max_bytes: int = MAX_PATCH, signer=None,
                   *, pacer=None, pause_when=None, compress=False,
                   known_digest: str | None = None, window: int = WINDOW):
    if max_bytes is None:
        from .large_event_budget_v15020 import event_limit_bytes
        max_bytes=event_limit_bytes(0)
    if not 0 < len(data) <= max_bytes:
        raise PatchError('patch too large')
    if not WINDOW <= window <= 8 * 1024 * 1024:
        raise ValueError('patch send window outside safe limits')
    patch_id = secrets.token_hex(12)
    # Large signed updates must not hash dozens of MiB synchronously on the
    # WebRTC event loop. Small controls can avoid a thread-hop.
    if known_digest is not None:
        # Used only by the trusted same-process SharedWire object. A received
        # frame still performs its own full independent SHA-256 verification.
        if (not isinstance(known_digest, str) or len(known_digest) != 64 or
                any(c not in '0123456789abcdef' for c in known_digest)):
            raise ValueError('invalid precomputed digest')
        digest = known_digest
    elif len(data) >= 1024 * 1024:
        digest = await await_worker_boundary(asyncio.create_task(
            asyncio.to_thread(lambda: hashlib.sha256(data).hexdigest())))
    else:
        digest = hashlib.sha256(data).hexdigest()
    head = {'v':1, 'type':'start', 'id':patch_id, 'size':len(data), 'sha256':digest}
    if compress:
        head['codec']=CODEC
    if signer is not None: head['sig'] = signer(len(data), digest)
    # A snapshot gets priority over a potentially 158 MiB signed patch.
    # Pausing between frames is safe: each patch DataChannel is ordered and
    # keeps its existing signed frame boundaries.
    async def defer_to_snapshot():
        while pause_when is not None and pause_when():
            if channel.readyState!='open':
                raise ConnectionError('patch channel closed while snapshot has priority')
            await asyncio.sleep(.05)

    await defer_to_snapshot()
    await paced_send_window(channel,pacer,window=window)
    channel.send(json.dumps(head))
    # Keep the 16 KiB wire frames / signed SHA unchanged. Unlike v150.17,
    # avoid a timer + SCTP window await on EACH frame. Yield every 16 frames
    # (<=256 KiB) and pace a batch of physical encoded bytes instead.
    # A live snapshot may preempt the transfer at ANY frame boundary.
    sent_payload=0
    burst=PayloadBurst(pacer)
    async with aclosing(_enumerate_patch_frames(data, compress=compress)) as frames:
        async for frame_idx, chunk in frames:
            if frame_idx % 16 == 0:
                await asyncio.sleep(0)  # ICE, DTLS, signed heartbeats and UI
            await defer_to_snapshot()
            # Check each frame against the hard bound but only wait when full,
            # otherwise re-evaluate adaptive feedback at a cooperative yield.
            if (frame_idx % 16 == 0 or channel.readyState != 'open'
                    or channel.bufferedAmount > window):
                await paced_send_window(channel,pacer,window=window)
            channel.send(chunk)
            sent_payload+=len(chunk)
            if burst.sent(len(chunk)):
                await burst.flush()
    await burst.flush()
    await defer_to_snapshot()
    await paced_send_window(channel,pacer,window=window)
    channel.send(json.dumps({'v':1,'type':'end','id':patch_id}))
    return sent_payload


async def transmit_file(channel, path: Path, max_bytes: int, signer=None, *, pacer=None):
    """Stream a multi-GB snapshot from disk (two read passes, bounded memory)."""
    path = Path(path)
    size = path.stat().st_size
    if not 0 < size <= max_bytes:
        raise PatchError('state archive is too large')
    def digest_file():
        checksum = hashlib.sha256()
        with path.open('rb') as fp:
            for chunk in iter(lambda: fp.read(1024*1024), b''):
                checksum.update(chunk)
        return checksum.hexdigest()
    digest=await await_worker_boundary(asyncio.create_task(asyncio.to_thread(digest_file)))
    head = {'v':1,'type':'start','id':secrets.token_hex(12), 'size':size,
            'sha256':digest}
    if signer is not None: head['sig'] = signer(size, head['sha256'])
    await wait_send_window(channel)
    channel.send(json.dumps(head))
    burst=PayloadBurst(pacer)
    with path.open('rb') as fp:
        frame_idx = 0
        while chunk := fp.read(CHUNK):
            if frame_idx % 16 == 0:
                await asyncio.sleep(0)
                await paced_send_window(channel,pacer)
            elif channel.readyState != 'open' or channel.bufferedAmount > WINDOW:
                await paced_send_window(channel,pacer)
            channel.send(chunk)
            frame_idx += 1
            if burst.sent(len(chunk)):
                await burst.flush()
    await burst.flush()
    await wait_send_window(channel)
    channel.send(json.dumps({'v':1,'type':'end','id':head['id']}))


class DiskFrameReceiver:
    """Receive complete .fstate archives to disk, never buffer model in RAM."""
    def __init__(self, dest: Path, max_bytes: int, verifier=None):
        self.dest, self.max_bytes, self.verifier = Path(dest), max_bytes, verifier
        self.dest.mkdir(parents=True, exist_ok=True)
        self.head = None
        self.handle = None
        self.path = None
        self.sha = hashlib.sha256()
        self.written = 0

    def close(self):
        handle,self.handle=self.handle,None
        path,self.path=self.path,None
        self.head = None
        try:
            if handle is not None:handle.close()
        finally:
            if path is not None:path.unlink(missing_ok=True)

    def feed(self, message: str | bytes) -> Path | None:
        try:
            if isinstance(message, str):
                if len(message) > 4096:
                    raise PatchError('oversized transfer control frame')
                frame = json.loads(message)
                if not isinstance(frame,dict) or frame.get('v') != 1:
                    raise PatchError('invalid transfer frame')
                if frame.get('type') == 'start':
                    if self.head is not None: raise PatchError('overlapping state transfers')
                    size, digest = frame.get('size'),frame.get('sha256')
                    if type(size) is not int or not 0 < size <= self.max_bytes:
                        raise PatchError('invalid state size')
                    if not isinstance(digest,str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                        raise PatchError('invalid state digest')
                    if self.verifier is not None: self.verifier(frame)
                    fd, filename = tempfile.mkstemp(prefix='.incoming-', suffix='.part', dir=self.dest)
                    self.path = Path(filename)
                    self.handle = os.fdopen(fd,'wb')
                    self.head = frame
                    self.sha = hashlib.sha256(); self.written = 0
                elif frame.get('type') == 'end':
                    if self.head is None or frame.get('id') != self.head.get('id'):
                        raise PatchError('bad state end marker')
                    self.handle.close(); self.handle = None
                    if self.written != self.head['size'] or self.sha.hexdigest() != self.head['sha256']:
                        raise PatchError('state transfer checksum/size mismatch')
                    meta = inspect_state(self.path, max_bytes=self.max_bytes)
                    path = self.dest / f"{meta['peer_id']}_{meta['seq']}_{self.head['sha256'][:16]}.fstate"
                    os.replace(self.path,path)
                    self.path = None; self.head = None
                    return path
                else:
                    raise PatchError('unknown state frame')
            elif isinstance(message, bytes):
                if self.head is None or not message or len(message) > CHUNK:
                    raise PatchError('unexpected state data')
                self.written += len(message)
                if self.written > self.head['size']:
                    raise PatchError('state exceeds declared size')
                self.handle.write(message)
                self.sha.update(message)
            else:
                raise PatchError('unexpected data type')
            return None
        except Exception:
            self.close()
            raise


def _relay_only_sdp(sdp: str) -> str:
    """Send only TURN relay candidates; fail closed when TURN allocation failed.

    aiortc gathers a complete SDP (no outbound Trickle ICE). Filtering the
    advertised candidates on BOTH endpoints makes direct ICE impossible to
    select without a TURN relay. The standard path remains unchanged.
    """
    lines = sdp.splitlines(keepends=True)
    relay = [line for line in lines
             if line.startswith('a=candidate:') and ' typ relay' in line]
    if not relay:
        raise ConnectionError('TURN-only mode: no relay ICE candidates were gathered')
    return ''.join(line for line in lines
                   if not line.startswith('a=candidate:') or ' typ relay' in line)



def _select_turn_transport(ice_servers: list, transport: str) -> list:
    """Select one advertised TURN transport for aioice/aiortc.

    aiortc chooses the first TURN URL and does NOT automatically try the
    second on failure. Keep the default unchanged, but allow TCP-only
    allocation (e.g. Colab where outgoing UDP is unavailable).
    """
    if transport not in ("auto", "udp", "tcp"):
        raise ValueError("KCIA_TURN_TRANSPORT must be auto, udp, or tcp")
    if transport == "auto":
        return ice_servers
    selected = []
    found = False
    for raw in ice_servers:
        if not isinstance(raw, dict):
            continue
        old_urls = raw.get("urls", [])
        urls = [old_urls] if isinstance(old_urls, str) else old_urls
        if not isinstance(urls, list):
            continue
        chosen = []
        for u in urls:
            if not isinstance(u, str):
                continue
            if u.startswith(("stun:", "stuns:")):
                chosen.append(u)
            elif u.startswith("turn:"):
                actual = "tcp" if "?transport=tcp" in u else "udp"
                if actual == transport:
                    chosen.append(u)
                    found = True
            elif u.startswith("turns:") and transport == "tcp":
                chosen.append(u)
                found = True
        if chosen:
            selected.append({**raw, "urls": chosen})
    if not found:
        raise ConnectionError(f"signaling server did not advertise TURN/{transport}")
    return selected

class PatchNode:
    def __init__(self, signal_url: str, room: str, token: str = '', *,
                 max_bytes: int = MAX_PATCH, turn_only: bool = False,
                 state_dir: Path | None = None, signer=None, verifier=None,
                 turn_transport: str | None = None):
        if not (16 <= len(room) <= 64) or not all(c.isalnum() and c.isascii() or c in '_-' for c in room):
            raise ValueError('room must be 16-64 ASCII alphanumeric/_/- characters')
        if not signal_url.startswith(('wss://','ws://')):
            raise ValueError('signaling URL must be ws:// or wss://')
        self.url, self.room, self.token = signal_url, room, token
        from .large_event_budget_v15020 import event_limit_bytes
        self.max_bytes = event_limit_bytes(0) if max_bytes is None else max_bytes
        # WAN pilot can require relay candidates without changing the shared
        # train-live CLI. Keep the normal P2P path unchanged unless explicitly
        # requested. Invalid values fail closed rather than silently using a
        # different transport from the one being diagnosed.
        relay_flag = os.environ.get('KCIA_FORCE_TURN_RELAY', '0').strip().lower()
        if relay_flag not in ('0', '1', 'false', 'true'):
            raise ValueError('KCIA_FORCE_TURN_RELAY must be 0/1 or false/true')
        self.turn_only = bool(turn_only) or relay_flag in ('1', 'true')
        # Set KCIA_TURN_TRANSPORT=tcp on restricted networks such as Colab.
        # 'auto' preserves the existing advertised server order.
        self.turn_transport = (turn_transport if turn_transport is not None else
                               os.environ.get("KCIA_TURN_TRANSPORT", "auto")).lower()
        if self.turn_transport not in ("auto", "udp", "tcp"):
            raise ValueError("turn_transport must be auto, udp, or tcp")
        self.state_dir = Path(state_dir) if state_dir is not None else None
        self.signer, self.verifier = signer, verifier
        self.outgoing: asyncio.Queue[bytes | Path] = asyncio.Queue(maxsize=1)
        self.incoming: asyncio.Queue[bytes | Path] = asyncio.Queue(maxsize=8)
        self.connected = asyncio.Event()
        # A closed SCTP channel must wake the signaling loop immediately.
        # Otherwise ws.recv() can keep the old peer task alive for 120 seconds.
        self.link_closed = asyncio.Event()
        self.stopped = asyncio.Event()
        self.protocol_failure = asyncio.Event()
        self.last_error: Exception | None = None
        self._channel = None
        self._framer = None
        self._send_task = None
        self._retired_base_sends=set()
        self.sent = asyncio.Event()
        # Observable finite-state negotiation. A slow ICE gather is not a dead link.
        self.phase = 'created'
        self.phase_since = time.monotonic()
        self.role = None
        self.rtc_state = 'new'
        self.ice_state = 'new'

    def set_phase(self, phase: str):
        if phase != self.phase:
            self.phase = phase
            self.phase_since = time.monotonic()
            log.info('P2P room=%s phase=%s role=%s ice=%s rtc=%s',
                     self.room, phase, self.role, self.ice_state, self.rtc_state)

    def publish(self, data: bytes) -> None:
        """Keep only newest complete snapshot; avoids unbounded send queues."""
        if len(data) > self.max_bytes:
            raise PatchError('patch exceeds configured limit')
        if self.outgoing.full():
            try: self.outgoing.get_nowait()
            except asyncio.QueueEmpty: pass
        self.outgoing.put_nowait(data)

    def publish_file(self, path: Path) -> None:
        if self.state_dir is None:
            raise ValueError('publish_file requires state transfer mode')
        path = Path(path)
        inspect_state(path, max_bytes=self.max_bytes)
        if path.stat().st_size > self.max_bytes:
            raise PatchError('state archive exceeds transfer cap')
        if self.outgoing.full():
            try: self.outgoing.get_nowait()
            except asyncio.QueueEmpty: pass
        self.outgoing.put_nowait(path)

    async def _pump(self):
        channel=self._channel
        while self._channel is channel and channel.readyState=='open':
            data = await self.outgoing.get()
            self.sent.clear()
            try:
                if isinstance(data, Path):
                    await transmit_file(channel, data, max_bytes=self.max_bytes, signer=self.signer)
                    log.info('P2P state archive sent: %s', data)
                else:
                    await transmit(channel, data, max_bytes=self.max_bytes, signer=self.signer)
                    log.info('P2P patch sent (%s bytes)', len(data))
                if self._channel is channel:
                    self.sent.set()
            except (asyncio.CancelledError, ConnectionError, TimeoutError):
                # A transport may disappear while a signed update is in the
                # SCTP buffer. Put it back for the next attachment if space is
                # available; journal frontier repair is the durable fallback.
                if not self.outgoing.full():
                    self.outgoing.put_nowait(data)
                raise

    def _cancel_base_send(self):
        task,self._send_task=self._send_task,None
        if task is None:
            return
        self._retired_base_sends.add(task)
        def finished(done):
            self._retired_base_sends.discard(done)
            if not done.cancelled():
                done.exception()
        task.add_done_callback(finished)
        if not task.done():
            task.cancel()

    def _attach_channel(self, ch):
        if self.stopped.is_set():
            ch.close()
            return
        if self._channel is ch:
            return
        previous=self._channel
        if self._channel is not ch:
            self.connected.clear()
            self._cancel_base_send()
            # The retired DataChannel may never emit its close callback once
            # replaced. Do not leak an unfinished .incoming-*.part snapshot.
            if self._framer is not None:
                self._framer.close()
        self._channel = ch
        if previous is not None and previous.readyState!='closed':
            previous.close()
        self.link_closed.clear()
        opened_once = False
        framer = (DiskFrameReceiver(self.state_dir,self.max_bytes,self.verifier)
                  if self.state_dir is not None
                  else FrameReceiver(self.max_bytes,self.verifier))
        self._framer = framer

        @ch.on('open')
        def on_open():
            nonlocal opened_once
            if self._channel is not ch or opened_once or self.stopped.is_set() or ch.readyState!='open':
                return
            opened_once=True
            self.connected.set()
            log.info('WebRTC DataChannel open')
            self._send_task = asyncio.create_task(self._pump())

        @ch.on('close')
        def on_close():
            if self._channel is not ch:
                return
            framer.close()
            self.connected.clear()
            self.link_closed.set()
            if self.last_error is None:
                self.last_error=ConnectionError('patch DataChannel closed')
            self._cancel_base_send()

        @ch.on('message')
        def on_message(message):
            # A callback queued by an obsolete channel can run after the new
            # one opened. It must not deliver stale frames into a fresh link.
            if self._channel is not ch or self.stopped.is_set() or ch.readyState != 'open':
                return
            try:
                result = framer.feed(message)
                if result is not None:
                    # Validate the outer archive before admitting it.
                    if self.state_dir is None:
                        decode_patch(result, self.max_bytes)
                    self.incoming.put_nowait(result)
                    log.info('P2P %s received', 'state' if self.state_dir else 'patch')
            except (PatchError, asyncio.QueueFull, ValueError, OSError) as e:
                # A malformed or rejected multi-MiB transfer must release
                # its partial BytesIO immediately, even if the link survives.
                framer.close()
                self.last_error = detached_error(e)
                log.warning('Rejected incoming patch: %s', e)

        # Remote-created aiortc channels are often already open here; no
        # second 'open' event is emitted after we install listeners.
        if ch.readyState == 'open':
            on_open()

    async def run(self):
        # Lazy dependencies: standalone math/test code doesn't need aiortc.
        import websockets
        from aiortc import (RTCPeerConnection, RTCSessionDescription,
                            RTCConfiguration, RTCIceServer)
        from aiortc.sdp import candidate_from_sdp

        pc = None
        try:
            self.set_phase('signaling-connect')
            async with websockets.connect(self.url, user_agent_header="KCIA-WAN-Client/1.0", max_size=200_000,
                                          open_timeout=10, close_timeout=4,
                                          **signaling_keepalive(self.url)) as ws:
                self.set_phase('signaling-join')
                await ws.send(json.dumps({'type':'join','mode':'p2p','room':self.room,'token':self.token}))
                first = json.loads(await asyncio.wait_for(ws.recv(), timeout=15))
                if first.get('type') != 'joined':
                    raise ConnectionError('join failed: '+str(first))
                servers = []
                raw_ice_servers = first.get('iceServers', [])
                if not isinstance(raw_ice_servers, list):
                    raise ConnectionError('signaling server provided invalid iceServers')
                raw_ice_servers = _select_turn_transport(raw_ice_servers, self.turn_transport)
                log.info('P2P ICE TURN transport=%s relay_only=%s room=%s',
                         self.turn_transport, self.turn_only, self.room)
                for raw in raw_ice_servers:
                    urls = raw.get('urls', [])
                    if isinstance(urls, str): urls = [urls]
                    servers.append(RTCIceServer(urls=urls, username=raw.get('username'),
                                                credential=raw.get('credential')))
                pc = RTCPeerConnection(configuration=RTCConfiguration(iceServers=servers))
                from .negotiation_guard import NegotiationGuard
                role = first['role']
                negotiation=NegotiationGuard(role)
                self.role = role
                self.set_phase('waiting-offer' if role == 'answerer' else 'waiting-peer')

                @pc.on('iceconnectionstatechange')
                async def ice_change():
                    self.ice_state = pc.iceConnectionState
                    log.info('P2P room=%s ICE=%s role=%s', self.room, self.ice_state, role)

                def attach_channel(ch):
                    self._attach_channel(ch)

                @pc.on('datachannel')
                def datachannel(ch):
                    if self.stopped.is_set():
                        ch.close()
                        return
                    if ch.label == 'kcia-patch':
                        attach_channel(ch)
                    elif ch.label == 'kcia-state' and hasattr(self, '_attach_extra_channel'):
                        self._attach_extra_channel(ch)
                    elif ch.label == 'kcia-genesis' and hasattr(self, '_attach_genesis_channel'):
                        self._attach_genesis_channel(ch)
                    else:
                        ch.close()

                @pc.on('connectionstatechange')
                async def connection_change():
                    if self.stopped.is_set():
                        return
                    self.rtc_state = pc.connectionState
                    log.info('P2P room=%s ICE/DTLS=%s role=%s', self.room, self.rtc_state, role)
                    if pc.connectionState == 'connected':
                        self.set_phase('rtc-connected')
                    if pc.connectionState == 'failed':
                        # The recv loop wakes within one second and owns
                        # connection teardown. Never re-close the WebSocket
                        # from a late callback on an already-closed aiortc pc.
                        if not self.protocol_failure.is_set():
                            self.last_error=ConnectionError('ICE/DTLS failed')
                        self.link_closed.set()

                async def signal(message):
                    await ws.send(json.dumps(message))

                offer_sent = False
                async def offer():
                    nonlocal offer_sent
                    if offer_sent:
                        return
                    offer_sent = True
                    self.set_phase('gathering-offer')
                    await pc.setLocalDescription(await pc.createOffer())
                    # aiortc gathers all candidates into localDescription.sdp;
                    # this is compatible with Mummy and browser Trickle ICE.
                    self.set_phase('offer-sent')
                    await signal({'type':'offer','sdp':(_relay_only_sdp(pc.localDescription.sdp)
                                                       if self.turn_only else pc.localDescription.sdp)})

                if role == 'initiator':
                    attach_channel(pc.createDataChannel('kcia-patch', ordered=True))
                    if hasattr(self, '_attach_extra_channel'):
                        self._attach_extra_channel(pc.createDataChannel('kcia-state', ordered=True))
                    if hasattr(self, '_attach_genesis_channel') and getattr(self,'bootstrap_manifest',None):
                        self._attach_genesis_channel(pc.createDataChannel('kcia-genesis', ordered=True))

                peer_left = False
                last_signal_ping=time.monotonic()
                try:
                    while True:
                        if self.link_closed.is_set():
                            raise ConnectionError('P2P DataChannel closed; retrying transport')
                        if self.protocol_failure.is_set():
                            raise ConnectionError('signed peer handshake failed: '+str(self.last_error))
                        if time.monotonic()-last_signal_ping>=30.0:
                            # Application-level ping avoids relying on pong
                            # timeouts delayed by competing GPU/CPU workers.
                            await ws.send('{"type":"ping"}')
                            last_signal_ping=time.monotonic()
                        try:
                            raw = await asyncio.wait_for(ws.recv(),timeout=1.0)
                        except asyncio.TimeoutError:
                            continue
                        msg = json.loads(raw)
                        kind = msg.get('type')
                        if kind == 'peer-joined' and role == 'initiator':
                            await offer()
                        elif kind == 'offer' and role == 'answerer':
                            if not negotiation.accept_offer(pc.signalingState):
                                log.debug('ignored duplicate or stale SDP offer room=%s state=%s',self.room,pc.signalingState)
                                continue
                            self.set_phase('answering-offer')
                            await pc.setRemoteDescription(RTCSessionDescription(sdp=msg['sdp'], type='offer'))
                            for cand in negotiation.release(): await pc.addIceCandidate(cand)
                            await pc.setLocalDescription(await pc.createAnswer())
                            self.set_phase('answer-sent')
                            await signal({'type':'answer', 'sdp':(_relay_only_sdp(pc.localDescription.sdp)
                                                                      if self.turn_only else pc.localDescription.sdp)})
                        elif kind == 'answer' and role == 'initiator':
                            if not negotiation.accept_answer(pc.signalingState):
                                log.debug('ignored duplicate or stale SDP answer room=%s state=%s',self.room,pc.signalingState)
                                continue
                            self.set_phase('processing-answer')
                            await pc.setRemoteDescription(RTCSessionDescription(sdp=msg['sdp'], type='answer'))
                            for cand in negotiation.release(): await pc.addIceCandidate(cand)
                        elif kind == 'candidate':
                            if msg.get('candidate') is None:
                                candidate = None
                            else:
                                info = msg['candidate']
                                line = info.get('candidate', '')
                                if not line: continue
                                candidate = candidate_from_sdp(line.removeprefix('candidate:'))
                                candidate.sdpMid = info.get('sdpMid')
                                candidate.sdpMLineIndex = info.get('sdpMLineIndex')
                            key=json.dumps(msg.get('candidate'),sort_keys=True,separators=(',',':'))
                            decision=negotiation.push_candidate(key,candidate,pc.remoteDescription is not None)
                            if decision is True:
                                await pc.addIceCandidate(candidate)
                        elif kind == 'peer-left':
                            # Losing signaling does not necessarily terminate an
                            # already established direct transport; preserve it.
                            log.warning('P2P signaling peer-left room=%s channel_open=%s',
                                        self.room, self.connected.is_set())
                            peer_left = True
                            break
                        elif kind == 'error':
                            raise ConnectionError(msg.get('message', 'signaling error'))
                except (websockets.exceptions.ConnectionClosed, OSError):
                    if not self.connected.is_set():
                        raise
                # Once ICE/DTLS is established, signaling is no longer required.
                # Continue over the already-open SCTP DataChannel in emergency.
                if self.connected.is_set():
                    log.warning("Signaling unavailable; retaining live WebRTC DataChannel")
                    while self.connected.is_set():
                        if self.protocol_failure.is_set():
                            raise ConnectionError('signed peer handshake failed: '+str(self.last_error))
                        if self.link_closed.is_set():
                            raise ConnectionError('P2P DataChannel closed after signaling outage')
                        # Wake immediately on DataChannel closure instead of
                        # polling every 500ms (critical in stop/resume races).
                        try:
                            await asyncio.wait_for(self.link_closed.wait(),timeout=1.0)
                        except asyncio.TimeoutError:
                            pass
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Keep the original authenticated-control error, not the later
            # generic "signaling aborted" wrapper, for GUI diagnostics.
            if not self.protocol_failure.is_set() or self.last_error is None:
                self.last_error = detached_error(exc)
            log.error('WebRTC link failure room=%s role=%s phase=%s ice=%s rtc=%s: %s: %s',
                      self.room,self.role,self.phase,self.ice_state,self.rtc_state,
                      type(exc).__name__,exc)
            self.set_phase('error')
            raise
        finally:
            self.connected.clear()
            self.stopped.set()
            # A spool close failure must not skip RTC/send-worker retirement.
            async def cleanup():
                try:
                    if self._framer is not None:
                        self._framer.close()
                finally:
                    self._cancel_base_send()
                    try:
                        if pc is not None:
                            await pc.close()
                    finally:
                        if self._retired_base_sends:
                            await asyncio.gather(*tuple(self._retired_base_sends),return_exceptions=True)
            await await_worker_boundary(asyncio.create_task(cleanup()))


async def exchange_file(node: PatchNode, source: Path | None, output_dir: Path, timeout: float = 120):
    """One-shot transfer; both peers optionally send their local snapshot."""
    mine = None
    if source is not None:
        with source.open('rb') as stream:
            size = os.fstat(stream.fileno()).st_size
            if size > node.max_bytes:
                raise PatchError('patch exceeds configured limit')
            data = stream.read(size + 1)
        if len(data) != size:
            raise PatchError('patch changed while reading')
        mine, _ = decode_patch(data, node.max_bytes)
        del _
        node.publish(data)
        del data
    task = asyncio.create_task(node.run())
    receive = asyncio.create_task(node.incoming.get())
    try:
        done, _ = await asyncio.wait((receive, task), timeout=timeout,
                                     return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            await task
            raise ConnectionError('WebRTC connection closed before receiving patch')
        if receive not in done:
            receive.cancel()
            raise TimeoutError('Timed out waiting for a P2P patch')
        result = receive.result()
        meta, _ = decode_patch(result, node.max_bytes)
        del _
        if source is not None:
            for field in ('model_id', 'revision', 'layout', 'kind', 'rank', 'alpha'):
                if mine.get(field) != meta.get(field):
                    raise PatchError('received patch incompatible: '+field)
            if mine.get('peer_id') == meta.get('peer_id'):
                raise PatchError('both peers use the same peer-id')
        output_dir.mkdir(parents=True, exist_ok=True)
        dest = output_dir / f"{meta['peer_id']}_{meta['seq']}.fpatch"
        dest.write_bytes(result)
        log.info('Saved validated remote patch: %s', dest)
        if source is not None:
            await asyncio.wait_for(node.sent.wait(), min(30.0, timeout))
            # Finish draining aiortc's SCTP send buffer before closing.
            deadline = asyncio.get_running_loop().time() + 10.0
            while node._channel is not None and node._channel.readyState == 'open' and node._channel.bufferedAmount > 0 and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.03)
        return dest
    finally:
        # A disconnected/timed-out exchange must not leave Queue.get alive.
        for child in (receive, task):
            if not child.done(): child.cancel()
        await asyncio.gather(receive, task, return_exceptions=True)


async def exchange_state(node: PatchNode, source: Path | None, timeout: float = 600):
    """P2P state transfer; node must be configured with state_dir."""
    if node.state_dir is None:
        raise ValueError('state node requires --recv-dir')
    source_meta = None
    if source is not None:
        source_meta = inspect_state(source, max_bytes=node.max_bytes)
        node.publish_file(source)
    task = asyncio.create_task(node.run())
    receive = asyncio.create_task(node.incoming.get())
    try:
        done,_ = await asyncio.wait((receive,task),timeout=timeout,return_when=asyncio.FIRST_COMPLETED)
        if task in done:
            await task
            raise ConnectionError('peer disconnected before state arrived')
        if receive not in done:
            receive.cancel()
            raise TimeoutError('timed out waiting for model state')
        result = receive.result()
        meta = inspect_state(result,max_bytes=node.max_bytes)
        if source_meta is not None:
            if any(source_meta[x] != meta[x] for x in ('model_id','revision')):
                result.unlink(missing_ok=True)
                raise PatchError('incoming state is for a different model/revision')
            if source_meta['peer_id'] == meta['peer_id']:
                result.unlink(missing_ok=True)
                raise PatchError('incoming state has same peer_id')
            await asyncio.wait_for(node.sent.wait(), min(timeout,120.0))
            loop = asyncio.get_running_loop()
            deadline = loop.time() + 30.0
            while node._channel is not None and node._channel.readyState == 'open' and node._channel.bufferedAmount > 0 and loop.time() < deadline:
                await asyncio.sleep(.05)
        return result
    finally:
        # A disconnected/timed-out exchange must not leave Queue.get alive.
        for child in (receive, task):
            if not child.done(): child.cancel()
        await asyncio.gather(receive, task, return_exceptions=True)
