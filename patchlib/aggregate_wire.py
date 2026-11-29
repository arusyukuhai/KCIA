"""Lossless multi-origin, signed-event aggregation for bounded P2P transport.

An aggregate is *not* an unauditable relay-authored sum. Each constituent
carries its original author's signed FPEL1 envelope; the receiving engine
checks every author's signature, checksum, genesis, sequence and tensor
bounds before applying the exact sum of previously unseen contributions.

The compressed frame saves repeated transport framing and redundant bytes,
not the information-theoretic cost of shipping all independently verifiable
contributions. Partial overlap is resolved at per-(origin,seq) granularity.
"""
from __future__ import annotations

import hashlib
import io
import struct
import zlib

from .core import PatchError

MAGIC = b'FPAG1\0'
HEADER = struct.Struct('!6sHII32s')
MAX_EVENTS = 8
MAX_EXPANSION = 8
MAX_RAW_BYTES = 64 * 1024 * 1024


def is_aggregate(wire: bytes) -> bool:
    return isinstance(wire, bytes) and wire.startswith(MAGIC)


def pack_aggregate(wires: list[bytes], *, max_bytes: int) -> bytes:
    """Emit one compressed transport frame with signed, independently auditable events."""
    if not 2 <= len(wires) <= MAX_EVENTS or not max_bytes > 0:
        raise ValueError('aggregate requires 2..8 events and a positive wire cap')
    if any(not isinstance(wire, bytes) or not wire.startswith(b'FPEL1\0')
           or not 0 < len(wire) <= max_bytes for wire in wires):
        raise PatchError('aggregate contains invalid/oversize event')
    # Bound memory BEFORE constructing the full concatenation.
    if sum(len(wire)+4 for wire in wires) > min(max_bytes * MAX_EVENTS, MAX_RAW_BYTES):
        raise PatchError('aggregate uncompressed limit exceeded')
    # Do not allow duplicate frames even before expensive cryptographic checks.
    if len({hashlib.sha256(wire).digest() for wire in wires}) != len(wires):
        raise PatchError('duplicate aggregate frame')
    # Stream the exact same length-prefixed raw format into the digest and
    # compressor. Do not create another full uncompressed copy of the events.
    digest = hashlib.sha256()
    compressor = zlib.compressobj(level=3)
    compressed = bytearray()
    raw_len = sum(len(wire)+4 for wire in wires)
    def feed(chunk):
        digest.update(chunk)
        compressed.extend(compressor.compress(chunk))
        if HEADER.size+len(compressed)>max_bytes:
            raise PatchError('aggregate transport cap exceeded')
    for wire in wires:
        feed(struct.pack('!I',len(wire)))
        view=memoryview(wire)
        for offset in range(0,len(view),256*1024):
            feed(view[offset:offset+256*1024])
    compressed.extend(compressor.flush())
    if HEADER.size+len(compressed)>max_bytes:
        raise PatchError('aggregate transport cap exceeded')
    return HEADER.pack(MAGIC,len(wires),raw_len,len(compressed),digest.digest())+compressed


def unpack_aggregate(wire: bytes, *, max_bytes: int) -> list[bytes]:
    """Bound compressed and decompressed size; never trust a relay's counts."""
    if not is_aggregate(wire):
        return [wire]
    if not isinstance(max_bytes, int) or max_bytes <= 0 or len(wire) > max_bytes or len(wire) <= HEADER.size:
        raise PatchError('invalid aggregate wire length')
    magic, n, raw_len, compressed_len, digest = HEADER.unpack_from(wire)
    if (magic != MAGIC or not 2 <= n <= MAX_EVENTS or
            compressed_len != len(wire) - HEADER.size or
            not 0 < raw_len <= min(max_bytes * MAX_EXPANSION, MAX_RAW_BYTES)):
        raise PatchError('invalid aggregate header')
    # Bound each decompression result and assemble individual immutable
    # envelopes, avoiding a full raw aggregate plus its constituent copies.
    # No event escapes until the full frame validates.
    decomp = zlib.decompressobj()
    checksum = hashlib.sha256()
    out = []
    seen = set()
    prefix = bytearray()
    event = None
    remaining = 0
    decoded = 0
    block = 256 * 1024

    def consume(chunk):
        nonlocal event, remaining, decoded
        decoded += len(chunk)
        if decoded > raw_len:
            raise PatchError('aggregate length/checksum mismatch')
        checksum.update(chunk)
        view = memoryview(chunk)
        pos = 0
        while pos < len(view):
            if event is None:
                if len(out) >= n:
                    raise PatchError('aggregate trailing bytes or duplicate events')
                take = min(4 - len(prefix), len(view) - pos)
                prefix.extend(view[pos:pos + take])
                pos += take
                if len(prefix) < 4:
                    continue
                remaining = struct.unpack('!I', prefix)[0]
                prefix.clear()
                if not 6 <= remaining <= min(max_bytes, raw_len):
                    raise PatchError('aggregate subevent exceeds bounds')
                event = io.BytesIO()
            take = min(remaining, len(view) - pos)
            event.write(view[pos:pos + take])
            pos += take
            remaining -= take
            if remaining == 0:
                part = event.getvalue()
                event.close()
                event = None
                if not part.startswith(b'FPEL1\0'):
                    raise PatchError('aggregate subevent lacks signed envelope')
                key = hashlib.sha256(part).digest()
                if key in seen:
                    raise PatchError('aggregate trailing bytes or duplicate events')
                seen.add(key)
                out.append(part)

    try:
        source = memoryview(wire)
        for offset in range(HEADER.size, len(wire), block):
            data = source[offset:offset + block]
            while data:
                chunk = decomp.decompress(data, min(block, raw_len - decoded + 1))
                consume(chunk)
                if decomp.unused_data:
                    raise PatchError('aggregate stream not terminated cleanly')
                data = decomp.unconsumed_tail
        if not decomp.eof or decomp.unused_data or decomp.unconsumed_tail:
            raise PatchError('aggregate stream not terminated cleanly')
        if decoded != raw_len or checksum.digest() != digest:
            raise PatchError('aggregate length/checksum mismatch')
        if event is not None or prefix or len(out) != n:
            raise PatchError('truncated aggregate index or subevent')
        return out
    except zlib.error as exc:
        raise PatchError('invalid aggregate compression') from exc
    finally:
        if event is not None:
            event.close()


def adaptive_publish_steps(baseline: int, room_peers: int, *, max_steps: int = 64) -> int:
    """Double local work per 4x room size; 5 peers preserve original behavior.

    This controls ONLY local event publication, not heartbeat, NEED, or recovery.
    The hard cap prevents arbitrarily stale local updates in huge rooms.
    """
    if any(type(v) is not int for v in (baseline, room_peers, max_steps)) or min(baseline, room_peers, max_steps) < 1:
        raise ValueError('invalid adaptive publish policy')
    if baseline > max_steps:
        return baseline  # never silently shorten an explicitly larger local block
    factor = 1
    cohort = max(1, room_peers)
    threshold = 20
    while cohort >= threshold and factor * baseline < max_steps:
        factor *= 2
        threshold *= 4
    return min(max_steps, baseline * factor)
