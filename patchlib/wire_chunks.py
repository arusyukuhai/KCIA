"""Bounded, lossless transport-only compression for negotiated RTC streams.

This does NOT change signed FPEL events, tensor precision, object digests, or
journal bytes. A single data-channel packet expands to at most 16 KiB, and
legacy peers receive the unmodified transport frames after capability checks.
"""
from __future__ import annotations

import zlib

from .core import PatchError

CODEC = 'zlib-chunk-v1'
MAX_FRAME = 16 * 1024
RAW_CHUNK = MAX_FRAME - 1  # the first byte encodes the codec for each frame


def encode_chunk(raw: bytes) -> bytes:
    if not 0 < len(raw) <= RAW_CHUNK:
        raise ValueError('invalid chunk size')
    # Tiny chunks or high-entropy float values may compress poorly.  Avoid
    # spending bandwidth on the zlib header when it is not worth the CPU.
    if len(raw) < 256:
        return b'\x00' + raw
    packed = zlib.compress(raw, level=1)
    return (b'\x01' + packed) if len(packed) + 32 < len(raw) else (b'\x00' + raw)


def decode_chunk(wire: bytes) -> bytes:
    if not isinstance(wire, bytes) or not 1 < len(wire) <= MAX_FRAME:
        raise PatchError('invalid compressed data frame length')
    code, data = wire[0], wire[1:]
    if code == 0:
        return data
    if code != 1:
        raise PatchError('unknown transport chunk codec')
    try:
        decoder = zlib.decompressobj()
        raw = decoder.decompress(data, RAW_CHUNK + 1)
        if (len(raw) > RAW_CHUNK or not decoder.eof or decoder.unused_data
                or decoder.unconsumed_tail):
            raise PatchError('invalid/oversized compressed frame')
        raw += decoder.flush()
    except zlib.error as exc:
        raise PatchError('corrupt compressed transport chunk') from exc
    if not 0 < len(raw) <= RAW_CHUNK:
        raise PatchError('empty/oversized decompressed frame')
    return raw


class AdaptiveChunkEncoder:
    """Avoid repetitive zlib work on provably uncompressible frame streams.

    Wire format is exactly zlib-chunk-v1. A periodic trial guarantees that a
    new compressible section is detected, with at most 15 uncompressed frames
    before checking again. No receiver state or extra handshake is required.
    """

    __slots__ = ('_misses', '_skip', 'probes', 'bypassed')

    def __init__(self):
        self._misses = 0
        self._skip = 0
        self.probes = 0
        self.bypassed = 0

    def encode(self, raw: bytes) -> bytes:
        if not 0 < len(raw) <= RAW_CHUNK:
            raise ValueError('invalid chunk size')
        if self._skip:
            # A very cheap repeating-prefix probe catches a transition from
            # incompressible weights to long zero/repeated regions immediately
            # rather than wasting up to 15 frames of useful compression.
            if len(raw) < 128 or raw[:64] != raw[64:128]:
                self._skip -= 1
                self.bypassed += 1
                return b'\x00' + raw
            self._skip = 0
        self.probes += 1
        result = encode_chunk(raw)
        if result[0] == 1:
            self._misses = 0
        elif len(raw) >= 256:
            self._misses += 1
            if self._misses >= 6:
                # Probe every 16 frames; stream content can change at any
                # frame boundary, so never permanently disable compression.
                self._skip = 15
                self._misses = 0
        return result
