#!/usr/bin/env python3
"""Offline codec CPU/bytes benchmark (NOT a WAN throughput benchmark).

Examples:
    python scripts/benchmark_wan_transport.py --mib 8
    python scripts/benchmark_wan_transport.py --mib 16 --seed 42
This script never touches the signed journal, model weights, or the network.
"""
from __future__ import annotations

import argparse
import json
import random
import struct
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from patchlib.wire_chunks import RAW_CHUNK, encode_chunk, decode_chunk


def measure(data: bytes) -> dict:
    start=time.perf_counter()
    frames=[encode_chunk(data[i:i+RAW_CHUNK]) for i in range(0,len(data),RAW_CHUNK)]
    encode_s=time.perf_counter()-start
    start=time.perf_counter()
    reassembled=b''.join(map(decode_chunk,frames))
    decode_s=time.perf_counter()-start
    if reassembled != data:
        raise RuntimeError('FATAL: lossless codec changed payload bytes')
    original=len(data);wire=sum(len(frame) for frame in frames)
    return {'original_bytes':original,'wire_payload_bytes':wire,
            'compression_saving_percent':round(100*(1-wire/original),2),
            'encode_seconds':round(encode_s,3),'decode_seconds':round(decode_s,3),
            'encode_MiB_per_second':round((original/1048576)/max(encode_s,1e-6),2),
            'decode_MiB_per_second':round((original/1048576)/max(decode_s,1e-6),2),
            'frames':len(frames),'verified_lossless':True}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mib',type=int,default=8)
    parser.add_argument('--seed',type=int,default=42)
    args=parser.parse_args(argv)
    if not 1 <= args.mib <= 64:
        parser.error('--mib must be 1..64')
    count=args.mib*1024**2//4
    rng=random.Random(args.seed)
    # Representative of float32 parameter encoding, not a trained model's
    # measured entropy. Gaussian and zero-fill show two extremes.
    random_floats=b''.join(struct.pack('<f',rng.gauss(0,.1)) for _ in range(count))
    print(json.dumps({'gaussian_fp32':measure(random_floats),
                      'zero_fp32':measure(bytes(len(random_floats)))},indent=2))


if __name__=='__main__':
    main()
