"""Reproducible transport hot-path microbenchmark (no WAN/GPU required).

Reports local buffers and zlib CPU cost; these values are NOT WebRTC
throughput, model training tokens/s, or proof of end-to-end speedup.
"""
import io
import json
import os
import statistics
import time
import tracemalloc
from pathlib import Path

from patchlib.wire_chunks import RAW_CHUNK, encode_chunk, AdaptiveChunkEncoder


def benchmark_receive(data, newer):
    times=[]
    peaks=[]
    view=memoryview(data)
    for _ in range(3):
        tracemalloc.start()
        start=time.perf_counter()
        if newer:
            output=io.BytesIO()
            for off in range(0,len(view),16384):
                output.write(view[off:off+16384])
            returned=output.getvalue()
            output.close()
        else:
            output=bytearray()
            for off in range(0,len(view),16384):
                output.extend(view[off:off+16384])
            returned=bytes(output)
        dt=time.perf_counter()-start
        current,peak=tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert returned==data
        times.append(dt)
        peaks.append(peak)
        del output,returned
    return {'seconds_median':round(statistics.median(times),5),
            'peak_allocated_bytes_median':int(statistics.median(peaks))}


def benchmark_encode(data, newer):
    durations=[]
    ratios=[]
    skipped=[]
    for _ in range(3):
        encoder=AdaptiveChunkEncoder() if newer else None
        total=0
        start=time.perf_counter()
        for off in range(0,len(data),RAW_CHUNK):
            raw=data[off:off+RAW_CHUNK]
            wire=encoder.encode(raw) if encoder else encode_chunk(raw)
            total+=len(wire)
        durations.append(time.perf_counter()-start)
        ratios.append(total/len(data))
        skipped.append(encoder.bypassed if encoder else 0)
    return {'seconds_median':round(statistics.median(durations),5),
            'wire_ratio':round(statistics.median(ratios),4),
            'compression_calls_skipped':int(statistics.median(skipped))}


def run():
    random_bytes=os.urandom(16*1024**2)
    zeros=b'\0'*(8*1024**2)
    mixed=random_bytes[:8*1024**2]+zeros
    result={
        'name':'KCIA v147 offline hot-path benchmark',
        'limitations':'No network or GPU. Wall time depends on local CPU/memory.',
        'receive_16mib':{
            'v146_bytearray':benchmark_receive(random_bytes,False),
            'v147_bytesio':benchmark_receive(random_bytes,True)},
        'encode_random_16mib':{
            'v146_each_frame_zlib':benchmark_encode(random_bytes,False),
            'v147_adaptive_skip':benchmark_encode(random_bytes,True)},
        'encode_mixed_16mib':{
            'v146_each_frame_zlib':benchmark_encode(mixed,False),
            'v147_adaptive_skip':benchmark_encode(mixed,True)},
    }
    return result


if __name__=='__main__':
    result=run()
    dest=Path(os.environ.get('KCIA_BENCH_OUTPUT','v147_hotpath_benchmark.json'))
    dest.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
