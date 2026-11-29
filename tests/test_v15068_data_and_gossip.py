"""Regression cases for dataset schema, cancellation, and aggregate memory bounds."""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from patchlib.batch_prefetch import OneAheadBatches
from patchlib.hf_mixed_datasets_v68 import HFRowCycle, HFMixedDatasetError, source_spec
from patchlib.ppo_pipeline_v72 import PrefetchedRows


def rl_spec(**kw):
    args=SimpleNamespace(ppo_hf_repo='org/data',ppo_hf_revision='a'*40,
                         ppo_reward='exact',ppo_hf_split='train',**kw)
    return source_spec(args,'ppo')


def test_prompt_answer_auto_mapping_and_reference_required_on_later_rows():
    rows=[{'prompt':'q','answer':'a'},{'prompt':'q2'}]
    cycle=HFRowCycle(rl_spec(),'ppo',dataset_factory=lambda *a,**k:iter(rows))
    try:
        assert cycle.peek()=={'prompt':'q','reference':'a'}
        assert cycle.next()=={'prompt':'q','reference':'a'}
        with pytest.raises(HFMixedDatasetError,match='Missing Hub column'):
            cycle.next()
    finally:cycle.close()


def test_reference_mapping_ambiguity_fails_closed():
    cycle=HFRowCycle(rl_spec(),'ppo',dataset_factory=lambda *a,**k:iter([
        {'prompt':'q','answer':'a','completion':'b'}]))
    try:
        with pytest.raises(HFMixedDatasetError,match='ambiguous'):cycle.next()
    finally:cycle.close()


def test_hub_version_guard_applies_to_mixed_sources(monkeypatch):
    from patchlib import hf_datasets
    def reject():raise RuntimeError('legacy datasets')
    monkeypatch.setattr(hf_datasets,'_datasets_package',reject)
    with pytest.raises(HFMixedDatasetError,match='datasets>=4'):
        HFRowCycle(rl_spec(),'ppo')


def test_concurrent_consumers_receive_distinct_batches_and_close_is_final():
    async def run():
        q=OneAheadBatches(iter(range(4)))
        assert await asyncio.gather(q.get(),q.get(),q.get())==[0,1,2]
        await q.close()
        with pytest.raises(RuntimeError,match='closed'):await q.get()
        with pytest.raises(RuntimeError,match='closed'):q.start()
    asyncio.run(run())


def test_close_while_fetching_does_not_return_post_shutdown_batch():
    async def run():
        entered=threading.Event(); release=threading.Event()
        def rows():
            entered.set();release.wait(2);yield 1
        q=OneAheadBatches(iter(rows())); task=asyncio.create_task(q.get())
        try:
            assert await asyncio.to_thread(entered.wait,1)
            await q.close();release.set()
            with pytest.raises(RuntimeError,match='closed'):await task
        finally:release.set()
    asyncio.run(run())


def test_row_reader_close_wakes_consumer_without_waiting_for_network():
    from concurrent.futures import ThreadPoolExecutor
    entered=threading.Event();release=threading.Event();closed=threading.Event()
    class Source:
        def next(self):entered.set();release.wait(3);return {'prompt':'q'}
        def close(self):closed.set()
    rows=PrefetchedRows(Source(),read_timeout=30)
    with ThreadPoolExecutor(max_workers=1) as pool:
        task=pool.submit(rows.next)
        try:
            assert entered.wait(1)
            rows.close()
            with pytest.raises(RuntimeError,match='closed'):task.result(timeout=1)
        finally:release.set()
    assert closed.wait(1)


def test_aggregate_skips_oversize_candidate_preserving_fifo(monkeypatch):
    from patchlib import elasticnet as el
    from test_v15063_adaptive_gossip import node
    async def run():
        n=node();n.hello_received=True;n.remote_supports_aggregate=True
        n._channel=SimpleNamespace(readyState='open',bufferedAmount=0)
        monkeypatch.setattr(el,'MAX_RAW_BYTES',40)
        payloads=[b'FPEL1\0'+bytes([i])*18 for i in range(3)]
        for payload in payloads:n.outgoing.put_nowait(el.SharedWire(payload))
        sent=[]
        async def transmit(channel,wire,**kwargs):sent.append(wire);return len(wire)
        def unexpected(*a,**k):raise AssertionError('aggregate cap exceeded before packing')
        monkeypatch.setattr(el,'transmit',transmit);monkeypatch.setattr(el,'pack_aggregate',unexpected)
        task=asyncio.create_task(n._pump())
        try:
            for _ in range(100):
                if len(sent)==3:break
                await asyncio.sleep(.01)
            assert sent==payloads
        finally:
            task.cancel();await asyncio.gather(task,return_exceptions=True)
    asyncio.run(run())


def test_streaming_aggregate_wire_format_identical_and_early_size_bound():
    import hashlib,struct,zlib,random
    from patchlib.aggregate_wire import pack_aggregate,unpack_aggregate,MAGIC,HEADER
    from patchlib.core import PatchError
    rng=random.Random(137)
    events=[b'FPEL1\0'+rng.randbytes(400_000),b'FPEL1\0'+b'x'*500_000]
    raw=b''.join(struct.pack('!I',len(x))+x for x in events)
    compressed=zlib.compress(raw,level=3)
    legacy=HEADER.pack(MAGIC,len(events),len(raw),len(compressed),hashlib.sha256(raw).digest())+compressed
    current=pack_aggregate(events,max_bytes=2_000_000)
    assert current==legacy
    assert unpack_aggregate(current,max_bytes=2_000_000)==events
    random_events=[b'FPEL1\0'+rng.randbytes(400_000) for _ in range(2)]
    with pytest.raises(PatchError,match='transport cap'):
        pack_aggregate(random_events,max_bytes=500_000)


def test_need_aggregate_keeps_oversize_event_for_next_send(monkeypatch):
    from patchlib import elasticnet as el
    from test_v15063_adaptive_gossip import node
    async def run():
        n=node();n.hello_received=True;n.remote_supports_aggregate=True
        n._channel=SimpleNamespace(readyState='open',bufferedAmount=0)
        monkeypatch.setattr(el,'MAX_RAW_BYTES',40)
        payloads=[b'FPEL1\0'+bytes([i])*18 for i in range(3)]
        n.lookup_requested_event=lambda origin,seq:payloads[seq-1]
        n.queue_requested_events([(n.remote,i) for i in range(1,4)])
        sent=[]
        async def transmit(channel,wire,**kwargs):sent.append(wire);return len(wire)
        def unexpected(*a,**k):raise AssertionError('aggregate cap exceeded before packing')
        monkeypatch.setattr(el,'transmit',transmit);monkeypatch.setattr(el,'pack_aggregate',unexpected)
        task=asyncio.create_task(n._pump())
        try:
            for _ in range(100):
                if len(sent)==3:break
                await asyncio.sleep(.01)
            assert sent==payloads and not n.requested_events
        finally:
            task.cancel();await asyncio.gather(task,return_exceptions=True)
    asyncio.run(run())


def test_cancelled_prefetch_consumer_does_not_discard_batch():
    async def run():
        entered=threading.Event(); release=threading.Event()
        def stream():
            entered.set();release.wait(2);yield 9;yield 10
        q=OneAheadBatches(iter(stream()))
        task=asyncio.create_task(q.get())
        try:
            assert await asyncio.to_thread(entered.wait,1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):await task
            release.set()
            assert await q.get()==9
            assert await q.get()==10
        finally:release.set();await q.close()
    asyncio.run(run())


def test_empty_jsonl_closes_file_on_constructor_error(monkeypatch):
    import io
    from pathlib import Path
    from patchlib.mixed_sources_v110 import JsonlCycle
    from patchlib.mixed_errors_v110 import MixedLearningError
    f=io.StringIO('')
    monkeypatch.setattr(Path,'open',lambda *a,**k:f)
    with pytest.raises(MixedLearningError,match='empty'):JsonlCycle('empty.jsonl')
    assert f.closed


def test_gui_probe_matches_trainer_mapping_and_reference_requirement(monkeypatch):
    from patchlib.webview_controller import WebviewController
    from patchlib import hf_mixed_datasets_v68 as hf
    rows=[{'prompt':'q','answer':'a'}]
    original=hf.HFRowCycle
    monkeypatch.setattr(hf,'HFRowCycle',lambda spec,role:original(spec,role,dataset_factory=lambda *a,**k:iter(rows)))
    payload={'role':'ppo','repo':'org/data','revision':'a'*40,'split':'train','prompt_column':'prompt','reference_column':'reference','reward':'exact'}
    result=WebviewController.probe_mixed_dataset(object(),payload)
    assert result['reference_column']=='answer' and result['has_reference']
    rows[:]=[{'prompt':'q'}]
    with pytest.raises(HFMixedDatasetError,match='reference'):WebviewController.probe_mixed_dataset(object(),payload)
