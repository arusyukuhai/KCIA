"""Regression coverage for v150.82; authored during static audit."""
import asyncio
import threading
from types import SimpleNamespace

import pytest
import torch

from patchlib.batch_prefetch import OneAheadBatches
from patchlib.ppo_pipeline_v72 import PrefetchedRows


class Tokenizer:
    pad_token = eos_token = 'EOS'
    pad_token_id = eos_token_id = 2

    def __call__(self, texts=None, *, text_target=None, **kwargs):
        if text_target is not None:
            return {'input_ids': torch.tensor([[5, 2, 2]]),
                    'attention_mask': torch.tensor([[1, 1, 0]])}
        return {'input_ids': torch.tensor([[4, 2]]),
                'attention_mask': torch.tensor([[1, 1]])}


@pytest.mark.parametrize('task,record,expected', [
    ('seq2seq-lm', '{"input":"q","target":"a"}', [[5, 2, -100]]),
    ('sequence-classification', '{"text":"q","label":3}', [3]),
])
def test_local_jsonl_without_peer_override(tmp_path, monkeypatch, task, record, expected):
    from patchlib.local_training_v110 import training_batches
    monkeypatch.setattr('patchlib.hf_load_v85.load_hf_tokenizer', lambda *a, **k: Tokenizer())
    source = tmp_path / 'data.jsonl'
    source.write_text(record+'\n', encoding='utf8')
    args=SimpleNamespace(batches_dir=None,text_file=None,jsonl=source,model='org/model',
                         revision='main',hf_task=task,batch_size=1,max_length=32)
    assert next(training_batches(args))['labels'].tolist()==expected


def test_hf_seq2seq_preserves_real_eos(monkeypatch):
    from patchlib.room_manifest import make_hf_manifest
    from patchlib.hf_datasets import batches_from_room
    monkeypatch.setattr('patchlib.hf_load_v85.load_hf_tokenizer', lambda *a, **k: Tokenizer())
    manifest=make_hf_manifest('org/model','main',[dict(repo='org/data',revision='main',
        config=None,split='train',columns={'input':'q','target':'a'},weight=1)])
    args=SimpleNamespace(hf_task='seq2seq-lm',batch_size=1,max_length=32)
    batch=next(batches_from_room(args,manifest,rows=[{'input':'q','target':'a'}]))
    assert batch['labels'].tolist()==[[5,2,-100]]


def test_idle_prefetch_closes_generator():
    async def run():
        closed=[]
        def stream():
            try:yield 1
            finally:closed.append(True)
        batches=OneAheadBatches(stream())
        assert await batches.get()==1
        await batches.close()
        await batches.close()
        assert closed==[True] and batches.iterator is None
    asyncio.run(run())


def test_inflight_prefetch_closes_on_worker_after_read():
    async def run():
        entered,release,closed=(threading.Event() for _ in range(3))
        owners=[]
        def stream():
            try:
                owners.append(threading.get_ident());entered.set()
                release.wait(3);yield 1
            finally:
                owners.append(threading.get_ident());closed.set()
        batches=OneAheadBatches(stream());task=asyncio.create_task(batches.get())
        try:
            assert await asyncio.to_thread(entered.wait,1)
            await batches.close()
            assert not closed.is_set()
            release.set()
            with pytest.raises(RuntimeError,match='closed'):await task
            assert closed.is_set() and owners[0]==owners[1]
        finally:release.set()
    asyncio.run(run())


def test_row_prefetch_close_discards_peek_and_queue():
    class Source:
        def next(self):return {'prompt':'x'*100}
        def close(self):pass
    rows=PrefetchedRows(Source())
    try:
        assert rows.peek()['prompt']=='x'*100
        rows.close();rows.worker.join(timeout=1)
        assert not rows.worker.is_alive() and rows.queue.empty()
        with pytest.raises(RuntimeError,match='closed'):rows.peek()
    finally:rows.close()


def test_row_prefetch_concurrent_peek_retains_one_row():
    from concurrent.futures import ThreadPoolExecutor
    class Source:
        def __init__(self):self.n=0
        def next(self):self.n+=1;return self.n
        def close(self):pass
    rows=PrefetchedRows(Source())
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            a,b=pool.submit(rows.peek),pool.submit(rows.peek)
            assert a.result(timeout=2)==b.result(timeout=2)==1
        assert rows.next()==1 and rows.next()==2
    finally:rows.close()
