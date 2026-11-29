"""Deterministic, bounded-memory streaming over every split in one Hub config.

The literal `__all__` is a KCIA descriptor sentinel, NOT an HF split name.
When it is selected, `load_dataset(..., split=None, streaming=True)` returns a
mapping of named lazy streams. No dataset rows are staged in RAM. A dedicated
RNG mixes splits fairly (uniformly by split, not by row count). Empty splits
are skipped, and an entirely empty collection fails explicitly.
"""
from __future__ import annotations
from collections.abc import Mapping
import random

ALL_SPLITS = '__all__'

class AllSplitStream:
    def __init__(self, datasets, *, seed=42, shuffle_buffer=None):
        if not isinstance(datasets, Mapping) or not datasets:
            raise ValueError('全Splitの読み込みには複数Splitを含むデータセットが必要です。')
        if len(datasets) > 1024:
            raise ValueError('Splitが1024個を超えています。設定を個別Splitに絞ってください。')
        self.rng = random.Random(int(seed))
        self.streams = []
        for idx, (name, ds) in enumerate(sorted(datasets.items())):
            if shuffle_buffer is not None:
                if not hasattr(ds, 'shuffle'):
                    raise ValueError('Streaming split does not support shuffle: ' + str(name))
                ds = ds.shuffle(seed=(int(seed) + idx) & 0x7fffffff,
                                buffer_size=shuffle_buffer)
            if not hasattr(ds, '__iter__'):
                raise ValueError('Dataset split is not iterable: ' + str(name))
            self.streams.append([str(name), ds, iter(ds)])

    def __iter__(self):
        return self

    def __next__(self):
        while self.streams:
            index = self.rng.randrange(len(self.streams))
            name, ds, iterator = self.streams[index]
            try:
                return next(iterator)
            except StopIteration:
                iterator = iter(ds)
                try:
                    row = next(iterator)
                except StopIteration:
                    # Do not repeatedly choose an empty split forever.
                    self.streams.pop(index)
                    continue
                self.streams[index][2] = iterator
                return row
        raise ValueError('All selected Hugging Face splits are empty')
