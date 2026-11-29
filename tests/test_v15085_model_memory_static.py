"""Regression cases for v150.85 static audit; not run for this release."""
import hashlib
import threading
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from patchlib.core import PatchError
from patchlib.fast_resume_v85 import _factor_tensors, _validate_factors, _restore_factors
from patchlib.shards import export_state_sharded, apply_sharded_state
from patchlib.shard_runtime import effective_chunks
from patchlib.state import _tensor_chunks


def _adapter():
    part = nn.Parameter(torch.arange(6.).reshape(2,3))
    anchor = part.detach().clone()
    overlay = SimpleNamespace(local=SimpleNamespace(parts=[part]),
                              anchor=SimpleNamespace(part0=anchor))
    return SimpleNamespace(lock=threading.RLock(),
                           groups=[SimpleNamespace(overlay=overlay)])


class Reader:
    def __init__(self, tensors): self.tensors = tensors
    def keys(self): return list(self.tensors)
    def get_tensor(self, key): return self.tensors[key]


def test_factor_snapshot_owns_storage():
    adapter = _adapter()
    saved = _factor_tensors(adapter)
    part = adapter.groups[0].overlay.local.parts[0]
    with torch.no_grad(): part.add_(20)
    assert torch.equal(saved['l.0.0'], torch.arange(6.).reshape(2,3))


def test_invalid_anchor_preflight_does_not_copy_local_factor():
    adapter = _adapter()
    part = adapter.groups[0].overlay.local.parts[0]
    before = part.detach().clone()
    reader = Reader({'l.0.0': torch.zeros_like(part),
                     'a.0.0': torch.full_like(part, float('nan'))})
    with pytest.raises(PatchError, match='finite'):
        _restore_factors(reader, adapter)
    assert torch.equal(part, before)


def test_factor_preflight_and_copy():
    adapter = _adapter()
    values = {'l.0.0': torch.full((2,3), 7.), 'a.0.0': torch.full((2,3), 8.)}
    reader = Reader(values)
    _validate_factors(reader, adapter)
    _restore_factors(reader, adapter, prevalidated=True)
    for key, value in _factor_tensors(adapter).items():
        assert torch.equal(value, values[key])


def test_virtual_base_complete_rows_are_batched():
    base = torch.arange(80.).reshape(20,4)
    class Source:
        calls = []
        def __getitem__(self, key):
            self.calls.append(key)
            return base[key]
    src = Source()
    result = b''.join(effective_chunks(base, base_source=src, work_elements=32))
    assert result == base.numpy().tobytes()
    assert len(src.calls) == 3


def test_legacy_noncontiguous_logical_order():
    base = torch.arange(120., dtype=torch.float32).reshape(10,12).T
    assert b''.join(_tensor_chunks(base, chunk_bytes=32)) == base.contiguous().numpy().tobytes()


def test_shard_boundaries_and_restore(tmp_path):
    src = nn.Module()
    src.register_buffer('weight', torch.arange(40000.,dtype=torch.float32).reshape(200,200).T)
    dest = nn.Module()
    dest.register_buffer('weight', torch.empty((200,200)).T)
    store, path = tmp_path/'store', tmp_path/'state.fmanifest'
    meta = export_state_sharded(src, store, path, model_id='x', revision='r', peer_id='alice', shard_bytes=65536)
    expected = src.weight.contiguous().numpy().tobytes()
    spec = meta['tensors'][0]
    assert spec['sha256'] == hashlib.sha256(expected).hexdigest()
    assert [c['sha256'] for c in spec['shards']] == [hashlib.sha256(expected[i:i+65536]).hexdigest() for i in range(0,len(expected),65536)]
    apply_sharded_state(dest,path,store,model_id='x',revision='r',chunk_bytes=65536)
    assert torch.equal(dest.weight, src.weight)
