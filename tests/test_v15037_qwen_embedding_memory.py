"""Regression tests: Qwen's vocab-sized adapter must never be expanded in training forward."""
import copy

import pytest
import torch
from torch import nn
from patchlib.core import UniversalAdapter, FactorDelta, FrozenDelta


class TiedLM(nn.Module):
    def __init__(self, vocab=131, hidden=32, padding_idx=None):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden, padding_idx=padding_idx)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, input_ids):
        hidden = self.embed_tokens(input_ids)
        return self.lm_head(hidden)


def adapter_for(model, kind):
    return UniversalAdapter(model, 'qwen-mock', 'sha', kind=kind, rank=8,
                            alpha=8, target_scope='architecture', wide_lora_rank=4,
                            local_rank=8)


@pytest.mark.parametrize('kind', ['lora', 'loha'])
@pytest.mark.parametrize('padding_idx', [None, 0])
def test_embedding_with_tied_head_gradients_match_dense(kind, padding_idx):
    torch.manual_seed(12)
    model = TiedLM(padding_idx=padding_idx)
    a = adapter_for(model, kind)
    assert len(a.groups) == 1
    emb = model.embed_tokens
    assert emb.forward.__func__.__name__ == '_fast_embedding_forward'
    local = a.groups[0].overlay.local
    with torch.no_grad():
        for p in local.parts:
            p.normal_(std=.04)
    idx = torch.tensor([[0, 3, 4], [5, 0, 7]])
    expected = torch.nn.functional.embedding(idx, emb.parametrizations.weight.original +
                                                a.groups[0].overlay.local.delta().to(emb.parametrizations.weight.original.dtype),
                                                padding_idx=padding_idx)
    actual = emb(idx)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)
    # No dense materialization in the forward path.
    saved = FactorDelta.delta
    def forbidden(self):
        raise AssertionError('dense FactorDelta.delta called in forward')
    FactorDelta.delta = forbidden
    try:
        out = model(idx)
        out.square().mean().backward()
    finally:
        FactorDelta.delta = saved
    assert out.shape == (2, 3, 131)
    assert any(x.grad is not None and x.grad.abs().sum() > 0 for x in local.parts)


@pytest.mark.parametrize('kind', ['lora', 'loha'])
def test_embedding_anchored_remote_matches_dense_and_does_not_materialize(kind):
    torch.manual_seed(88)
    model = TiedLM(vocab=127,hidden=32)
    a = adapter_for(model,kind)
    overlay=a.groups[0].overlay
    for p in overlay.local.parts:
        with torch.no_grad(): p.normal_(std=.05)
    import copy
    overlay.anchor=copy.deepcopy(overlay.local)
    with torch.no_grad():
        for p in overlay.local.parts: p.add_(.02)
    overlay.install('remote-A', [torch.randn_like(p) * .02 for p in overlay.local.parts])
    idx=torch.tensor([1,1,2,4,110,0,2])
    base=model.embed_tokens.parametrizations.weight.original
    dense=torch.nn.functional.embedding(idx, overlay(base))
    assert torch.allclose(model.embed_tokens(idx),dense,atol=1e-5,rtol=1e-5)
    original_f=FactorDelta.delta
    original_r=FrozenDelta.delta
    def forbidden(self):raise AssertionError('dense adapter delta in inference')
    FactorDelta.delta=forbidden
    FrozenDelta.delta=forbidden
    try:
        output=model.embed_tokens(idx)
        assert output.shape==(7,32)
    finally:
        FactorDelta.delta=original_f
        FrozenDelta.delta=original_r


def test_large_half_head_does_not_materialize_dense_delta(monkeypatch):
    monkeypatch.setenv('KCIA_LARGE_WEIGHT_FACTOR_MIB','1')
    monkeypatch.setenv('KCIA_FAST_FACTOR_LINEAR','1')
    torch.manual_seed(13)
    model=TiedLM(vocab=22000,hidden=32)
    a=adapter_for(model, 'loha')
    model=model.to(dtype=torch.float16)
    # FactorDelta is now fp16 too after model.half(); robustly test same-dtype
    # checkpoint loading path with explicitly separate factor float32 tensors.
    overlay=a.groups[0].overlay
    overlay.float()
    x=torch.randn(2,2,32,dtype=torch.float16)
    base=model.lm_head.parametrizations.weight.original
    expected=torch.nn.functional.linear(x,model.lm_head.weight)
    original=FactorDelta.delta
    def forbidden(self): raise AssertionError('dense delta during large fp16 head forward')
    FactorDelta.delta=forbidden
    try:
        got=model.lm_head(x)
        assert got.shape==(2,2,22000)
    finally:
        FactorDelta.delta=original
    assert torch.allclose(got.float(),expected.float(),rtol=1e-2,atol=1e-2)


def test_embedding_forward_restored_after_merge():
    model=TiedLM()
    a=adapter_for(model,'lora')
    assert model.embed_tokens.forward.__func__.__name__=='_fast_embedding_forward'
    a.merge_into_base()
    assert 'forward' not in model.embed_tokens.__dict__
    assert not hasattr(model.embed_tokens,'parametrizations')


@pytest.mark.parametrize('padding_idx', [None, 0])
@pytest.mark.parametrize('kind', ['lora', 'loha'])
def test_embedding_factor_gradients_match_dense(padding_idx, kind):
    torch.manual_seed(219)
    model = TiedLM(vocab=31, hidden=16, padding_idx=padding_idx)
    a=adapter_for(model, kind)
    overlay=a.groups[0].overlay
    with torch.no_grad():
        for p in overlay.local.parts: p.normal_(std=.12)
    ids=torch.tensor([[0, 3, 3, 1], [0, 4, 0, 5]])
    original=model.embed_tokens.parametrizations.weight.original
    dense=torch.nn.functional.embedding(ids,overlay(original),padding_idx=padding_idx)
    dense.square().mean().backward()
    grads_dense=[p.grad.clone() for p in overlay.local.parts]
    for p in overlay.local.parts: p.grad=None
    model.embed_tokens(ids).square().mean().backward()
    for p,g in zip(overlay.local.parts,grads_dense):
        assert torch.allclose(p.grad,g,atol=3e-6,rtol=3e-5)


def test_large_vocab_registration_never_expands_dense(monkeypatch):
    # 64 MiB base weight: PyTorch's default parametrization validation used
    # to invoke a full delta even BEFORE the first training batch.
    model = TiedLM(vocab=65536, hidden=256)
    def forbidden(self):
        raise AssertionError('attempted dense vocab delta at adapter registration')
    monkeypatch.setattr(FactorDelta, 'delta', forbidden)
    adapter = adapter_for(model, 'loha')
    assert len(adapter.groups) == 1
    assert model.embed_tokens.forward.__func__.__name__ == '_fast_embedding_forward'
    assert model.lm_head.forward.__func__.__name__ == '_fast_linear_forward'
