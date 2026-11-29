"""Resident decoding cache policy and safe retry without Transformers downloads."""
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from patchlib import live_eval_cache as cache
from patchlib.live_eval import Request, evaluate_resident
from test_live_eval import Toy, Tokenizer, manifest


def config(**extra):
    return SimpleNamespace(**dict(dict(use_cache=False, num_hidden_layers=4,
        num_attention_heads=8, num_key_value_heads=2, hidden_size=128,
        max_position_embeddings=64), **extra))


class CacheToy(Toy):
    """Simulate HF generation, counting the number of positions processed."""
    def __init__(self, fail=None):
        super().__init__()
        self.config = config()
        self.calls = []
        self.work = 0
        self.failure = fail

    def generate(self, input_ids, max_new_tokens, stopping_criteria, use_cache, **kw):
        self.calls.append(use_cache)
        assert not self.training and not torch.is_grad_enabled()
        if use_cache and self.failure:
            raise self.failure('past_key_values unsupported' if self.failure == ValueError else 'synthetic failure')
        initial = input_ids.shape[-1]
        for i in range(max_new_tokens):
            self.work += 1 if use_cache and i else input_ids.shape[-1]
            input_ids = torch.cat((input_ids, (input_ids[:, -1:] + 1) % 16), dim=1)
            if stopping_criteria[0](input_ids, None):
                break
        assert input_ids.shape[-1] >= initial
        return input_ids


@pytest.fixture(autouse=True)
def setup(monkeypatch):
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list))
    monkeypatch.setattr(cache, 'available_memory_bytes', lambda device: 2 * 1024**3)
    monkeypatch.delenv('KCIA_LIVE_EVAL_CACHE', raising=False)


def run(model):
    return evaluate_resident(model, SimpleNamespace(lock=threading.RLock()), Tokenizer(), manifest('causal-lm'),
        Request({'prompt':'test','max_tokens':16}), device='cpu', context=64, metadata={})


def test_cached_decoding_same_output_less_prefix_work(monkeypatch):
    model = CacheToy()
    model.train()
    cached = run(model)
    cached_work = model.work
    assert cached['kv_cache'] is True and model.calls == [True]
    assert model.training and model.config.use_cache is False
    assert cached_work == 4 + 15
    monkeypatch.setenv('KCIA_LIVE_EVAL_CACHE', '0')
    model.work = 0
    uncached = run(model)
    assert uncached['kv_cache'] is False and uncached['text'] == cached['text']
    assert model.work == sum(range(4,20)) and model.work > 9 * cached_work


@pytest.mark.parametrize('failure', [torch.OutOfMemoryError, ValueError])
def test_cache_error_retry_keeps_training_config(failure):
    model = CacheToy(failure)
    result = run(model)
    assert model.calls == [True, False] and result['tokens'] == 16
    assert result['kv_cache_retried'] and not result['kv_cache']
    assert model.training and model.config.use_cache is False


def test_unrelated_error_not_masked():
    model = CacheToy(RuntimeError)
    with pytest.raises(RuntimeError, match='synthetic failure'):
        run(model)
    assert model.calls == [True] and model.training


def test_low_memory_and_offloaded_cache_are_never_enabled(monkeypatch):
    model = CacheToy()
    monkeypatch.setattr(cache, 'available_memory_bytes', lambda device: 100 * cache.MIB)
    assert run(model)['kv_cache_reason'] == 'memory_budget'
    monkeypatch.setattr(cache, 'available_memory_bytes', lambda device: 2 * 1024**3)
    model.generation_config = SimpleNamespace(cache_implementation='offloaded')
    assert run(model)['kv_cache_reason'] == 'non_dynamic_cache'
    assert model.calls == [False, False]


def test_gqa_and_hybrid_state_estimate():
    c = config()
    assert cache.estimate_cache_bytes(c, 16, 16) == 2*2*4*2*16*32*4
    hybrid = config(layer_types=['linear_attention','full_attention'], linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=32, linear_conv_kernel_dim=4)
    assert cache.estimate_cache_bytes(hybrid, 16, 16) > cache.estimate_cache_bytes(c,16,16)
    assert cache.estimate_cache_bytes(config(layer_types=['linear_attention']),16,16) is None
    assert cache.estimate_cache_bytes(config(is_encoder_decoder=True),16,16) is None


def test_only_supported_last_logit_hint_and_nested_config():
    class LastLogitToy(CacheToy):
        def forward(self, input_ids, logits_to_keep=0, **kwargs):
            return super().forward(input_ids, **kwargs)

        def generate(self, *args, **kwargs):
            assert kwargs.pop('logits_to_keep') == 1
            return super().generate(*args, **kwargs)

    model = LastLogitToy()
    model.config = SimpleNamespace(text_config=config(), max_position_embeddings=64)
    assert run(model)['last_logit_only'] is True
    assert model.calls == [True] and model.config.text_config.use_cache is False
    assert cache.last_logit_options(model, 'masked-lm') == {}
    assert cache.last_logit_options(Toy(), 'causal-lm') == {}


def test_real_torch_attention_cache_matches_full_prefix():
    class AttentionToy(CacheToy):
        def __init__(self):
            super().__init__()
            self.q = torch.nn.Linear(8,8, bias=False)
            self.k = torch.nn.Linear(8,8, bias=False)
            self.v = torch.nn.Linear(8,8, bias=False)
            self.out = torch.nn.Linear(8,16,bias=False)

        def generate(self, input_ids, max_new_tokens, stopping_criteria, use_cache, **kw):
            self.calls.append(use_cache)
            keys = values = None
            for i in range(max_new_tokens):
                x = self.embedding(input_ids[:, -1:] if i and use_cache else input_ids)
                q = self.q(x[:, -1:])
                k, v = self.k(x), self.v(x)
                self.work += x.shape[1]
                if use_cache and keys is not None:
                    k, v = torch.cat((keys, k), dim=1), torch.cat((values, v), dim=1)
                keys, values = k, v
                scores = (q @ k.transpose(-2,-1) / 8**.5).softmax(-1)
                logits = self.out(scores @ v)
                input_ids = torch.cat((input_ids, logits[:, -1].argmax(-1,keepdim=True)), dim=1)
                if stopping_criteria[0](input_ids, None):
                    break
            return input_ids

    torch.manual_seed(42)
    model = AttentionToy()
    first = run(model)
    original = model.config.num_hidden_layers
    model.config.num_hidden_layers = None  # force safe uncached policy
    second = run(model)
    model.config.num_hidden_layers = original
    assert first['text'] == second['text']
    assert model.calls == [True, False]
