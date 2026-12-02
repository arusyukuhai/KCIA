from types import SimpleNamespace
import pytest
import torch
from torch import nn
from patchlib.streaming_base import _rebuild_nonpersistent, StreamingModelError

class ModernRotary(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d = int(config.head_dim * config.rope_parameters['partial_rotary_factor'])
        freq = config.rope_parameters['rope_theta'] ** (-torch.arange(0, d, 2, dtype=torch.float32)/d)
        self.attention_scaling = 1.0
        self.register_buffer('inv_freq', freq, persistent=False)
        self.register_buffer('original_inv_freq', freq.clone(), persistent=False)

# Simulate the installed built-in Transformers module namespace.
ModernRotary.__module__ = 'transformers.models.kcia_test'

@pytest.mark.parametrize('name', ['inv_freq', 'original_inv_freq'])
def test_modern_nested_rope(name):
    cfg = SimpleNamespace(head_dim=256, rope_parameters={'partial_rotary_factor': .25, 'rope_theta': 1000000.})
    normal = ModernRotary(cfg)
    with torch.device('meta'):
        meta = ModernRotary(cfg)
    v = _rebuild_nonpersistent(meta, name, getattr(meta, name))
    assert v.shape == (32,)
    assert v.device.type == 'cpu'
    torch.testing.assert_close(v, getattr(normal, name), rtol=0, atol=0)
    with pytest.raises(StreamingModelError, match='unexpected shape'):
        _rebuild_nonpersistent(meta, name, torch.empty(128, device='meta'))


def test_real_qwen35_rotary_if_available():
    pytest.importorskip('transformers.models.qwen3_5.configuration_qwen3_5')
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextRotaryEmbedding
    cfg = Qwen3_5TextConfig()
    normal = Qwen3_5TextRotaryEmbedding(cfg)
    with torch.device('meta'):
        meta = Qwen3_5TextRotaryEmbedding(cfg)
    for name in ('inv_freq', 'original_inv_freq'):
        ref = getattr(meta, name, None)
        if isinstance(ref, torch.Tensor) and ref.device.type == 'meta':
            torch.testing.assert_close(_rebuild_nonpersistent(meta, name, ref), getattr(normal, name), rtol=0, atol=0)
