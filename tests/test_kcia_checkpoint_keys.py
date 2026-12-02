"""Offline regression of the Qwen3.5 checkpoint mapping with real safetensors."""
import torch
from torch import nn
from types import SimpleNamespace
from safetensors.torch import save_file
import pytest
from patchlib.streaming_base import materialize_meta_from_safetensors, StreamingModelError

class Qwen3_5ForCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.config=SimpleNamespace(model_type='qwen3_5_text')
        self.model=nn.Module()
        self.model.embed_tokens=nn.Embedding(8,4)
        self.lm_head=nn.Linear(4,8,bias=False)
        self.lm_head.weight=self.model.embed_tokens.weight

Qwen3_5ForCausalLM.__module__='transformers.models.qwen3_5.modeling_qwen3_5'

@pytest.mark.parametrize('writable',[False,True])
def test_text_checkpoint_mapping(tmp_path,writable):
    w=torch.arange(32,dtype=torch.float32).reshape(8,4)
    save_file({'model.language_model.embed_tokens.weight':w,
               'model.visual.patch_embed.weight':torch.ones(1),
               'mtp.layers.0.weight':torch.ones(1)},str(tmp_path/'model.safetensors'))
    with torch.device('meta'): m=Qwen3_5ForCausalLM()
    materialize_meta_from_safetensors(m,tmp_path,writable=writable)
    assert torch.equal(m.model.embed_tokens.weight,w)
    assert m.lm_head.weight is m.model.embed_tokens.weight

@pytest.mark.parametrize('extra,shape,match',[
    ('model.language_model.unknown', (8,4), 'unexpected checkpoint key'),
    ('model.embed_tokens.weight', (8,4), 'duplicate weight name'),
    ('mtp.layers.0.weight', (7,4), 'checkpoint shape mismatch'),
])
def test_strict_mapping(tmp_path,extra,shape,match):
    save_file({'model.language_model.embed_tokens.weight':torch.ones(shape),
               extra:torch.zeros(8,4)},str(tmp_path/'model.safetensors'))
    with torch.device('meta'): m=Qwen3_5ForCausalLM()
    with pytest.raises(StreamingModelError,match=match):
        materialize_meta_from_safetensors(m,tmp_path)
    assert m.model.embed_tokens.weight.device.type=='meta'
