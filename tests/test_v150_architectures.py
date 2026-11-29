"""CPU contract tests for Mamba state-space and Qwen packed MoE layouts.

Synthetic nn.Modules are intentional: no downloaded checkpoints or remote
code, and tests can run on machines without transformers installed.
"""
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from patchlib.core import UniversalAdapter, PatchError
from patchlib.architecture_targets import special_target, describe_coverage


class ToyMambaMixer(nn.Module):
    def __init__(self):
        super().__init__()
        self.in_proj=nn.Linear(8,16,bias=False)
        self.conv1d=nn.Conv1d(16,16,3,padding=2,groups=16)
        self.A_log=nn.Parameter(torch.randn(16) * .01)
        self.D=nn.Parameter(torch.ones(16))
        self.dt_bias=nn.Parameter(torch.zeros(16))
        self.out_proj=nn.Linear(16,8,bias=False)
    def forward(self,x):
        h=self.in_proj(x)
        h=self.conv1d(h.transpose(1,2))[...,:x.size(1)].transpose(1,2)
        return self.out_proj(h * torch.sigmoid(self.dt_bias) +
                             torch.exp(-self.A_log)*self.D*h)


class ToyMambaLM(nn.Module):
    def __init__(self,kind='mamba2'):
        super().__init__()
        self.config=SimpleNamespace(model_type=kind)
        self.embed_tokens=nn.Embedding(17,8)
        self.backbone=nn.Module()
        self.backbone.mixer=ToyMambaMixer()
        self.lm_head=nn.Linear(8,17,bias=False)
    def forward(self,input_ids):
        return self.lm_head(self.backbone.mixer(self.embed_tokens(input_ids)))


class PackedExpert(nn.Module):
    def __init__(self):
        super().__init__()
        # 3D pack: experts < shared room rank, so dense fallback is forbidden.
        self.gate_up_proj=nn.Parameter(torch.randn(3,16,8)*.04)
        self.down_proj=nn.Parameter(torch.randn(3,8,16)*.04)
    def forward(self,x):
        h=F.linear(x,self.gate_up_proj[0])
        return F.linear(F.silu(h),self.down_proj[0])


class ToyQwenMoe(nn.Module):
    def __init__(self,kind='qwen3_moe'):
        super().__init__()
        self.config=SimpleNamespace(model_type=kind)
        self.q_proj=nn.Linear(8,8,bias=False)
        self.mlp=nn.Module()
        self.mlp.experts=PackedExpert()
        self.lm_head=nn.Linear(8,17,bias=False)
    def forward(self,input_ids):
        x=F.one_hot(input_ids,num_classes=17).to(torch.float32)[...,:8]
        return self.lm_head(self.mlp.experts(self.q_proj(x)))


def make(kind, modelcls, scope='architecture'):
    torch.manual_seed(63)
    model=modelcls()
    adapter=UniversalAdapter(model,'org/a','sha',kind=kind,rank=8,
                             target_scope=scope,wide_lora_rank=4)
    return model,adapter


@pytest.mark.parametrize('arch',('mamba','mamba2'))
def test_mamba_full_state_and_depthwise_conv(arch):
    torch.manual_seed(63)
    m=ToyMambaLM(arch)
    adapter=UniversalAdapter(m,'a','sha',kind='loha',rank=8,target_scope='architecture')
    names={g.canonical for g in adapter.groups}
    for part in ('.A_log','.D','.dt_bias','.conv1d.weight','.conv1d.bias'):
        assert any(n.endswith(part) for n in names), part
    assert adapter.coverage['ssm_nonmatrix'] == 5
    assert any(g.overlay.local.dense for g in adapter.groups)
    assert adapter.layout != UniversalAdapter(ToyMambaLM(arch),'a','sha',kind='loha',rank=8,
                                               target_scope='auto').layout
    opt=torch.optim.AdamW(adapter.trainable_parameters(),lr=.1)
    opt.zero_grad(set_to_none=True)
    loss=m(torch.tensor([[1,2,3,4]])).square().mean()
    loss.backward()
    for param in (m.backbone.mixer.parametrizations.A_log[0].local.parts[0],
                  m.backbone.mixer.conv1d.parametrizations.weight[0].local.parts[0]):
        assert param.grad is not None and torch.isfinite(param.grad).all()
    opt.step()
    patch=adapter.export('peer1',1)
    m2=ToyMambaLM(arch)
    # Recreate base with same deterministic initialized weights
    torch.manual_seed(63)
    m2=ToyMambaLM(arch)
    a2=UniversalAdapter(m2,'a','sha',kind='loha',rank=8,target_scope='architecture')
    assert adapter.layout == a2.layout
    a2.load_local(patch)
    with torch.no_grad():
        ids=torch.tensor([[1,2,3,4]])
        assert torch.allclose(m(ids),m2(ids),rtol=1e-5,atol=1e-5)


@pytest.mark.parametrize('arch',('qwen3_moe','qwen3_next','qwen2_moe'))
def test_qwen_moe_packed_shape_safe_and_trainable(arch):
    torch.manual_seed(63)
    m=ToyQwenMoe(arch)
    adapter=UniversalAdapter(m,'a','sha',kind='loha',rank=8,target_scope='architecture')
    packed=[g for g in adapter.groups if len(g.shape)==3]
    assert len(packed)==2
    assert all(g.overlay.local.kind=='lora' and g.overlay.local.rank==3 and
               not g.overlay.local.dense for g in packed)
    assert adapter.coverage['packed_experts']==2
    opt=torch.optim.AdamW(adapter.trainable_parameters(),lr=.01)
    opt.zero_grad()
    m(torch.tensor([[1,2,3,4]])).sum().backward()
    assert all(any(p.grad is not None for p in g.overlay.local.parts) for g in packed)
    opt.step()
    peer=ToyQwenMoe(arch)
    r=UniversalAdapter(peer,'a','sha',kind='loha',rank=8,target_scope='architecture')
    assert r.layout == adapter.layout
    r.import_remote(adapter.export('peerA',1))
    assert len(r.remote_versions)==1
    with pytest.raises(PatchError,match='patch incompatible: layout'):
        UniversalAdapter(ToyQwenMoe(arch),'a','sha',kind='loha',rank=8,
                         target_scope='auto').import_remote(adapter.export('peerA',1))


def test_scope_preserves_legacy_auto_and_generic_unknown():
    model=ToyMambaLM()
    arch=UniversalAdapter(model,'a','sha',kind='lora',rank=4,target_scope='architecture')
    assert arch.coverage['model_type']=='mamba2'
    other=ToyMambaLM()
    legacy=UniversalAdapter(other,'a','sha',kind='lora',rank=4,target_scope='auto')
    assert all(len(g.shape)==2 for g in legacy.groups)
    # Avoid treating arbitrary one-dimensional parameters as Mamba metadata.
    assert special_target('qwen3',('model.mixer.A_log',),(8,),requested_kind='lora',
                          room_rank=8,wide_rank=4) is None
    assert special_target('mamba2',('model.random_bias',),(8,),requested_kind='loha',
                          room_rank=8,wide_rank=4) is None


def test_gui_new_room_explicitly_pins_architecture_scope(tmp_path):
    from patchlib.webview_lifecycle_v110 import __name__ as module_name
    from patchlib.room_manifest import validate_manifest
    from patchlib.gui import DesktopController
    assert module_name.endswith('webview_lifecycle_v110')
    manifest=DesktopController.create_manifest('org/mamba','main','causal-lm',
       [{'repo':'org/data','revision':'main','config':None,'split':'train',
         'columns':{'text':'text'},'weight':1}])
    manifest['adapter']={'kind':'loha','rank':32,'wide_lora_rank':4,
                         'target_scope':'architecture'}
    validate_manifest(manifest)
    path=tmp_path/'room.json'
    DesktopController.save_manifest(path,manifest)
    from patchlib.roomid import create_room_id
    cmd=DesktopController.build_command(room=create_room_id(),model='org/mamba',revision='main',
       base=None,manifest=path,ws='ws://127.0.0.1:8080/ws',task='causal-lm',
       kind='loha',rank=32,journal=tmp_path/'j.sqlite3',streaming_base=True)
    assert cmd[cmd.index('--target-scope')+1]=='architecture'
    with pytest.raises(ValueError,match='requires AdamW'):
        DesktopController.build_command(room=create_room_id(),model='org/mamba',revision='main',
          base=None,manifest=path,ws='ws://127.0.0.1:8080/ws',task='causal-lm',
          kind='lora',rank=32,journal=tmp_path/'j.sqlite3',streaming_base=True,
          optimizer='lora-muon')


def test_legacy_mamba_alog_matrix_and_gradients():
    class OldMamba(ToyMambaLM):
        def __init__(self):
            super().__init__('mamba')
            self.backbone.mixer.A_log = nn.Parameter(torch.randn(16,6)*.01)
        def forward(self,input_ids):
            mixer=self.backbone.mixer
            x=mixer.in_proj(self.embed_tokens(input_ids))
            state=mixer.A_log.mean(dim=1).exp().view(1,1,16)
            return self.lm_head(mixer.out_proj(x * state * mixer.D))
    m=OldMamba()
    adapter=UniversalAdapter(m,'old-mamba','rev',kind='loha',rank=8,target_scope='architecture')
    group=next(g for g in adapter.groups if g.canonical.endswith('.A_log'))
    assert group.overlay.local.kind=='lora' and group.overlay.local.rank==4
    assert not group.overlay.local.dense
    m(torch.tensor([[1,2,3]])).sum().backward()
    assert any(p.grad is not None for p in group.overlay.local.parameters())

@pytest.mark.parametrize('family',('qwen3_next','qwen3_5','qwen3_5_moe'))
def test_qwen_hybrid_gated_delta_net_state_and_conv(family):
    class GDN(nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkvz=nn.Linear(8,12,bias=False)
            # Real implementations may store the depthwise kernel as [C,K]
            # and pass weight.unsqueeze(1) into functional conv1d.
            self.conv1d=nn.Module()
            self.conv1d.weight=nn.Parameter(torch.randn(12,3)*.02)
            self.A_log=nn.Parameter(torch.randn(12)*.01)
            self.dt_bias=nn.Parameter(torch.zeros(12))
            self.out_proj=nn.Linear(12,8,bias=False)
        def forward(self,x):
            h=self.in_proj_qkvz(x)
            h=F.conv1d(h.transpose(1,2), self.conv1d.weight.unsqueeze(1),
                       padding=2, groups=12)[...,:x.size(1)].transpose(1,2)
            return self.out_proj(h*(self.A_log.exp()+self.dt_bias))
    class Hybrid(nn.Module):
        def __init__(self):
            super().__init__()
            self.config=SimpleNamespace(model_type=family)
            self.linear_attn=GDN()
            self.lm_head=nn.Linear(8,8)
        def forward(self,x):
            return self.lm_head(self.linear_attn(x))
    model=Hybrid()
    adapter=UniversalAdapter(model,'a','sha',kind='loha',rank=8,target_scope='architecture')
    keys={g.canonical for g in adapter.groups}
    assert any(n.endswith('.conv1d.weight') for n in keys)
    assert any(n.endswith('.A_log') for n in keys)
    assert any(n.endswith('.dt_bias') for n in keys)
    conv=next(g for g in adapter.groups if g.canonical.endswith('.conv1d.weight'))
    assert not conv.overlay.local.dense and conv.overlay.local.kind=='lora'
    model(torch.randn(1,4,8)).sum().backward()
    assert all(any(p.grad is not None for p in g.overlay.local.parts)
               for g in adapter.groups if g.canonical.endswith(('.A_log','.conv1d.weight')))

@pytest.mark.parametrize('cls', (ToyMambaLM, ToyQwenMoe))
def test_real_preflight_contract_before_p2p(cls):
    from patchlib.model_contract_v64 import probe_model
    torch.manual_seed(13)
    model=cls()
    adapter=UniversalAdapter(model,'a','sha',kind='loha',rank=4,target_scope='architecture')
    ids=torch.tensor([[1,2,3,4]])
    result=probe_model(model,adapter,{'input_ids':ids,'labels':ids.clone()},task='causal-lm')
    assert result['gradients_present']>0 and result['nonzero_gradients']>0


def test_mamba_core_preserves_requested_alpha_and_special_4d_packs():
    from patchlib.architecture_targets import special_target
    model=ToyMambaLM()
    adapter=UniversalAdapter(model,'a','sha',kind='loha',rank=8,alpha=2.,
                             target_scope='architecture')
    assert all(g.overlay.local.alpha==2. for g in adapter.groups
               if g.canonical.endswith(('.A_log','.D','.conv1d.weight')))
    pack=special_target('qwen3_next',('model.mlp.experts.gate_up_proj',),
                        (2,3,8,9),requested_kind='loha',room_rank=8,wide_rank=4)
    assert pack.kind=='lora' and pack.rank==2
