"""Private per-profile dataset preferences. Never included in room descriptors."""
from __future__ import annotations
from .room_manifest import validate_hf_sources
from .room_training_v119 import shared_options, shared_policy, for_local_peer
from .mix_gui_v66 import DEFAULT, normalize
from .mixed_learning_v65 import spec
from types import SimpleNamespace

ROLES=('sft','ppo')

def role_fields(role):
    return tuple(k for k in DEFAULT if k.startswith(role+'_hf_') or k==role+'_jsonl')

def validate_pt(manifest, sources):
    if not isinstance(sources,list):raise ValueError('PT sources must be a list')
    if not sources:return []
    result=validate_hf_sources(sources)
    expected={'causal-lm':{'text'},'masked-lm':{'text'},'seq2seq-lm':{'input','target'},'sequence-classification':{'text','label'}}.get(manifest['model']['architecture'])
    if manifest['version']!=2 or expected is None or any(set(x['columns'])!=expected for x in result):
        raise ValueError('PT column mapping does not match room task')
    return result

def resolve(manifest, choices, *, local=None):
    """Resolve only data fields; all optimizer/reward/algorithm settings stay signed."""
    shared=shared_options(manifest)
    if not isinstance(choices,dict) or set(choices)-set(ROLES):raise ValueError('Invalid dataset choices')
    if shared is None:
        if choices:raise ValueError('Room does not advertise SFT/RL objectives')
        return None
    requested={'enabled':True}
    if local:
        for key in ('critic_hf_device','reward_model_device','reward_model_idle_offload'):
            if key in local:requested[key]=local[key]
    for role in ROLES:
        entry=choices.get(role,{'mode':'room'})
        if not isinstance(entry,dict) or set(entry)-{'mode','fields'}:raise ValueError('Invalid objective dataset choice')
        mode=entry.get('mode')
        if mode not in ('room','custom','off'):raise ValueError('Invalid dataset mode')
        fields=entry.get('fields',{})
        if not isinstance(fields,dict) or set(fields)-set(role_fields(role)):raise ValueError('Only dataset source fields can be overridden')
        if mode=='custom':
            if not shared.get(role+'_hf_repo'):raise ValueError('Objective is not offered by the room')
            if bool(fields.get(role+'_jsonl'))==bool(fields.get(role+'_hf_repo')):raise ValueError('Choose one Hub dataset or local JSONL')
            # A changed repository must supply its own revision, never inherit the room SHA.
            if fields.get(role+'_hf_repo') and not fields.get(role+'_hf_revision'):raise ValueError('Pin the custom dataset commit')
            requested.update({k:DEFAULT[k] for k in role_fields(role)})
            requested.update(fields)
        elif mode=='off':
            requested[role+'_hf_repo']='';requested[role+'_jsonl']=''
        if mode!='custom' and fields:raise ValueError('Unexpected fields for room/off mode')
    mixed=normalize(for_local_peer(manifest,requested),task=manifest['model']['architecture'],allow_pt_only=True)
    # Check policy using the local objective flags, without writing a temporary file.
    expected=shared_policy(manifest)
    actual=spec(SimpleNamespace(**mixed,input_map='',mix_policy=None))
    if actual is not None and (set(actual)!=set(expected) or any(actual[k]!=expected[k] for k in expected if k!='objectives')):
        raise ValueError('Local choices disagree with signed room policy')
    return mixed

def infer_choices(manifest, local):
    shared=shared_options(manifest)
    if shared is None:return {}
    result={}
    for role in ROLES:
        keys=role_fields(role)
        if not shared.get(role+'_hf_repo'):continue
        if all(local.get(k,DEFAULT[k])==shared.get(k,DEFAULT[k]) for k in keys):result[role]={'mode':'room'}
        elif not local.get(role+'_hf_repo') and not local.get(role+'_jsonl'):result[role]={'mode':'off'}
        else:result[role]={'mode':'custom','fields':{k:local.get(k,DEFAULT[k]) for k in keys}}
    return result

def read(path, room):
    import json
    if path.is_symlink() or path.stat().st_size>128*1024:raise ValueError('Unsafe peer dataset preferences')
    value=json.loads(path.read_text(encoding='utf8'))
    if not isinstance(value,dict) or set(value)!={'room','pt_sources','choices'} or value['room']!=room:
        raise ValueError('Invalid peer dataset preferences')
    return value
