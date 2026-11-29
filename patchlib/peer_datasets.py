"""Private per-profile dataset preferences. Never included in room descriptors."""
from __future__ import annotations
from .room_manifest import validate_hf_sources
from .room_training_v119 import shared_options
from .mix_gui_v66 import DEFAULT, normalize

ROLES=('sft','ppo')
# These options affect only the local value estimator; never the shared lane.
CRITIC_FIELDS=tuple(k for k in DEFAULT if k.startswith('critic_') and k!='critic_rollout_gossip') + (
    'ppo_value_coef','ppo_gamma','ppo_gae_lambda','ppo_critic_grad_norm')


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
    """Room defaults are optional inputs, not permission to train locally."""
    shared=shared_options(manifest)
    if not isinstance(choices,dict) or set(choices)-set(ROLES):raise ValueError('Invalid dataset choices')
    requested={**DEFAULT,**(shared or {})}
    if local:
        for key in ('critic_hf_device','reward_model_device','reward_model_idle_offload'):
            if key in local:requested[key]=local[key]
    for role in ROLES:
        entry=choices.get(role,{'mode':'room'})
        if not isinstance(entry,dict) or set(entry)-{'mode','fields','algorithm','critic'}:raise ValueError('Invalid objective dataset choice')
        mode=entry.get('mode')
        if mode not in ('room','custom','off'):raise ValueError('Invalid dataset mode')
        fields=entry.get('fields',{})
        if not isinstance(fields,dict) or set(fields)-set(role_fields(role)):raise ValueError('Only dataset source fields can be overridden')
        offered=bool(shared and shared.get(role+'_hf_repo'))
        if 'algorithm' in entry:
            if role!='ppo' or mode!='custom' or offered or entry['algorithm'] not in ('ppo','grpo'):
                raise ValueError('Local RL algorithm is selectable for a custom RL objective without a room default')
        if mode=='custom':
            if bool(fields.get(role+'_jsonl'))==bool(fields.get(role+'_hf_repo')):raise ValueError('Choose one Hub dataset or local JSONL')
            if fields.get(role+'_hf_repo') and not fields.get(role+'_hf_revision'):raise ValueError('Pin the custom dataset commit')
            requested.update({k:DEFAULT[k] for k in role_fields(role)})
            requested.update(fields)
            if not offered:
                requested[role+'_weight']=DEFAULT[role+'_weight']
                if role=='ppo':
                    # New private RL must not create a new signed Critic lane.
                    for key in DEFAULT:
                        if key.startswith(('ppo_', 'critic_', 'reward_model_', 'grpo_')) and key not in role_fields(role):
                            requested[key]=DEFAULT[key]
                    requested['distributed_critic']=False
                    requested['rl_algorithm']=entry.get('algorithm','ppo')
                    if requested['rl_algorithm']=='grpo':
                        requested.update(ppo_kl_coef=0.,ppo_reuse=1)
        elif mode=='off':
            requested.update({k:DEFAULT[k] for k in role_fields(role)})
        if mode!='custom' and fields:raise ValueError('Unexpected fields for room/off mode')
        if 'critic' in entry:
            opts=entry['critic']
            if (role!='ppo' or mode=='off' or not isinstance(opts,dict) or not opts or
                    set(opts)-set(CRITIC_FIELDS) or requested['rl_algorithm']!='ppo' or
                    not (requested['ppo_jsonl'] or requested['ppo_hf_repo'])):
                raise ValueError('Private Critic requires an active PPO objective and valid value settings')
            if requested['distributed_critic'] or requested['critic_rollout_gossip']:
                raise ValueError('Shared signed Critic settings cannot be overridden')
            requested.update(opts)
    requested['enabled']=bool(shared or any(requested[r+'_hf_repo'] or requested[r+'_jsonl'] for r in ROLES))
    return normalize(requested,task=manifest['model']['architecture'],allow_pt_only=True)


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


def retire_local_pair(journal):
    """Archive incompatible local snapshots after verified signed Actor replay.

    Do not restore a stale working snapshot if the paired file is retired.
    Renames are within the same directory; the journal is never modified.
    """
    import os, secrets
    from .paired_checkpoint_v75 import snapshot_path as paired_path
    from .localprogress import snapshot_path as working_path
    pair=paired_path(journal)
    paths=[working_path(journal),pair]
    if not pair.exists() and not pair.is_symlink():return []
    for path in paths:
        if path.is_symlink() or path.parent.is_symlink() or (path.exists() and not path.is_file()):
            raise ValueError('Unsafe local objective checkpoint path')
    suffix='.objective-change-'+secrets.token_hex(8)+'.bak'
    archived=[]
    for path in paths:
        if path.exists():
            target=path.with_name(path.name+suffix)
            os.replace(path,target);archived.append(target)
    fd=os.open(pair.parent,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
    return archived


def critic_identity_changed(journal, adapter, args):
    """Only allow retirement of a pair from the same verified Actor lineage.

    A changed private value architecture is not an invalid signed Actor. Never
    apply its tensors to the new critic, or discard a foreign/invalid cursor.
    """
    import json
    from safetensors import safe_open
    from . import paired_checkpoint_v75 as paired
    from .paired_recovery_v76 import _event_at_index
    from .localprogress import _tip
    from .core import PatchError
    from .hf_value_critic_v69 import critic_spec
    path=paired.snapshot_path(journal)
    if path.is_symlink() or path.parent.is_symlink() or path.stat().st_size>paired.MAX_BYTES+1024**2:
        raise PatchError('Unsafe private Critic pair')
    with safe_open(str(path),framework='pt',device='cpu') as reader:
        try: meta=json.loads((reader.metadata() or {})['paired'])
        except (ValueError,TypeError,KeyError) as exc:raise PatchError('Invalid private Critic pair metadata') from exc
    kind=getattr(args,'critic_kind','mlp')
    expected=critic_spec(args) if kind=='hf' else {'kind':kind,'hidden':int(getattr(args,'critic_hidden',32))}
    room=str(getattr(args,'room_id',None) or getattr(args,'model','local'))
    actor={'layout':adapter.layout,'kind':adapter.kind,'rank':adapter.rank,'alpha':adapter.alpha,'count':len(list(adapter.trainable_parameters()))}
    previous=meta.get('critic')
    if (meta.get('format')!=paired.FORMAT or meta.get('genesis')!=journal.genesis or meta.get('actor')!=actor or
            not isinstance(previous,dict) or previous.get('room')!=room or not isinstance(previous.get('critic'),dict)):
        raise PatchError('Private Critic pair does not match verified Actor lineage')
    if previous['critic']==expected:return False
    saved=meta.get('tip');current=_tip(journal)
    if (not isinstance(saved,list) or len(saved)!=2 or type(saved[0]) is not int or not 0<=saved[0]<=current[0] or
            _event_at_index(journal,saved[0])!=saved[1]):
        raise PatchError('Private Critic pair journal prefix diverged')
    return True
