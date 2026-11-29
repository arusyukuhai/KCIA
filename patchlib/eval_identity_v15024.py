"""Resolve an EVAL checkpoint revision from the selected room's pinned genesis.

The Hub revision in manifest.json describes the original model *configuration*.
The trained adapter revision can instead be ``fstate-sha256:<semantic digest>``
after KCIA's immutable local .fstate bootstrap, or after a certified generation
base is loaded. They are deliberately different identifiers. Never accept a
syntactically plausible arbitrary fstate-sha256 string: derive the allowed hash
from an actual locally pinned base with the exact model/revision metadata.
"""
from __future__ import annotations

from pathlib import Path


def allowed_eval_revisions(room_root, descriptor, *, profile=None, verify_base=False):
    """Return exact allowed training revisions for one room/profile.

    The cheap GUI discovery checks metadata; the isolated EVAL worker can set
    verify_base=True to hash the pinned .fstate bytes before restoring weights.
    No checkpoint, journal, generation or room metadata is ever written.
    """
    expected_id, hub_revision = descriptor['id'], descriptor['revision']
    allowed={hub_revision}
    if room_root is None:
        return allowed
    root=Path(room_root).resolve(strict=True)
    from .room_manifest import load_manifest, manifest_digest
    room=load_manifest(root/'manifest.json')
    if (room['model']['id'],room['model']['revision']) != (expected_id,hub_revision):
        raise ValueError('checkpoint room model/revision descriptor mismatch')
    digest=manifest_digest(room)
    base=None
    sharded=None
    if profile is not None:
        # A profile-specific launch pin is the authority for a manual genesis;
        # it is not the mutable value of the most recent GUI form.
        from .restart_policy import read_policy
        journal=root/'peers'/profile/'events.sqlite3'
        if (root/'peers'/profile).is_dir() and not (root/'peers'/profile).is_symlink():
            policy=read_policy(journal,digest)
            if policy is not None:
                if policy.get('base'):
                    base=Path(policy['base'])
                if policy.get('sharded_base_manifest'):
                    sharded=Path(policy['sharded_base_manifest'])
    if base is None and sharded is None:
        # Legacy GUI rooms can predate the launch-pin sidecar. Accept only
        # immutable standard per-room genesis files, never arbitrary paths.
        from .live_initialization import room_initialization
        mode=room_initialization(room)
        candidates={'random':'genesis.random.fstate',
                    'config':'genesis.config.fstate',
                    'pretrained':'genesis.fstate'}
        candidate=root/candidates[mode]
        if candidate.is_file() and not candidate.is_symlink():
            base=candidate
    if base is not None and base.is_file() and not base.is_symlink():
        from .state import inspect_state, verify_state, semantic_state_manifest_sha256
        info=(verify_state(base,max_bytes=2048*1024**3) if verify_base else
              inspect_state(base,max_bytes=2048*1024**3))
        if (info['model_id'],info['revision']) == (expected_id,hub_revision):
            allowed.add('fstate-sha256:'+semantic_state_manifest_sha256(info))
    if sharded is not None and sharded.is_file() and not sharded.is_symlink():
        # A generation base must match the pinned room's model identity.
        from .shards import read_manifest, semantic_shard_sha256, verify_shards
        info=read_manifest(sharded,max_state_bytes=2048*1024**3)
        if (info['model_id'],info['revision']) == (expected_id,hub_revision):
            if verify_base:
                store=Path(policy['sharded_base_store'])
                if store.is_symlink() or not store.is_dir():
                    raise ValueError('pinned generation base object store missing')
                verify_shards(info,store)
            allowed.add('fstate-sha256:'+semantic_shard_sha256(info))
    return allowed


def require_checkpoint_identity(state, descriptor, *, allowed_revisions):
    if state['model_id']!=descriptor['id']:
        raise ValueError('checkpoint model ID differs from selected room')
    if state['revision'] not in allowed_revisions:
        preview=str(state['revision'])[:80]
        raise ValueError('checkpoint revision is not the selected room pinned genesis: '+preview)
