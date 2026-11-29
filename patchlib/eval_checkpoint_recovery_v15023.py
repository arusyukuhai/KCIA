"""Safe v150.23 GUI/EVAL checkpoint recovery, without altering signed history.

GUI listing is a cheap, size-only scan. For inference, a separate worker hashes
all the content-addressed objects, chooses the newest truly intact checkpoint,
and never silently falls back to the Hugging Face base model.
"""
from __future__ import annotations

from pathlib import Path


def validate_saved_checkpoint(room_root, candidate, descriptor, *, verify_hashes=False):
    """Check the exact completed export, not the GUI's mutable current path.

    The status file is untrusted metadata.  It may not point outside the
    selected room or to a shard store belonging to a different profile.
    """
    from .shards import read_manifest, shard_map, _blob_path, verify_shards

    root = Path(room_root).resolve(strict=True)
    checkpoints = root / 'checkpoints'
    if not isinstance(candidate, str) or not candidate:
        raise ValueError('checkpoint path missing from save status')
    path = Path(candidate)
    if path.is_symlink() or not path.is_file():
        raise ValueError('checkpoint manifest missing or symlink')
    path = path.resolve(strict=True)
    if not path.is_relative_to(checkpoints):
        raise ValueError('checkpoint outside selected room')
    if path.parent.parent != checkpoints or not path.name.endswith('.shards.json'):
        raise ValueError('checkpoint file does not belong to a worker profile')
    store = root / 'models' / path.parent.name
    if store.is_symlink() or not store.is_dir():
        raise ValueError('corresponding shard store missing or symlink')
    store = store.resolve(strict=True)
    if not store.is_relative_to(root / 'models'):
        raise ValueError('shard store outside selected room')
    state = read_manifest(path, max_state_bytes=2048*1024**3)
    from .eval_identity_v15024 import allowed_eval_revisions, require_checkpoint_identity
    expected=allowed_eval_revisions(root,descriptor,profile=path.parent.name)
    require_checkpoint_identity(state,descriptor,allowed_revisions=expected)
    if verify_hashes:
        verify_shards(state, store)
    else:
        for digest, size in shard_map(state).items():
            blob = _blob_path(store, digest)
            if blob.is_symlink() or not blob.is_file() or not blob.resolve().is_relative_to(store):
                raise ValueError('missing weight shards: '+digest[:12])
            if blob.stat().st_size != size:
                raise ValueError('incomplete weight shards: '+digest[:12])
    return {'file':str(path), 'store':str(store), 'seq':state['seq']}


def select_verified_checkpoint(options, descriptor):
    """Return the first fully SHA256-valid learned checkpoint, or fail closed.

    Candidates originate from the GUI's matching room/profile scan; a worker
    repeats all checks because files can change between discovery and use.
    No checkpoint/weight data is modified by this function.
    """
    from .shards import read_manifest, verify_shards

    from .eval_identity_v15024 import allowed_eval_revisions, require_checkpoint_identity
    room_root=options.get('checkpoint_room_root')
    expected_cache={}
    original = {'checkpoint':options['checkpoint'], 'store':options['store'],
                'checkpoint_revision':options['checkpoint_revision']}
    others = options.get('checkpoint_candidates', [])
    if not isinstance(others,list) or len(others)>16:
        raise ValueError('invalid checkpoint candidate list')
    candidates = [original]
    for entry in others:
        if not isinstance(entry,dict) or set(entry) != set(original):
            raise ValueError('invalid checkpoint candidate entry')
        if entry != original and entry not in candidates:
            candidates.append(entry)
    rejected=[]
    for entry in candidates:
        name=Path(str(entry['checkpoint'])).name
        try:
            path=Path(entry['checkpoint'])
            store=Path(entry['store'])
            if path.is_symlink() or store.is_symlink():
                raise ValueError('checkpoint/store is a symlink')
            path=path.resolve(strict=True)
            store=store.resolve(strict=True)
            if not path.is_file() or not store.is_dir():
                raise ValueError('checkpoint or shard store missing')
            if room_root is not None:
                root=Path(room_root).resolve(strict=True)
                if (path.parent.parent != root/'checkpoints' or
                    store != root/'models'/path.parent.name):
                    raise ValueError('checkpoint/store outside selected room/profile')
            else:
                root=None
            state=read_manifest(path,max_state_bytes=2048*1024**3)
            cache_key=(str(root),path.parent.name)
            if cache_key not in expected_cache:
                expected_cache[cache_key]=allowed_eval_revisions(
                    root,descriptor,profile=path.parent.name,verify_base=True)
            require_checkpoint_identity(state,descriptor,
                                        allowed_revisions=expected_cache[cache_key])
            if entry['checkpoint_revision']!=state['revision']:
                raise ValueError('checkpoint revision differs from candidate metadata')
            if state['total_tensor_bytes']<=0:
                raise ValueError('empty checkpoint')
            verify_shards(state,store)
            return {'checkpoint':str(path),'store':str(store),
                    'checkpoint_revision':state['revision']},rejected
        except (OSError,ValueError,TypeError,KeyError) as exc:
            rejected.append(name+': '+type(exc).__name__+': '+str(exc)[:180])
    raise ValueError('No SHA256-valid learned checkpoint: '+'; '.join(rejected[:3]))
