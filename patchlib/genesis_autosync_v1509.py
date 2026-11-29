"""Owner-attested, data-only Genesis bootstrap for *empty* room participants.

Never infer an SHA-256 digest from a model name or user-provided seed.  The
immutable room owner's signature authenticates the source, while tensor-byte
hashes authenticate the transferred .fstate.  Old, nonempty journals are never
modified, replayed under another root, or automatically migrated.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
from dataclasses import dataclass

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from .core import PatchError, _canonical_json
from .room_manifest import manifest_digest, validate_manifest
from .auto_committee_v88 import _owner_private, validate_owner
from .state import inspect_state, semantic_state_sha256, verify_state

PROTOCOL = 'kcia-owner-genesis-bootstrap-v1'
HEX = frozenset('0123456789abcdef')


def sha256_file(path: Path) -> str:
    digest=hashlib.sha256()
    with Path(path).open('rb') as inp:
        for piece in iter(lambda: inp.read(1<<20), b''):
            digest.update(piece)
    return digest.hexdigest()


def context_digest(genesis_input: dict) -> str:
    """Immutable model, layout, optimizer, objective context *except* base bytes."""
    if not isinstance(genesis_input,dict) or 'checkpoint_sha256' not in genesis_input:
        raise PatchError('missing canonical genesis base digest')
    stable={k:v for k,v in genesis_input.items() if k!='checkpoint_sha256'}
    # Loading a .fstate deliberately replaces the Hugging Face revision with
    # fstate-sha256:<semantic>. The revision itself therefore changes when the
    # Genesis bytes change, even though the *model definition* is identical.
    if str(stable.get('revision','')).startswith('fstate-sha256:'):
        stable['revision']='fstate-sha256:<owner-signed-base>'
    return hashlib.sha256(_canonical_json(stable)).hexdigest()


def _hex(value):
    return isinstance(value,str) and len(value)==64 and all(c in HEX for c in value)


def attest_source(*, manifest:dict, manifest_path:Path, room:str,
                  genesis_input:dict, genesis:str, archive:Path, max_bytes:int):
    """Only the room owner can authorize the canonical genesis for auto-import.

    Returns None on peers without the owner's private key.  No signature key is
    exported, and custom/streaming/sharded initializations are not reinterpreted.
    """
    manifest=validate_manifest(manifest)
    if manifest.get('version')!=2 or 'generation' not in manifest:
        return None
    owner=validate_owner(manifest)
    private=_owner_private(Path(manifest_path).parent/'generation-owner.pem',owner)
    if private is None:
        return None
    archive=Path(archive)
    if archive.is_symlink() or not archive.is_file() or archive.stat().st_size > max_bytes+64*1024**2:
        return None
    verified=verify_state(archive,max_bytes=max_bytes)
    semantic=semantic_state_sha256(archive)
    if (verified['model_id'],verified['revision']) != (
            manifest['model']['id'], manifest['model']['revision']):
        raise PatchError('owner genesis archive is for another model/revision')
    if genesis_input.get('checkpoint_sha256') != semantic:
        raise PatchError('owner genesis source differs from active training baseline')
    derived=hashlib.sha256(_canonical_json(genesis_input)).hexdigest()
    if derived != genesis:
        raise PatchError('owner genesis attestation root differs from running trainer')
    payload={'protocol':PROTOCOL, 'room':room,'manifest':manifest_digest(manifest),
             'genesis':genesis,'context':context_digest(genesis_input),
             'semantic':semantic,'resolved_revision':genesis_input['revision'],
             'file_sha256':sha256_file(archive),
             'file_bytes':archive.stat().st_size,
             'model_id':verified['model_id'],'revision':verified['revision']}
    signature=base64.b64encode(private.sign(_canonical_json(payload))).decode('ascii')
    return {'payload':payload,'signature':signature}


def validate_attestation(wire, *, manifest:dict, room:str, genesis_input:dict,
                         max_bytes:int, announced_genesis=None,
                         announced_generation_root=None, announced_generation_v1=False):
    """Require a signed owner statement AND the locally recomputed root.

    A stolen room link or a peer's own signed HELLO cannot redefine the
    room root.  Unrelated optimizer settings are rejected rather than guessed.
    """
    manifest=validate_manifest(manifest)
    if manifest.get('version')!=2 or 'generation' not in manifest:
        raise PatchError('room has no pinned genesis authority')
    if not isinstance(wire,dict) or set(wire)!={'payload','signature'}:
        raise PatchError('invalid owner genesis attestation')
    p=wire['payload']; signature=wire['signature']
    fields={'protocol','room','manifest','genesis','context','semantic','resolved_revision',
            'file_sha256','file_bytes','model_id','revision'}
    if not isinstance(p,dict) or set(p)!=fields:
        raise PatchError('malformed genesis attestation payload')
    if (p['protocol']!=PROTOCOL or p['room']!=room or
        p['manifest']!=manifest_digest(manifest) or
        p['model_id']!=manifest['model']['id'] or
        p['revision']!=manifest['model']['revision'] or
        p['context']!=context_digest(genesis_input)):
        raise PatchError('owner genesis attestation has different room/model/layout/protocol')
    if (not all(_hex(p[k]) for k in ('genesis','context','semantic','file_sha256')) or
        type(p['file_bytes']) is not int or not 0 < p['file_bytes']<=max_bytes+64*1024**2):
        raise PatchError('invalid owner genesis digest or size')
    if announced_genesis is not None:
        # The owner's attestation authenticates the IMMUTABLE original model
        # root. A trainer running in a later, certified epoch advertises the
        # CURRENT epoch in HELLO.genesis and the original root separately in
        # HELLO.generation_root. Both fields are inside the signed HELLO.
        # Do not reject such peers before downloading the owner-signed base.
        # This exception permits ONLY read-only Genesis bootstrap; it never
        # authenticates active-epoch updates or their certification.
        if not _hex(announced_genesis):
            raise PatchError('invalid signed peer HELLO genesis')
        if p['genesis']!=announced_genesis and not (
                announced_generation_v1 is True and
                announced_generation_root==p['genesis']):
            raise PatchError('owner Genesis root differs from signed peer HELLO genesis/generation_root')
    expected_input={**genesis_input,'checkpoint_sha256':p['semantic']}
    local_resolved=str(genesis_input.get('revision',''))
    if local_resolved.startswith('fstate-sha256:'):
        if p['resolved_revision']!='fstate-sha256:'+p['semantic']:
            raise PatchError('owner claimed a mismatched resolved .fstate revision')
        expected_input['revision']=p['resolved_revision']
    elif p['resolved_revision']!=local_resolved:
        raise PatchError('owner revision does not match locally pinned model revision')
    if hashlib.sha256(_canonical_json(expected_input)).hexdigest()!=p['genesis']:
        raise PatchError('owner claim is inconsistent with canonical genesis computation')
    if (not isinstance(signature,str) or len(signature)>128):
        raise PatchError('invalid owner genesis signature encoding')
    try:
        validate_owner(manifest).verify(base64.b64decode(signature,validate=True),_canonical_json(p))
    except (ValueError, InvalidSignature,TypeError,binascii.Error) as exc:
        raise PatchError('genesis was not signed by the pinned room owner') from exc
    return p


def check_received_archive(path:Path, attestation:dict, *, manifest:dict,
                           room:str, genesis_input:dict, max_bytes:int):
    p=validate_attestation(attestation,manifest=manifest,room=room,
                           genesis_input=genesis_input,max_bytes=max_bytes)
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size!=p['file_bytes']:
        raise PatchError('received Genesis is missing, a symlink, or wrong size')
    if sha256_file(path)!=p['file_sha256']:
        raise PatchError('Genesis archive SHA-256 differs from the owner signature')
    meta=verify_state(path,max_bytes=max_bytes)
    if (meta['model_id'],meta['revision'])!=(p['model_id'],p['revision']):
        raise PatchError('Genesis archive has the wrong model or revision')
    if semantic_state_sha256(path)!=p['semantic']:
        raise PatchError('Genesis tensors do not match the owner-attested semantic hash')
    return p


def empty_unready_journal(journal:Path) -> bool:
    """Read-only fail-closed guard.  A resumed/initialized trainer cannot migrate."""
    journal=Path(journal)
    if journal.is_symlink():return False
    if not journal.exists():return True
    if not journal.is_file():return False
    try:
        with sqlite3.connect(f'file:{journal.as_posix()}?mode=ro',uri=True,timeout=1) as db:
            if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='events'").fetchone():return False
            if db.execute('SELECT 1 FROM events LIMIT 1').fetchone():return False
            if db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='meta'").fetchone():
                if not db.execute("SELECT 1 FROM meta WHERE name='genesis'").fetchone():return False
                if db.execute("SELECT 1 FROM meta WHERE name='initial_ready' AND value='1'").fetchone():return False
            else:return False
                # room_confirmed is mere WSS presence, not model/signed-history
                # readiness; a cold join typically has it before source sync.
            return True
    except (sqlite3.Error,OSError):
        return False


@dataclass
class AutoGenesisReceived(Exception):
    file: Path
    attestation: dict
    original_journal: Path
    original_base: Path
    manifest: dict
    room: str
    context: dict
    max_bytes: int

    def __str__(self):
        return 'owner-attested Genesis downloaded; restart with isolated journal after verification'


def _write_atomic_json(path:Path, value:dict):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink():raise PatchError('unsafe symlink at auto-genesis receipt')
    raw=_canonical_json(value)+b'\n'
    tmp=path.with_name('.'+path.name+'.'+secrets.token_hex(8)+'.tmp')
    fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
    try:
        with os.fdopen(fd,'wb') as fp:
            fp.write(raw);fp.flush();os.fsync(fp.fileno())
        os.replace(tmp,path)
        if hasattr(os,'O_DIRECTORY'):
            directory=os.open(path.parent,os.O_RDONLY|os.O_DIRECTORY)
            try:os.fsync(directory)
            finally:os.close(directory)
    finally:tmp.unlink(missing_ok=True)


def receipt_path(journal:Path) -> Path:
    return Path(str(journal)+'.genesis-autosync.json')


def promote_received(args, downloaded:AutoGenesisReceived) -> dict:
    """After the trainer has closed its SQLite journal, commit isolated pin.

    Never touch original base/journal.  An interrupted promotion is retryable;
    incomplete receipt means the original source remains untouched.
    """
    current=Path(args.journal).expanduser().resolve()
    if current!=downloaded.original_journal or not empty_unready_journal(current):
        raise PatchError('refusing Genesis auto-sync: original journal contains history or confirmed room state')
    p=check_received_archive(downloaded.file,downloaded.attestation,
        manifest=downloaded.manifest,room=downloaded.room,
        genesis_input=downloaded.context,max_bytes=downloaded.max_bytes)
    canonical=current.with_name('genesis.owner-'+p['genesis'][:20]+'.fstate')
    if canonical.exists():
        if canonical.is_symlink() or sha256_file(canonical)!=p['file_sha256']:
            raise PatchError('existing canonical genesis is conflicting or a symlink')
    else:
        # Copy rather than overwrite/unlink the validated incoming source.  It
        # remains recoverable if disk/receipt commit is interrupted.
        tmp=canonical.with_name('.'+canonical.name+'.'+secrets.token_hex(8)+'.part')
        fd=os.open(tmp,os.O_WRONLY|os.O_CREAT|os.O_EXCL|getattr(os,'O_NOFOLLOW',0),0o600)
        try:
            with os.fdopen(fd,'wb') as out, Path(downloaded.file).open('rb') as inp:
                for piece in iter(lambda:inp.read(1<<20),b''):out.write(piece)
                out.flush();os.fsync(out.fileno())
            if sha256_file(tmp)!=p['file_sha256']:
                raise PatchError('Genesis copy corrupted before commit')
            os.replace(tmp,canonical)
        finally:tmp.unlink(missing_ok=True)
    new_journal=current.with_name(current.name+'.genesis-'+p['genesis'][:20]+'.sqlite3')
    if not empty_unready_journal(new_journal):
        raise PatchError('target genesis journal already has signed history; refusing migration')
    receipt={'version':1,'room':downloaded.room,'original_journal':str(current),
             'original_base':str(downloaded.original_base), 'base':str(canonical),
             'journal':str(new_journal),'attestation':downloaded.attestation}
    _write_atomic_json(receipt_path(current),receipt)
    return receipt


def restore_receipt(args) -> bool:
    """Apply a previously verified local owner pin on subsequent GUI starts."""
    if not (getattr(args,'auto_state',False) and getattr(args,'room_manifest',None)
            and getattr(args,'room_id',None)):
        return False
    original=Path(args.journal).expanduser().resolve()
    path=receipt_path(original)
    if not path.is_file() or path.is_symlink():return False
    if not empty_unready_journal(original):
        raise PatchError('auto-genesis receipt exists but original journal is no longer empty; refuse unsafe fork')
    data=json.loads(path.read_text(encoding='utf8'))
    if not isinstance(data,dict) or set(data)!={'version','room','original_journal','original_base','base','journal','attestation'} or data['version']!=1 or data['room']!=args.room_id or data['original_journal']!=str(original):
        raise PatchError('malformed owner Genesis auto-sync receipt')
    base=Path(data['base']); journal=Path(data['journal']);root=original.parent
    if (base.is_symlink() or not base.is_file() or base.parent!=root or
        journal.parent!=root or not journal.name.startswith(original.name+'.genesis-') or
        not str(base.name).startswith('genesis.owner-')):
        raise PatchError('unsafe Genesis auto-sync receipt path')
    room_manifest_path=Path(args.room_manifest)
    manifest=validate_manifest(json.loads(room_manifest_path.read_text(encoding='utf8')))
    # Attestation signature and ownership always verified.  Full context is
    # checked again after the CLI load_model generates the canonical root.
    wire=data['attestation'];p=wire.get('payload',{}) if isinstance(wire,dict) else {}
    if (not isinstance(p,dict) or p.get('room')!=args.room_id or
        p.get('manifest')!=manifest_digest(manifest) or
        sha256_file(base)!=p.get('file_sha256')):
        raise PatchError('Genesis owner pin mismatches room/manifest/file')
    try:
        validate_owner(manifest).verify(base64.b64decode(wire['signature'],validate=True),_canonical_json(p))
    except (ValueError,InvalidSignature,TypeError,KeyError,binascii.Error) as exc:
        raise PatchError('invalid persisted owner attestation') from exc
    args.state_base=str(base)
    args.journal=journal
    args._genesis_owner_pin=wire
    print('GENESIS AUTO-SYNC: using locally pinned owner Genesis; no manual SHA/file copy',flush=True)
    return True
