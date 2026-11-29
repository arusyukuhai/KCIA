"""Fail-closed first-time adoption of a quorum-certified epoch checkpoint.

Only a NEW participant with an empty, unready root journal may use this path.
A signed quorum certificate and its complete paged cut (for v2), a verified
content-addressed effective-weight snapshot, and a locally signed admission
receipt are required.  This path is NOT a replacement for an existing member's
signed history, and does not authorize removal of any predecessor journal.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .core import PatchError, _canonical_json
from .live_epoch_switch_v48 import certified_genesis, verify_candidate_files
from .epoch_hot_swap_v45 import durable_pointer
from .online_generation import _digest


class CertifiedColdJoinReady(Exception):
    def __init__(self, *, epoch: int, genesis: str, manifest: str, room: str, root_genesis: str):
        self.epoch, self.genesis, self.manifest = epoch, genesis, manifest
        self.room, self.root_genesis = room, root_genesis
        super().__init__(f'certified cold-join epoch {epoch} ready')


def join_receipt_path(epoch_dir: Path) -> Path:
    return Path(epoch_dir) / 'certified-cold-join.json'


def _durable_receipt(path: Path, payload: bytes) -> None:
    """fsync the signed receipt before a durable epoch pointer can name it."""
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.is_symlink() or path.exists():
        raise PatchError('certified join receipt already exists')
    fd,tmp=tempfile.mkstemp(prefix='.receipt-',suffix='.tmp',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # Existence was checked before staging; this path is only reached by
        # the owner of the root epoch pointer and no remote pathname is used.
        os.replace(tmp,path)
        dirfd=os.open(path.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
        try: os.fsync(dirfd)
        finally: os.close(dirfd)
    finally:
        Path(tmp).unlink(missing_ok=True)


def root_is_empty_unready(journal_path: Path, *, expected_genesis: str) -> bool:
    """Never overwrite existing history or treat a missing journal as empty."""
    path=Path(journal_path)
    if path.is_symlink() or not path.is_file(): return False
    uri=f'file:{path.as_posix()}?mode=ro'
    try:
        with sqlite3.connect(uri, uri=True) as db:
            genesis=db.execute("SELECT value FROM meta WHERE name='genesis'").fetchone()
            if genesis is None or genesis[0]!=expected_genesis: return False
            ready=db.execute("SELECT value FROM meta WHERE name='initial_ready'").fetchone()
            if ready is not None and ready[0]=='1':return False
            count=db.execute('SELECT 1 FROM events LIMIT 1').fetchone()
            if count is not None: return False
            # Some old histories have been compacted. A clean root must not
            # carry any committed state via a materialized checkpoint.
            if db.execute("SELECT 1 FROM meta WHERE name='kcia_v96_frozen_source_cut_witness'").fetchone():
                return False
        return True
    except (sqlite3.Error,OSError,ValueError):
        return False



def certified_proposal_for_manifest(ledger, manifest: Path, *,
                                   original_journal: Path, root_genesis: str, room: str):
    """Look up local quorum evidence without expensive shard IO."""
    if ledger is None or getattr(ledger,'genesis',None)!=root_genesis:
        return None
    if not root_is_empty_unready(original_journal,expected_genesis=root_genesis):
        return None
    path=Path(manifest)
    if path.is_symlink() or not path.is_file():return None
    with path.open('rb') as fp:
        digest=hashlib.file_digest(fp,'sha256').hexdigest()
    latest=ledger.latest()
    if latest is None or latest['proposal'].get('manifest')!=digest or latest['proposal'].get('room')!=room:
        return None
    proposal=latest['proposal']
    # For compact v2 a missing frontier page prevents ledger projection.
    # Every certificate must have a pinned quorum, no skipped height.
    for i in range(1,proposal['epoch']+1):
        if ledger.certified_epoch(i) is None:return None
    return proposal

def candidate_for_cold_join(ledger, received_manifest: Path, objects: Path, *,
                            original_journal: Path, root_genesis: str,
                            room: str, model_id: str, revision: str,
                            max_state_bytes: int):
    """Verify the certified checkpoint; a generation HAVE alone is not proof."""
    if ledger is None or not root_is_empty_unready(original_journal,
                                                    expected_genesis=root_genesis):
        return None
    if getattr(ledger,'genesis',None)!=root_genesis:return None
    manifest=Path(received_manifest)
    if manifest.is_symlink() or not manifest.is_file():return None
    with manifest.open('rb') as fp:
        digest=hashlib.file_digest(fp,'sha256').hexdigest()
    latest=ledger.latest()
    if latest is None:return None
    proposal=latest['proposal']
    if proposal.get('manifest') != digest or proposal.get('room') != room:return None
    epoch=proposal['epoch']
    # Verify the full chain, not just a latest epoch number from an untrusted
    # direct peer. The ledger checks the pinned committee signatures and the
    # v2 projection verifies every page of the signed Merkle frontier.
    for number in range(1,epoch+1):
        if ledger.certified_epoch(number) is None:
            return None
    from types import SimpleNamespace
    verify_candidate_files(SimpleNamespace(manifest=manifest,store=Path(objects)),
                           proposal,max_state_bytes=max_state_bytes)
    from .shards import read_manifest
    metadata=read_manifest(manifest,max_state_bytes=max_state_bytes)
    if (metadata['model_id']!=model_id or metadata['revision']!=revision):
        raise PatchError('certified join snapshot model/revision mismatch')
    return proposal


def _receipt_payload(*,room,peer,root_genesis,proposal):
    return {'format':'kcia-certified-cold-join-v1','room':room,'peer':peer,
            'root_genesis':root_genesis,'epoch':proposal['epoch'],
            'genesis':certified_genesis(proposal),'manifest':proposal['manifest'],
            'proposal_digest':_digest(proposal)}


def _validate_receipt(path, *, room, peer, root_genesis, proposal, verifier):
    path=Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size>4096:
        raise PatchError('certified join receipt missing or unsafe')
    data=json.loads(path.read_bytes())
    expected=_receipt_payload(room=room,peer=peer,root_genesis=root_genesis,
                              proposal=proposal)
    if not isinstance(data,dict) or set(data)!={'payload','signature'} or data['payload']!=expected:
        raise PatchError('certified join receipt differs from quorum checkpoint')
    raw=_canonical_json(expected)
    verifier({'size':len(raw),'sha256':hashlib.sha256(raw).hexdigest(),'sig':data['signature']})
    return True


def validated_newcomer_boot(boot, *, epoch_dir: Path, root_journal: Path,
                            room: str, peer: str, root_genesis: str, verifier):
    path=join_receipt_path(epoch_dir)
    if not path.exists() and not path.is_symlink():return False
    if not path.is_file() or path.is_symlink() or path.stat().st_size>4096:
        raise PatchError('unsafe certified cold-join receipt')
    try:
        payload=json.loads(path.read_bytes()).get('payload',{})
    except (ValueError,UnicodeError,AttributeError) as exc:
        raise PatchError('invalid certified cold-join receipt') from exc
    if payload.get('epoch')!=boot.epoch:
        return False  # Later legitimate epochs use normal verified carry.
    if (not root_is_empty_unready(root_journal,expected_genesis=root_genesis)
            or boot.current_genesis!=certified_genesis(boot.proposal)):
        raise PatchError('certified join cannot reuse a nonempty previous journal')
    _validate_receipt(path,room=room,peer=peer,root_genesis=root_genesis,
                      proposal=boot.proposal,verifier=verifier)
    return True


def promote_certified_join(args, ready: CertifiedColdJoinReady, *,
                           signer, verifier, ledger, max_state_bytes):
    """Make a new signed epoch journal durable BEFORE publishing its pointer.

    The validated original genesis/journal remains untouched. A partial crash
    before pointer publication is idempotently recoverable, never garbage-
    collected as an untrusted local state.
    """
    from .epoch_local_stage_v53 import stage_verified_local_view
    from .elastic import EventJournal
    from .shards import read_manifest
    source=Path(args.journal)
    epoch_dir=Path(str(source)+'.live-epoch')
    if not root_is_empty_unready(source,expected_genesis=ready.root_genesis):
        raise PatchError('certified cold join refused: source has existing signed history')
    if getattr(ledger,'genesis',None)!=ready.root_genesis:
        raise PatchError('certified cold join uses wrong pinned root')
    cert=ledger.certified_epoch(ready.epoch)
    if cert is None or cert['proposal']['manifest']!=ready.manifest:
        raise PatchError('certified cold join has no verified quorum certificate')
    proposal=cert['proposal']
    if (proposal['room']!=ready.room or certified_genesis(proposal)!=ready.genesis
            or args.room_id!=ready.room):
        raise PatchError('certified join changed after preflight')
    for num in range(1,ready.epoch+1):
        if ledger.certified_epoch(num) is None:
            raise PatchError('certified chain incomplete')
    manifest=source.with_name(source.name+'.snapshots')/'incoming'/(ready.manifest+'.fmanifest')
    objects=source.with_name(source.name+'.snapshots')/'objects'
    # Full manifest+shard verification before committing a new genesis.
    stage_verified_local_view(proposal,root=epoch_dir,incoming=manifest.parent,
        objects=objects,max_state_bytes=max_state_bytes)
    pointer=epoch_dir/'active-epoch.json'
    if pointer.exists() or pointer.is_symlink():
        raise PatchError('refusing to overwrite an existing committed epoch')
    journal_path=epoch_dir/'journals'/f'epoch-{ready.epoch:08d}.sqlite3'
    if journal_path.is_symlink():raise PatchError('unsafe certified target journal')
    receipt=join_receipt_path(epoch_dir)
    payload=_receipt_payload(room=ready.room,peer=args.peer_id,
                             root_genesis=ready.root_genesis,proposal=proposal)
    raw=_canonical_json(payload)
    envelope={'payload':payload,
              'signature':signer(len(raw),hashlib.sha256(raw).hexdigest())}
    if receipt.exists() or receipt.is_symlink():
        _validate_receipt(receipt,room=ready.room,peer=args.peer_id,
                          root_genesis=ready.root_genesis,proposal=proposal,verifier=verifier)
    else:
        _durable_receipt(receipt,_canonical_json(envelope))
    if journal_path.exists():
        if not journal_path.is_file():raise PatchError('non-file certified epoch journal')
        # Prior interrupted candidate must still be empty and claim the same
        # exact derived genesis; never overwrite previously signed updates.
        with sqlite3.connect(f'file:{journal_path.as_posix()}?mode=ro',uri=True) as db:
            row=db.execute("SELECT value FROM meta WHERE name='genesis'").fetchone()
            if row is None or row[0]!=ready.genesis or db.execute('SELECT 1 FROM events LIMIT 1').fetchone():
                raise PatchError('certified epoch target is nonempty or uses another genesis')
    target=EventJournal(journal_path,ready.genesis,max_bytes=args.max_journal_gb*1024**3,
                        sync=getattr(args,'journal_sync','full').upper())
    try:
        if target.count():raise PatchError('new certified epoch journal not empty')
        with target.db:
            target.db.execute("INSERT OR REPLACE INTO meta(name,value) VALUES('initial_ready','1')")
    finally:target.close()
    # Only now publish crash-atomic pointer to already-validated shards and
    # an existing durable new journal.
    durable_pointer(pointer,epoch=ready.epoch,genesis=ready.genesis,
                    checkpoint_hash=ready.manifest)
    return journal_path
