"""Cold-join in-process restart must not confuse auto roster with manual override."""
from pathlib import Path
from types import SimpleNamespace
import sys
import pytest
from patchlib import cli
from patchlib.core import PatchError
from patchlib.certified_cold_join_v15015 import CertifiedColdJoinReady
from patchlib.roomid import auto_identity


def test_retry_drops_only_generated_committee_pin(tmp_path):
    j=tmp_path/'events.sqlite3'
    args=SimpleNamespace(journal=j,generation_auto_v88=True,
        generation_v1_committee=Path(str(j)+'.generation-autopinned-v88.json'), peer_id='peer')
    assert cli._prepare_automatic_committee_retry(args) is True
    assert args.generation_v1_committee is None
    assert cli._prepare_automatic_committee_retry(args) is False
    manual=SimpleNamespace(journal=j,generation_auto_v88=True,
        generation_v1_committee=tmp_path/'manually-supplied-committee.json')
    with pytest.raises(PatchError,match='manual generation committee override'):
        cli._prepare_automatic_committee_retry(manual)
    assert manual.generation_v1_committee.name=='manually-supplied-committee.json'
    other=SimpleNamespace(journal=j,generation_auto_v88=False,
        generation_v1_committee=tmp_path/'manual.json')
    assert cli._prepare_automatic_committee_retry(other) is False
    assert other.generation_v1_committee==tmp_path/'manual.json'


def test_certified_cold_join_same_process_restarts_without_manual_override(tmp_path,monkeypatch):
    import patchlib.elasticnet as elasticnet
    import patchlib.hf_disk_preflight_v101 as preflight
    journal=tmp_path/'events.sqlite3'
    original=tmp_path/'owner-verified-model.fstate'; original.write_bytes(b'do not alter owner state')
    journal.write_bytes(b'do not alter source journal')
    marker=tmp_path/'events.sqlite3.live-epoch'/'active-epoch.json'
    marker.parent.mkdir()
    marker.write_text('{"signed":"the worker prevalidated this pointer"}')
    auto_pinned=Path(str(journal)+'.generation-autopinned-v88.json')
    auto_pinned.write_text('{"keys":"owner-signed roster validated by AutoCommittee"}')
    attempts=[]
    async def pretend_train(args,**kwargs):
        attempts.append((args.peer_id,args.generation_v1_committee))
        if len(attempts)==1:
            assert args.generation_auto_v88
            assert args.generation_v1_committee is None
            args.peer_id=auto_identity(Path(str(args.journal)+'.identity.pem'))[0]
            # Real worker sets this when an owner-signed roster is learned.
            args.generation_v1_committee=auto_pinned
            raise CertifiedColdJoinReady(epoch=15,genesis='e'*64,
                manifest='a'*64,room=args.room_id,root_genesis='b'*64)
        assert len(attempts)==2
        assert args.generation_v1_committee is None, 'same-process retry still has auto-generated committee path'
        assert args.peer_id is None, 'crypto ID must be reloaded from pinned identity'
        assert marker.read_text().startswith('{"signed"')
        assert original.read_bytes()==b'do not alter owner state'
        assert journal.read_bytes()==b'do not alter source journal'
        assert auto_pinned.is_file(), 'owner-signed pin must remain on disk'

    monkeypatch.setattr(elasticnet,'train_elastic',pretend_train)
    monkeypatch.setattr(preflight,'preflight_training_resources',lambda args:None)
    monkeypatch.setattr(sys,'argv',[
        'patchlib.cli','train-live','--mode','elastic',
        '--room-id','9Ek519bAwBPxLfqEdQlbAkzU_lb1NxM5',
        '--model','roneneldan/TinyStories-1M','--revision','a'*40,
        '--room-manifest',str(tmp_path/'manifest.json'),
        '--ws','wss://signal.kcia.tech/ws',
        '--state-base',str(original),'--journal',str(journal),
        '--device','cpu','--generation-auto-v88',
    ])
    cli.main()
    assert len(attempts)==2


def test_original_cli_guard_still_rejects_manual_committee(tmp_path,monkeypatch):
    """The helper runs *only* inside retry catches, not before first validation."""
    from patchlib import elasticnet
    from patchlib.hf_disk_preflight_v101 import preflight_training_resources
    # This invariant is validated by the actual argument precondition in
    # train_elastic; inspect the function source to prevent a future
    # over-broad `allow generated path` startup bypass.
    import inspect
    code=inspect.getsource(elasticnet.train_elastic)
    assert "if not room_only or getattr(args,'generation_v1_committee',None):" in code
    assert "raise PatchError('automatic committee requires a signed room and no manual committee override')" in code


def test_auto_genesis_retry_drops_prior_journal_automatic_committee(tmp_path,monkeypatch):
    """Genesis promotion changes journal path; clear the old journal's auto pin first."""
    import patchlib.elasticnet as elasticnet
    import patchlib.genesis_autosync_v1509 as autosync
    import patchlib.bootstrap as bootstrap
    import patchlib.hf_disk_preflight_v101 as preflight
    from patchlib.genesis_autosync_v1509 import AutoGenesisReceived
    journal=tmp_path/'old.sqlite3'
    replacement=tmp_path/'owner-root.sqlite3'
    owner_base=tmp_path/'owner-base.fstate'
    owner_base.write_bytes(b'preserved owner base')
    pinned=Path(str(journal)+'.generation-autopinned-v88.json')
    pinned.write_text('signed pin must not be deleted')
    steps=[]
    async def pretend_train(args, **kwargs):
        steps.append((Path(args.journal),args.peer_id,args.generation_v1_committee))
        if len(steps)==1:
            assert args.generation_v1_committee is None
            args.peer_id=auto_identity(Path(str(args.journal)+'.identity.pem'))[0]
            args.generation_v1_committee=pinned
            raise AutoGenesisReceived(file=tmp_path/'owner-download',attestation={},
                original_journal=journal,original_base=tmp_path/'old-base',
                manifest={},room=args.room_id,context={},max_bytes=1024)
        assert len(steps)==2
        assert args.generation_v1_committee is None
        assert args.peer_id is None
        assert Path(args.journal)==replacement
        assert pinned.read_text()=='signed pin must not be deleted'

    monkeypatch.setattr(elasticnet,'train_elastic',pretend_train)
    monkeypatch.setattr(autosync,'promote_received',lambda args,downloaded:{
        'journal':str(replacement),'base':str(owner_base)})
    monkeypatch.setattr(autosync,'restore_receipt',lambda args:False)
    monkeypatch.setattr(bootstrap,'ensure_state',lambda args,**kwargs:None)
    monkeypatch.setattr(preflight,'preflight_training_resources',lambda args:None)
    monkeypatch.setattr(sys,'argv',[
        'patchlib.cli','train-live','--mode','elastic',
        '--room-id','9Ek519bAwBPxLfqEdQlbAkzU_lb1NxM5',
        '--model','roneneldan/TinyStories-1M','--revision','a'*40,
        '--room-manifest',str(tmp_path/'manifest.json'),
        '--ws','wss://signal.kcia.tech/ws',
        '--journal',str(journal), '--device','cpu',
        '--auto-state','--generation-auto-v88',
    ])
    cli.main()
    assert len(steps)==2
