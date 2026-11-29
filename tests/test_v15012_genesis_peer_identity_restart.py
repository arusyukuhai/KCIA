"""v150.12 regression: a pinned Genesis restart must rotate peer identity.

Colab v150.11 downloaded an owner-signed archive successfully but crashed
when in-process train_elastic() read the old args.peer_id with the new journal.
This test exercises the actual CLI restart control path (with a fake worker).
"""
import sys
from pathlib import Path

from patchlib import cli
from patchlib.roomid import auto_identity
from patchlib.genesis_autosync_v1509 import AutoGenesisReceived


def test_owner_genesis_in_process_restart_uses_new_journal_identity(tmp_path, monkeypatch):
    import patchlib.bootstrap as bootstrap
    import patchlib.elasticnet as elasticnet
    import patchlib.genesis_autosync_v1509 as autosync
    import patchlib.hf_disk_preflight_v101 as preflight

    original_journal = tmp_path / 'events.sqlite3'
    next_journal = tmp_path / 'events.sqlite3.genesis-owner.sqlite3'
    original_base = tmp_path / 'original.fstate'
    owner_base = tmp_path / 'owner.fstate'
    original_journal.write_bytes(b'original journal (test marker)')
    original_base.write_bytes(b'original base (test marker)')
    attestation = {'signature': 'verified-in-the-actual-promotion'}
    attempts = []

    async def pretend_train(args, **kwargs):
        attempts.append((Path(args.journal), args.peer_id))
        if len(attempts) == 1:
            assert Path(args.journal) == original_journal
            assert args.peer_id is None
            args.peer_id = auto_identity(Path(str(args.journal) + '.identity.pem'))[0]
            raise AutoGenesisReceived(
                file=tmp_path / 'download.fstate',
                attestation=attestation,
                original_journal=original_journal,
                original_base=original_base,
                manifest={}, room=args.room_id, context={}, max_bytes=1000,
            )
        assert len(attempts) == 2
        assert Path(args.journal) == next_journal
        assert args.peer_id is None, 'stale ID retained across owner Genesis restart'
        assert args.state_base == str(owner_base)
        assert args._genesis_owner_pin is attestation
        new_peer = auto_identity(Path(str(args.journal) + '.identity.pem'))[0]
        assert new_peer != old_peer[0]
        args.peer_id = new_peer

    def promote(args, downloaded):
        assert downloaded.attestation is attestation
        old_peer.append(args.peer_id)
        return {'journal': str(next_journal), 'base': str(owner_base)}

    old_peer = []
    monkeypatch.setattr(elasticnet, 'train_elastic', pretend_train)
    monkeypatch.setattr(autosync, 'promote_received', promote)
    monkeypatch.setattr(autosync, 'restore_receipt', lambda args: False)
    monkeypatch.setattr(bootstrap, 'ensure_state', lambda args, **kwargs: None)
    monkeypatch.setattr(preflight, 'preflight_training_resources', lambda args: None)
    monkeypatch.setattr(sys, 'argv', [
        'patchlib.cli', 'train-live', '--mode', 'elastic',
        '--room-id', '9Ek519bAwBPxLfqEdQlbAkzU_lb1NxM5',
        '--model', 'roneneldan/TinyStories-1M', '--revision', 'a'*40,
        '--room-manifest', str(tmp_path / 'manifest.json'),
        '--ws', 'wss://signal.kcia.tech/ws',
        '--state-base', str(original_base), '--journal', str(original_journal),
        '--auto-state', '--device', 'cpu',
    ])

    cli.main()
    assert len(attempts) == 2
    assert original_journal.read_bytes() == b'original journal (test marker)'
    assert original_base.read_bytes() == b'original base (test marker)'
    assert Path(str(original_journal) + '.identity.pem').exists()
    assert Path(str(next_journal) + '.identity.pem').exists()
