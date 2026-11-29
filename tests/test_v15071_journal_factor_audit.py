"""Static-audit regressions; intended for the next consolidated test run."""
import hashlib
import os
import sqlite3

import pytest
import torch

from patchlib import core, elastic, event_archive
from patchlib.core import PatchError


def test_failed_database_open_releases_trainer_lock(tmp_path, monkeypatch):
    path = tmp_path / 'events.db'
    with monkeypatch.context() as m:
        def fail(*args, **kwargs):
            raise sqlite3.OperationalError('injected open failure')
        m.setattr(elastic.sqlite3, 'connect', fail)
        with pytest.raises(sqlite3.OperationalError, match='injected'):
            elastic.EventJournal(path, 'a'*64)
    journal = elastic.EventJournal(path, 'a'*64)
    journal.close()
    journal.close()


def test_invalid_reserve_does_not_create_journal(tmp_path):
    path = tmp_path / 'events.db'
    with pytest.raises(ValueError, match='minimum free'):
        elastic.EventJournal(path, 'a'*64, min_free_mib=-1)
    assert not path.exists()
    assert not (tmp_path / 'events.db.train.lock').exists()


def test_relative_path_can_be_reopened(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    journal = elastic.EventJournal('relative.db', 'a'*64)
    journal.close()
    journal = elastic.EventJournal('relative.db', 'a'*64)
    journal.close()


def test_recovery_streams_last_frame_and_checks_corruption(tmp_path, monkeypatch):
    path = tmp_path / 'events.db'
    wire = b'x' * (9 * 1024 * 1024)
    journal = elastic.EventJournal(path, 'a'*64, min_free_mib=0)
    journal.append('peer', 1, wire)
    journal.close()
    def no_materialization(*args):
        raise AssertionError('recovery must not materialize the event')
    monkeypatch.setattr(event_archive, 'read_frame', no_materialization)
    journal = elastic.EventJournal(path, 'a'*64)
    journal.close()
    with open(event_archive.payload_path(path), 'r+b') as f:
        f.seek(-1, os.SEEK_END)
        f.write(b'!')
    with pytest.raises(PatchError, match='checksum'):
        elastic.EventJournal(path, 'a'*64)


def test_archive_short_read_fallback(tmp_path, monkeypatch):
    wire = b'0123456789' * 100
    with open(tmp_path / 'log', 'w+b') as f:
        offset, size = event_archive.append_frame(f.fileno(), wire)
        original = os.pread
        def short(fd, n, pos):
            return original(fd, min(n, 73), pos)
        monkeypatch.setattr(event_archive.os, 'pread', short)
        assert event_archive.read_frame(f.fileno(), offset, size, len(wire), hashlib.sha256(wire).hexdigest()) == wire


def test_wide_input_selects_hybrid_without_expanding(monkeypatch):
    rank = 32
    parts = [torch.empty(32, rank), torch.empty(8193, rank),
             torch.empty(32, rank), torch.empty(8193, rank)]
    expected = object()
    monkeypatch.setattr(core, '_loha_hybrid_factor_product', lambda *a, **k: expected)
    assert core._linear_factor_product(torch.empty(1, 8193), parts, 'loha', rank, rank) is expected


def test_denied_frozen_cache_runs_outside_global_lock(monkeypatch):
    spec = core.FactorDelta((8, 8), 'loha', 2, 2)
    frozen = core.FrozenDelta(spec, list(spec.parts))
    monkeypatch.setattr(core, '_reserve_frozen_cache', lambda n: False)
    expected = object()
    def check(*args, **kwargs):
        assert not core._FROZEN_CACHE_BUILD_LOCK.locked()
        return expected
    monkeypatch.setattr(core, '_linear_factor_product', check)
    assert frozen.linear_update(torch.empty(1, 8)) is expected


def test_transposed_linear_heuristic_counts_input_positions(monkeypatch):
    monkeypatch.setenv("KCIA_FAST_FACTOR_LINEAR", "1")
    overlay = core.Overlay(core.FactorDelta((128, 8), 'lora', 2, 2))
    base = torch.zeros(128, 8)
    # 4 input positions, not 64; 4*272 <= 2*1024, 64*272 > 2*1024.
    assert overlay.fast_linear_eligible(torch.zeros(4, 128), base, transposed=True)
