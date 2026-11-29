"""Regression cases for v150.80; no model or WAN required."""
import io
import json
import sqlite3

from patchlib.live_telemetry import (
    _archive_record, _bounded_records, _recent_from_file, history_samples,
    recent_samples, _archive_path,
)


def _row(step, **extra):
    return (json.dumps(dict(steps=step, elapsed_s=float(step),
                           state='training', loss=3., **extra))+'\n').encode()


def test_tail_preserves_exact_record_boundary(tmp_path):
    p = tmp_path/'live.jsonl'
    first, second = _row(1), _row(2)
    p.write_bytes(first+second)
    assert [r['steps'] for r in recent_samples(p, max_bytes=len(second))] == [2]


def test_tail_uses_captured_length():
    first, second = _row(1), _row(2)
    assert _recent_from_file(io.BytesIO(first+second), max_samples=1,
                             max_bytes=16384, length=len(first))[0]['steps'] == 1


def test_archive_skips_large_corrupt_line():
    source = io.BytesIO(_row(1)+b'x'*100000+b'\n'+_row(2))
    assert [_archive_record(x)['steps'] for x in _bounded_records(source)] == [1, 2]


def test_archive_nonfinite_diagnostic_is_json_safe():
    row = _archive_record(b'{"steps":1,"elapsed_s":1,"state":"training","loss":NaN,"accuracy":1e999}\n')
    assert row['steps'] == 1
    assert 'loss' not in row and 'accuracy' not in row
    json.dumps(row, allow_nan=False)


def test_overlap_prefers_full_live_diagnostics(tmp_path):
    path = tmp_path/'live.jsonl'
    path.write_bytes(_row(1, steps_per_s=2.)+_row(2, steps_per_s=3.))
    _archive_path(path).write_bytes(_row(1))
    rows = history_samples(path, window_seconds=0, max_points=32)
    assert rows[0]['steps_per_s'] == 2.


def test_journal_count_refreshes_after_external_commit_and_rollback(tmp_path):
    from patchlib.elastic import EventJournal
    j = EventJournal(tmp_path/'events.db', '0'*64, min_free_mib=0)
    try:
        assert j.count() == 0
        traces = []
        j.db.set_trace_callback(traces.append)
        assert j.count() == 0
        assert not any('COUNT(*)' in sql for sql in traces)
        with sqlite3.connect(j.path) as other:
            other.execute('INSERT INTO events(origin,seq,digest,wire,wire_len) VALUES(?,?,?,?,?)',
                          ('peer-a',1,'0'*64,b'',0))
        assert j.count() == 1
        j.db.execute('DELETE FROM events')
        assert j.count() == 0
        j.db.rollback()
        assert j.count() == 1
    finally:
        j.close()
