"""Static audit regression cases; no model or network required."""
import os
from pathlib import Path
from patchlib.diagnostic_files import cap_log, log_tail, cleanup_eval_scratch, CompletedLogs
from patchlib.live_telemetry import LocalTelemetry, recent_samples


def test_log_cap_keeps_append_descriptor_valid(tmp_path):
    path=tmp_path/'worker.log'
    with path.open('ab') as f:
        f.write(b'abcdefgh'); f.flush()
        assert log_tail(path,3)=='fgh'
        cap_log(path,limit=4)
        f.write(b'next'); f.flush()
    assert path.read_bytes()==b'next'


def test_log_cap_rejects_hardlink(tmp_path):
    p=tmp_path/'original';p.write_bytes(b'abc')
    link=tmp_path/'log';os.link(p,link)
    cap_log(link,limit=1)
    assert p.read_bytes()==b'abc'


def test_retire_only_owned_paths(tmp_path):
    paths=[tmp_path/f'{i}.log' for i in range(4)]
    for p in paths:p.write_text('log')
    logs=CompletedLogs(keep=2)
    for p in paths[:3]:logs.retire(p)
    assert not paths[0].exists()
    assert all(p.exists() for p in paths[1:])


def test_eval_cleanup_preserves_result(tmp_path):
    token='a'*24
    paths=[tmp_path/(token+s) for s in ('.input.json','.output.tmp','.output.json','.log')]
    for p in paths:p.write_text('data')
    cleanup_eval_scratch(paths[2])
    assert not paths[0].exists() and not paths[1].exists()
    assert paths[2].exists() and paths[3].exists()


def test_resume_long_torn_record(tmp_path):
    path=tmp_path/'history.jsonl'
    t=LocalTelemetry(path)
    t.record(steps=9,loss=1.,emitted=0,inbound_applied=0,inbox=0,channels=0,force=True)
    t.close()
    before=path.read_bytes()
    with path.open('ab') as f:f.write(b'x'*200000)
    t=LocalTelemetry(path,append=True)
    assert path.read_bytes()==before
    assert t.steps_offset==10
    t.close()
