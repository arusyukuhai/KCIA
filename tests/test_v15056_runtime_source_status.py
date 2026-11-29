"""The running process must state whether the exact new code is imported."""
from patchlib.release_provenance_v15056 import (
    RELEASE,FILES,EXPECTED_SHA256,runtime_source_status,emit_runtime_source_status)


def test_v15056_integrity_and_executed_modules():
    assert RELEASE=='150.56'
    result=runtime_source_status()
    assert result['integrity']=='mixed-or-modified'  # superseded by v150.58
    assert result['files']!=EXPECTED_SHA256  # newer code detected
    assert 'epoch_inplace_model_v15056.py' in FILES
    lines=[]
    emit_runtime_source_status(printer=lambda msg,**k:lines.append(msg))
    assert 'release=150.56 integrity=mixed-or-modified' in lines[0]
    assert 'source=' in lines[0]


def test_stale_runtime_sources_do_not_claim_match(tmp_path):
    for name in FILES:(tmp_path/name).write_text('stale',encoding='ascii')
    assert runtime_source_status(root=tmp_path)['integrity']=='mixed-or-modified'
