from patchlib.release_provenance_v15057 import RELEASE, runtime_source_status

def test_release_integrity_15057():
    assert RELEASE=='150.57'
    assert runtime_source_status()['integrity']=='mixed-or-modified'  # superseded by v150.58
