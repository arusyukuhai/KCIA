from patchlib.release_provenance_v15058 import RELEASE, runtime_source_status, EXPECTED_SHA256

def test_integrity_v15058():
    assert RELEASE=='150.58'
    assert runtime_source_status()['integrity']=='matched'
    assert runtime_source_status()['files']==EXPECTED_SHA256
