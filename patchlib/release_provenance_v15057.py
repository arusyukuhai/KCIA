"""v150.57 executable source provenance for GC / budget / epoch paths."""
from __future__ import annotations
import hashlib
from pathlib import Path
RELEASE='150.57'
FILES=('elasticnet.py', 'shards.py', 'snapshot_safetensors.py', 'signed_append_wait_v15049.py', 'online_storage_gc_v15057.py', 'storage_budget_v15057.py', 'fast_resume_v85.py', 'epoch_inplace_model_v15056.py', 'release_provenance_v15056.py')
EXPECTED_SHA256={'elasticnet.py': '49077c46766d4aba695b838324aae9a10d495a3bf8fa8411d1d230cd2b17bccb', 'shards.py': 'baa61c22211f5d3402f9e8847b8bd494d6bca0274370b93bd2cb62385953ba64', 'snapshot_safetensors.py': '80e7df0dcc612210a84e0ae01d242321040e7e46da067171e4ffacbe6f06b004', 'signed_append_wait_v15049.py': 'df772047982480887e59c867337cf6e809e7f1bb0ddf0ea730620d53f23fe28f', 'online_storage_gc_v15057.py': '9248ee44bfd96e896658db4715789b778178a3f2c5411707cb3767de607283f3', 'storage_budget_v15057.py': 'ef19930665dc52ca59ff3558b22ad7c7178a57c1d5a3bce815cb7c08806a9d64', 'fast_resume_v85.py': 'a237e9a71f346391cf21309ddd55502a93a60abc7a7a91fdd108b1d23cebb746', 'epoch_inplace_model_v15056.py': '597e58cfab77517601b8ec5309e05606b1b7866a47deaa1fb613c4571181440f', 'release_provenance_v15056.py': '8d77958f7a9b769cc623c8058e17306ecc097a752bda9f1bb382e3bc6bd84b1a'}

def runtime_source_status(*,root=None):
    root=Path(root) if root is not None else Path(__file__).resolve().parent
    actual={}
    try:
        for filename in FILES:
            f=root/filename
            actual[filename]=('missing-or-symlink' if f.is_symlink() or not f.is_file()
                else hashlib.sha256(f.read_bytes()).hexdigest())
    except OSError as exc:
        return {'release':RELEASE,'root':str(root),'integrity':'unreadable','files':actual,'error':str(exc)}
    return {'release':RELEASE,'root':str(root),
            'integrity':'matched' if actual==EXPECTED_SHA256 else 'mixed-or-modified',
            'files':actual}

def emit_runtime_source_status(*,root=None,printer=print):
    result=runtime_source_status(root=root)
    printer(f'KCIA RUNTIME PROVENANCE release={RELEASE} integrity={result["integrity"]} '
            f'source={result["root"]} '+
            ' '.join(f'{k}:{v[:12]}' for k,v in result['files'].items()),flush=True)
    return result
