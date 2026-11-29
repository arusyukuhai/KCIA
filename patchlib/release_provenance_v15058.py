"""v150.58: exact running source checksum for epoch-aware online GC."""
from __future__ import annotations
import hashlib
from pathlib import Path
RELEASE='150.58'
FILES=('elasticnet.py', 'online_storage_gc_v15057.py', 'storage_budget_v15057.py', 'gui_shard_gc_v15053.py', 'epoch_trainer_boot_v52.py', 'epoch_inplace_model_v15056.py', 'shards.py', 'snapshot_safetensors.py')
EXPECTED_SHA256={'elasticnet.py': '13be4d84ac429b36e1de0a961021a3d01bdfe3274f1f0fe538138d642272e068', 'online_storage_gc_v15057.py': '9d13d7a92fd384458e0ece95bf4bd6f719a574dde58dafccd13f55c2663ea794', 'storage_budget_v15057.py': '59495f322d1664d4ff3e8a129b25d31a5c0296ad63304d752ba77d53079b789f', 'gui_shard_gc_v15053.py': 'b3f8a92e002e433f5e8b7daa922cd1987ee24d5c421bb39c6e3776613cdcea58', 'epoch_trainer_boot_v52.py': '2a95351f69f9f80b5f3ddb4656e12d8f6cfc521cb0e41f80bec9824e5a82f866', 'epoch_inplace_model_v15056.py': '597e58cfab77517601b8ec5309e05606b1b7866a47deaa1fb613c4571181440f', 'shards.py': 'baa61c22211f5d3402f9e8847b8bd494d6bca0274370b93bd2cb62385953ba64', 'snapshot_safetensors.py': '80e7df0dcc612210a84e0ae01d242321040e7e46da067171e4ffacbe6f06b004'}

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
