"""v150.59 exact runtime source provenance for offline checkpoint retention."""
from __future__ import annotations
import hashlib
from pathlib import Path
RELEASE='150.59'
FILES=('elasticnet.py', 'checkpoint_retention_v15059.py', 'online_storage_gc_v15057.py', 'gui_shard_gc_v15053.py', 'storage_budget_v15057.py', 'epoch_trainer_boot_v52.py', 'epoch_inplace_model_v15056.py', 'shards.py', 'snapshot_safetensors.py')
EXPECTED_SHA256={'elasticnet.py': 'a1544a39a1df7ab8b0194005d589adcb9879ddbd0fa659a5c3837157305f1669', 'checkpoint_retention_v15059.py': '85a827c05bb1d6e6e5ee76b0726a8a395d2b8e15ad761a9864cfea45dc9ff806', 'online_storage_gc_v15057.py': 'f2d1f9d177cbba88dbae36a1ce41b377e8e3fa6613add0ae2405bf0218e6e1a6', 'gui_shard_gc_v15053.py': '09378b3218fcc1b25654dac0e114815e7524138c24995b9b62b37567dbe2acd8', 'storage_budget_v15057.py': '59495f322d1664d4ff3e8a129b25d31a5c0296ad63304d752ba77d53079b789f', 'epoch_trainer_boot_v52.py': '2a95351f69f9f80b5f3ddb4656e12d8f6cfc521cb0e41f80bec9824e5a82f866', 'epoch_inplace_model_v15056.py': '597e58cfab77517601b8ec5309e05606b1b7866a47deaa1fb613c4571181440f', 'shards.py': 'baa61c22211f5d3402f9e8847b8bd494d6bca0274370b93bd2cb62385953ba64', 'snapshot_safetensors.py': '80e7df0dcc612210a84e0ae01d242321040e7e46da067171e4ffacbe6f06b004'}

def runtime_source_status(*,root=None):
    root=Path(root) if root is not None else Path(__file__).resolve().parent
    actual={}
    try:
        for filename in FILES:
            f=root/filename
            actual[filename]=('missing-or-symlink' if f.is_symlink() or not f.is_file()
                else hashlib.sha256(f.read_bytes()).hexdigest())
    except OSError as exc:
        return {'release':RELEASE,'root':str(root),'integrity':'unreadable',
                'files':actual,'error':str(exc)}
    return {'release':RELEASE,'root':str(root),
            'integrity':'matched' if actual==EXPECTED_SHA256 else 'mixed-or-modified',
            'files':actual}

def emit_runtime_source_status(*,root=None,printer=print):
    result=runtime_source_status(root=root)
    printer(f'KCIA RUNTIME PROVENANCE release={RELEASE} integrity={result["integrity"]} '
            f'source={result["root"]} '+
            ' '.join(f'{k}:{v[:12]}' for k,v in result['files'].items()),flush=True)
    return result
