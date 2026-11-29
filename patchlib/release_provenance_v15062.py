"""v150.62 exact runtime source provenance for resident-model EVAL."""
from __future__ import annotations
import hashlib
from pathlib import Path
RELEASE='150.62'
FILES=('elasticnet.py', 'checkpoint_retention_v15059.py', 'online_storage_gc_v15057.py', 'gui_shard_gc_v15053.py', 'storage_budget_v15057.py', 'epoch_trainer_boot_v52.py', 'epoch_inplace_model_v15056.py', 'shards.py', 'snapshot_safetensors.py', 'live_eval.py', 'gui.py', 'webview_controller.py', 'live_eval_cache.py')
EXPECTED_SHA256={'elasticnet.py': '5daf56a69f85c9622d89cb28789397b491d9c405e5fe891ea3c5835ea4b54d35', 'checkpoint_retention_v15059.py': '85a827c05bb1d6e6e5ee76b0726a8a395d2b8e15ad761a9864cfea45dc9ff806', 'online_storage_gc_v15057.py': 'f2d1f9d177cbba88dbae36a1ce41b377e8e3fa6613add0ae2405bf0218e6e1a6', 'gui_shard_gc_v15053.py': '09378b3218fcc1b25654dac0e114815e7524138c24995b9b62b37567dbe2acd8', 'storage_budget_v15057.py': '59495f322d1664d4ff3e8a129b25d31a5c0296ad63304d752ba77d53079b789f', 'epoch_trainer_boot_v52.py': '2a95351f69f9f80b5f3ddb4656e12d8f6cfc521cb0e41f80bec9824e5a82f866', 'epoch_inplace_model_v15056.py': '597e58cfab77517601b8ec5309e05606b1b7866a47deaa1fb613c4571181440f', 'shards.py': 'baa61c22211f5d3402f9e8847b8bd494d6bca0274370b93bd2cb62385953ba64', 'snapshot_safetensors.py': '80e7df0dcc612210a84e0ae01d242321040e7e46da067171e4ffacbe6f06b004', 'live_eval.py': 'c35426167acb7ac61c58fd2e6ec3a8f3d3008ea2650f5cfc56b86a3f89608867', 'gui.py': '29d975e1e6c1b3be0ce52ce8378edd1957253b23ca9edeb95128c9c4fe3b3075', 'webview_controller.py': 'a060c0ddf1783285b301f138100324b66942214866930f8a562aa50438fca4e1', 'live_eval_cache.py': '7f7e77d96b23dc50989be72b2acec4e6cf3158e8a69cb3979dacdadf6a078787'}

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
