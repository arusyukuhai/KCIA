"""v150.67 runtime provenance for RL integrity and logit optimization."""
from __future__ import annotations
import hashlib
from pathlib import Path
RELEASE='150.67'
FILES=('elasticnet.py', 'checkpoint_retention_v15059.py', 'online_storage_gc_v15057.py', 'gui_shard_gc_v15053.py', 'storage_budget_v15057.py', 'epoch_trainer_boot_v52.py', 'epoch_inplace_model_v15056.py', 'shards.py', 'snapshot_safetensors.py', 'live_eval.py', 'gui.py', 'webview_controller.py', 'live_eval_cache.py', 'adaptive_gossip.py', 'p2p.py', 'aggregate_wire.py', 'grpo.py', 'eval_chat.py', 'kcia_eval_worker.py', 'local_training_v110.py', 'mixed_learning_v65.py', 'mixed_policy_v110.py', 'mix_gui_v66.py', 'cli_arguments_v110.py', 'peer_datasets.py', 'webview_gui.py', 'webview_lifecycle_v110.py', '../web/desktop_webview.js', '../web/desktop_webview.html', 'mixed_kernels_v110.py')
EXPECTED_SHA256={'elasticnet.py': '78774b19e04c7d107bfe1b5acf86a6e25665bdb9b8de7b02210fb5c1d53f7e62', 'checkpoint_retention_v15059.py': '85a827c05bb1d6e6e5ee76b0726a8a395d2b8e15ad761a9864cfea45dc9ff806', 'online_storage_gc_v15057.py': 'f2d1f9d177cbba88dbae36a1ce41b377e8e3fa6613add0ae2405bf0218e6e1a6', 'gui_shard_gc_v15053.py': '09378b3218fcc1b25654dac0e114815e7524138c24995b9b62b37567dbe2acd8', 'storage_budget_v15057.py': '59495f322d1664d4ff3e8a129b25d31a5c0296ad63304d752ba77d53079b789f', 'epoch_trainer_boot_v52.py': '2a95351f69f9f80b5f3ddb4656e12d8f6cfc521cb0e41f80bec9824e5a82f866', 'epoch_inplace_model_v15056.py': '597e58cfab77517601b8ec5309e05606b1b7866a47deaa1fb613c4571181440f', 'shards.py': 'baa61c22211f5d3402f9e8847b8bd494d6bca0274370b93bd2cb62385953ba64', 'snapshot_safetensors.py': '80e7df0dcc612210a84e0ae01d242321040e7e46da067171e4ffacbe6f06b004', 'live_eval.py': '845888df92f1840977ce93462d12591d930651d8f5abce79e64ee8ceaeb90521', 'gui.py': '29d975e1e6c1b3be0ce52ce8378edd1957253b23ca9edeb95128c9c4fe3b3075', 'webview_controller.py': 'b2302b80147a679c58d245148f4f79f535fcc8c394ba4327eed63f88495b50ac', 'live_eval_cache.py': '7f7e77d96b23dc50989be72b2acec4e6cf3158e8a69cb3979dacdadf6a078787', 'adaptive_gossip.py': '4f2588eb83f2c874f475f5765aad350971de0d2661925f1d21a04d0e4c689453', 'p2p.py': '0b936c64b49ff0930babe4dc887d5b62467cc566253c27d71b17dda076c01d70', 'aggregate_wire.py': 'c45e137cec784dd8766a0964479dfe42eede14e5c073f5bc44934afe68c4cdd9', 'grpo.py': 'ebdfe087f18a0316807768eeb365b342b885767bf629dcc99a24719a1450bac0', 'eval_chat.py': 'bb2eecdaf498aa437fe6cec4008bd1c003c7570c3bdb623419153831253c94c5', 'kcia_eval_worker.py': '06a9ebe7e6bf7eca84352f2ba4104bb714142536faa9be5f6ba2177d1fc09fb6', 'local_training_v110.py': '00a40c831041141dc1cc5d0f153cf850ec4af87c65507174909c3d93869583d0', 'mixed_learning_v65.py': '98a7690fd2bed45ba2074f4b984e6020900c99f3606870d6eb079efd37a076ca', 'mixed_policy_v110.py': '9516de910287a24c455ecd3c8d3652043f7a766988fb4c75decae48a1ec5dbbd', 'mix_gui_v66.py': '19daee6416ac906e764eaab57a6ee70d0f16b252504810594c0dc9fabb3ea638', 'cli_arguments_v110.py': '911ce6b5b5b33b8c0bea7f9fae311d38f1c9ac2b0faca83320060128061d3446', 'peer_datasets.py': 'aaf19cfa9f6fb3a7f9ca6acb75a6a709f9c6ef52a2acd5414fd892c09fcb2cfd', 'webview_gui.py': '628eacb7235de8552057edf1c60c14663f818de023301d705489ab65146afb13', 'webview_lifecycle_v110.py': '20e03ec19b55ce53424c89cf2f81e66053c3d7aa68fcce91ba9c03a937dce1cf', '../web/desktop_webview.js': '4bff6bce8732931057619214756679acc713e5e0dbce4cf35b9730a62866a99d', '../web/desktop_webview.html': 'cfa3f47fe44987c7ba375fabf0bbebf3edb86f0e7e57654b80d4cb8d86ebc38f', 'mixed_kernels_v110.py': '032526d292bd809c0ceda0d19bba01aa22afc5c22085de7dcf1f54b727895183'}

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
