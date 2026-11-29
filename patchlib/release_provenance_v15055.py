"""Report the ACTUAL imported KCIA code, not an archive's display filename.

A user can unzip a new package while a GUI worker still executes an older
~/Documents/GitHub/Fedpara tree. Hashes here diagnose stale/mixed installs;
they are not a cryptographic trust scheme, or a substitute for signatures.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RELEASE = '150.55'
FILES = ('elasticnet.py','mps_memory_v15031.py',
         'mps_prewarm_guard_v15052.py','epoch_live_rebase_v52.py')
# Filled with exact SHA-256s after all source modifications are final.
EXPECTED_SHA256 = {'elasticnet.py': '9f80e4d4946cabfc5d36d7c73cdbdd2e96fab2139bd1d7f9f9b81ba38924fd0f',
 'epoch_live_rebase_v52.py': 'eb0870928fe2e3c8ac429d487745a0c305aef356c3b6bbe207a279ea97060714',
 'mps_memory_v15031.py': '74dc2602a8d3a086cf231ef67e4128a90a1d2b7bab47fbef425241f5f63adab7',
 'mps_prewarm_guard_v15052.py': 'ecd2193d69edd2c841fbb8a6d020f1943e2487f05c86d4eb07c2677e72450637'}


def runtime_source_status(*,root=None):
    root=Path(root) if root is not None else Path(__file__).resolve().parent
    actual={}
    try:
        for f in FILES:
            file=root/f
            if file.is_symlink() or not file.is_file():
                actual[f]='missing-or-symlink'
            else:
                actual[f]=hashlib.sha256(file.read_bytes()).hexdigest()
    except OSError as exc:
        return {'release':RELEASE,'root':str(root),'integrity':'unreadable',
                'files':actual,'error':str(exc)}
    integrity='matched' if EXPECTED_SHA256 and actual==EXPECTED_SHA256 else 'mixed-or-modified'
    return {'release':RELEASE,'root':str(root),'integrity':integrity,
            'files':actual}


def emit_runtime_source_status(*,root=None,printer=print):
    status=runtime_source_status(root=root)
    # Write a single version-bearing startup line, easy to find in pasted
    # multi-day GUI logs that append many *older* failed worker launches.
    pairs=' '.join(f'{f}:{status["files"].get(f,"")[:12]}' for f in FILES)
    printer(f'KCIA RUNTIME PROVENANCE release={status["release"]} '
            f'integrity={status["integrity"]} source={status["root"]} '
            f'{pairs}',flush=True)
    return status
