"""Report the ACTUAL imported KCIA code, not an archive's display filename.

A user can unzip a new package while a GUI worker still executes an older
~/Documents/GitHub/Fedpara tree. Hashes here diagnose stale/mixed installs;
they are not a cryptographic trust scheme, or a substitute for signatures.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

RELEASE = '150.56'
FILES = ('elasticnet.py','epoch_deferred_carry_v15056.py',
         'epoch_inplace_model_v15056.py','epoch_hot_swap_v45.py',
         'live_epoch_switch_v48.py','epoch_live_rebase_v52.py',
         'continual.py')
# Filled with exact SHA-256s after all source modifications are final.
EXPECTED_SHA256 = {'continual.py': '0feab9a31fee9f8a0895141ab429d2b831b131f02d9971b665e7d7d539a329ae',
 'elasticnet.py': '1ceefd73d42cd3753a4c86559ba4e28db91c88ec58aebb2d5016aebe25fd2def',
 'epoch_deferred_carry_v15056.py': '8b13b14b2033e11801183764c8d3343fe79cd211aa56b5609bf7644cc80dd3f3',
 'epoch_hot_swap_v45.py': '293a2ac9b17a123fa2c080f3174288c7a44b3ed688150b92413dec423bdd1964',
 'epoch_inplace_model_v15056.py': '597e58cfab77517601b8ec5309e05606b1b7866a47deaa1fb613c4571181440f',
 'epoch_live_rebase_v52.py': 'eb0870928fe2e3c8ac429d487745a0c305aef356c3b6bbe207a279ea97060714',
 'live_epoch_switch_v48.py': '4cfbc7d69e3282fe56e58d56dd58c9c9936fefbab57099f5b90afce01df6c42a'}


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
