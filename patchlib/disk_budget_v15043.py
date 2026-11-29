"""Conservative disk policy for a trainer whose signed log is authoritative.

CLI users retain the explicit 1024 MiB default; the desktop profile passes
512 MiB.  Signed event append independently checks the actual payload size,
8 MiB transaction headroom and reserve.  Never auto-delete trusted snapshots.
"""
from __future__ import annotations

GUI_MIN_FREE_MIB = 512


def can_skip_empty_founder_resume(cursor, carried, confirmed_local_founder):
    """Only a locally marked genesis founder with no signed changes.

    A joined peer with zero local events may depend on a verified full remote
    snapshot, so zero events alone is NOT sufficient to discard the cache.
    """
    return (confirmed_local_founder is True
            and isinstance(cursor,dict)
            and cursor.get('count') == 0
            and cursor.get('rowid') == 0
            and cursor.get('used') == 0
            and carried is None)
