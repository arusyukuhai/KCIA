"""v150.54 regression: huge signed *covered* events don't block hot epoch.

Never materialize covered record bodies: certified cut verification already
committed to their digests. Uncovered events remain bounded/verified.
"""
import asyncio
import hashlib
import inspect

import pytest

from patchlib.core import PatchError
from patchlib.epoch_carry_v46 import CrossEpochCarryArchive
from patchlib.epoch_live_rebase_v52 import StreamingCertifiedRebase
from test_epoch_live_rebase_v52 import setup, proposal, digest


@pytest.mark.asyncio
async def test_large_certified_prefix_is_not_a_carry_transfer(tmp_path):
    source,target,emit,_=setup(tmp_path)
    wire=emit()
    p=proposal({'alice':1},digest([('alice',1,hashlib.sha256(wire).hexdigest())]))
    arc=CrossEpochCarryArchive(tmp_path/'carry.db',source_genesis=source.genesis,
        target_genesis=target.genesis,certified_manifest=p['manifest'],epoch=1,cutoffs=p['cutoffs'])
    assert arc.replay(target)==0
    runner=StreamingCertifiedRebase(source.journal,arc,target,p)
    # Real-world example is ~95MB. This DB metadata simulates a covered
    # signed event larger than transfer budget WITHOUT allocating 95 MB.
    source.journal.db.execute('UPDATE events SET wire_len=? WHERE origin=? AND seq=?',
                              (192*1024**2,'alice',1))
    source.journal.db.commit()
    runner.validate_cut()  # validation must observe a STABLE source index
    progress=await runner.tick()
    assert progress.scanned==1 and progress.carried==0
    assert progress.bytes_carried==0
    assert runner.cursor==1
    assert not runner._poisoned
    arc.close();source.journal.close();target.journal.close()


@pytest.mark.asyncio
async def test_oversized_uncovered_signed_event_still_fails_closed(tmp_path):
    source,target,emit,_=setup(tmp_path)
    emit()
    p=proposal({},hashlib.sha256(b'').hexdigest())
    arc=CrossEpochCarryArchive(tmp_path/'carry.db',source_genesis=source.genesis,
        target_genesis=target.genesis,certified_manifest=p['manifest'],epoch=1,cutoffs=p['cutoffs'])
    arc.replay(target)
    runner=StreamingCertifiedRebase(source.journal,arc,target,p)
    source.journal.db.execute('UPDATE events SET wire_len=?', (256*1024**2,))
    source.journal.db.commit()
    runner.validate_cut()
    with pytest.raises(PatchError,match='uncovered carry event exceeds configured byte cap'):
        await runner.tick()
    assert runner._poisoned and runner.carried==0
    assert arc.journal.count()==0
    arc.close();source.journal.close();target.journal.close()


def test_default_budget_can_admit_real_95mb_signed_update():
    signature=inspect.signature(StreamingCertifiedRebase.__init__)
    limit=signature.parameters['max_batch_bytes'].default
    assert limit>=94_664_677
    assert limit<=256*1024**2
