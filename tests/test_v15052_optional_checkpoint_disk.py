"""v150.52: out-of-space optional exports never crash/re-certify signed events."""
import asyncio
import errno
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from patchlib.disk_health_v86 import DiskPressureError
from patchlib.optional_checkpoint_guard_v15052 import (
    estimate_effective_export_bytes,is_enospc,try_optional_sharded_export)
from patchlib.shards import export_state_sharded,read_manifest,verify_shards


def run(coro):
    return asyncio.run(coro)


async def sync_worker(fn,*args,device=None,model=None,**kwargs):
    return fn(*args,**kwargs)


def args(tmp_path):
    model=torch.nn.Linear(8,8)
    return dict(model=model,adapter=None,store=tmp_path/'shards',
      manifest=tmp_path/'checkpoints'/'out.fmanifest',worker=sync_worker,
      device='cpu',exporter=export_state_sharded,
      max_state_bytes=1024*1024,reserve_mib=512,
      model_id='test/model',revision='main',peer_id='alice',
      seq=3,shard_bytes=65536)


def test_estimate_is_only_tensor_metadata_no_materialization():
    model=torch.nn.Linear(8,8)
    assert estimate_effective_export_bytes(model)==(8*8+8)*4


def test_insufficient_capacity_skips_export_without_manifest(monkeypatch,tmp_path):
    import patchlib.optional_checkpoint_guard_v15052 as unit
    attempted=[];messages=[]
    def disk_check(path,*,additional,reserve_mib,action):
        attempted.append((str(path),additional,reserve_mib,action))
        raise DiskPressureError('test volume does not fit 2GB model')
    monkeypatch.setattr(unit,'require_space',disk_check)
    kw=args(tmp_path)
    kw['warn']=lambda msg,**opts: messages.append(msg)
    exported,reason=run(try_optional_sharded_export(**kw))
    assert (exported,reason)==(None,'disk-budget')
    assert len(attempted)==1 and attempted[0][1]>8*1024*1024
    assert not kw['manifest'].exists()
    assert not kw['store'].exists()
    assert 'signed events' in messages[0]


def test_unexpected_race_enospc_is_nonfatal_and_staging_cleaned(monkeypatch,tmp_path):
    import patchlib.optional_checkpoint_guard_v15052 as unit
    monkeypatch.setattr(unit,'require_space',lambda *a,**k:10**11)
    kw=args(tmp_path)
    kw['store'].mkdir(parents=True)
    kw['manifest'].parent.mkdir(parents=True)
    calls=[]
    def broken_export(*a,**k):
        calls.append(1)
        raise OSError(errno.ENOSPC,'No space left on device')
    kw['exporter']=broken_export
    kw['warn']=lambda *_a,**_k:None
    result,status=run(try_optional_sharded_export(**kw))
    assert result is None and status=='enospc' and calls==[1]
    assert not kw['manifest'].exists()


def test_no_swallowing_corrupt_model_or_unexpected_eio(monkeypatch,tmp_path):
    import patchlib.optional_checkpoint_guard_v15052 as unit
    monkeypatch.setattr(unit,'require_space',lambda *a,**k:10**11)
    kw=args(tmp_path)
    def broken_export(*a,**k):
        raise OSError(errno.EIO,'bad disk')
    kw['exporter']=broken_export
    with pytest.raises(OSError) as ex:run(try_optional_sharded_export(**kw))
    assert ex.value.errno==errno.EIO
    assert not is_enospc(ex.value)


def test_complete_small_model_still_creates_verified_checkpoint(tmp_path,monkeypatch):
    import patchlib.optional_checkpoint_guard_v15052 as unit
    monkeypatch.setattr(unit,'require_space',lambda *a,**k:10**11)
    kw=args(tmp_path)
    meta,status=run(try_optional_sharded_export(**kw))
    assert status=='saved'
    assert meta['total_tensor_bytes']==estimate_effective_export_bytes(kw['model'])
    assert kw['manifest'].is_file()
    verify_shards(read_manifest(kw['manifest']),kw['store'])


def test_main_shutdown_and_eval_call_guard_and_sign_only_saved():
    src=(Path(__file__).resolve().parents[1]/'patchlib'/'elasticnet.py').read_text()
    assert src.count('try_optional_sharded_export(')>=3
    segment=src[src.index("print(f'CHECKPOINT SAVE START:"):src.index("if not resource_emergency_stop and args.full_state_output:")]
    assert 'if saved is not None:' in segment
    assert segment.index('if saved is not None:')<segment.index('sign_live_checkpoint')
    assert 'CHECKPOINT ON SHUTDOWN SKIPPED' in segment


def test_mps_prewarm_blocked_while_trainer_holds_or_headroom_low():
    from patchlib.mps_prewarm_guard_v15052 import can_allocate_mps_epoch_shadow
    fake=SimpleNamespace(mps=SimpleNamespace(
        recommended_max_memory=lambda: 5400*1024**2,
        driver_allocated_memory=lambda: 3650*1024**2,
        current_allocated_memory=lambda: 1200*1024**2))
    from patchlib.mps_capacity_hold_v15049 import MpsCapacityHold
    h=MpsCapacityHold(fraction=.8)
    assert not can_allocate_mps_epoch_shadow(h,fake,device='mps')
    assert can_allocate_mps_epoch_shadow(h,fake,device='cpu')
    h.active=True
    assert not can_allocate_mps_epoch_shadow(h,fake,device='mps')
    h.active=False
    fake.mps.driver_allocated_memory=lambda:2000*1024**2
    assert can_allocate_mps_epoch_shadow(h,fake,device='mps')


def test_qwen_oom_at_second_microbatch_switches_to_accum_1_only_after_rollback(monkeypatch):
    from patchlib.mps_accum_fallback_v15052 import lower_mps_accum_after_exhausted_oom
    monkeypatch.delenv('KCIA_MPS_AUTO_ACCUM_FALLBACK',raising=False)
    args=SimpleNamespace(hf_task='causal-lm',device='mps',grad_accum=4)
    assert lower_mps_accum_after_exhausted_oom(args,pending=[0],discarded=2)==(4,1)
    assert args.grad_accum==1
    assert lower_mps_accum_after_exhausted_oom(args,pending=[0],discarded=0) is None
    args.grad_accum=4
    with pytest.raises(ValueError):
        lower_mps_accum_after_exhausted_oom(args,pending=[1],discarded=2)
    assert args.grad_accum==4
    monkeypatch.setenv('KCIA_MPS_AUTO_ACCUM_FALLBACK','0')
    assert lower_mps_accum_after_exhausted_oom(args,pending=[0],discarded=2) is None
    assert args.grad_accum==4
