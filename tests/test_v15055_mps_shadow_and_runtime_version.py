"""Repro: 0.8B Qwen prewarm consumes the Metal headroom of live training.

Actual log: at event=17 shadow loads, 57->16 context due to OOM, subsequent
nonfinite retries forever. This test guards the deterministic planning/error
recovery decisions; real Mac Metal long-run E2E is not simulated here.
"""
from types import SimpleNamespace
import threading
import asyncio

import pytest

from patchlib.mps_capacity_hold_v15049 import MpsCapacityHold
from patchlib.mps_prewarm_guard_v15052 import can_allocate_mps_epoch_shadow
from patchlib.mps_memory_v15031 import MpsPTGradientReplay
from patchlib.release_provenance_v15055 import (
    RELEASE,EXPECTED_SHA256,runtime_source_status,emit_runtime_source_status)

MIB=1024**2


def _fake_mps(*,recommended=5461,driver=2429,active=1619):
    return SimpleNamespace(mps=SimpleNamespace(
        recommended_max_memory=lambda:recommended*MIB,
        driver_allocated_memory=lambda:driver*MIB,
        current_allocated_memory=lambda:active*MIB))


def test_qwen_real_20h06_prevent_unsafe_second_gpu_model():
    hold=MpsCapacityHold(fraction=.8)
    # OLD fixed-1-GiB check would say 0.8*5461-2429=1939 MiB sufficient,
    # but 1619 MiB actor + 1024 MiB temp requires 2643 MiB.
    fake=_fake_mps()
    assert hold.headroom_mib(fake)>1024
    assert not can_allocate_mps_epoch_shadow(hold,fake,device='mps')
    assert can_allocate_mps_epoch_shadow(hold,fake,device='cpu')


def test_tiny_model_can_still_prewarm_if_fits_and_no_hold():
    hold=MpsCapacityHold(fraction=.8)
    fake=_fake_mps(recommended=12000,driver=1600,active=320)
    assert can_allocate_mps_epoch_shadow(hold,fake,device='mps')
    hold.enter(now=10)
    assert not can_allocate_mps_epoch_shadow(hold,fake,device='mps')


def test_missing_mps_allocator_counters_fail_closed():
    hold=MpsCapacityHold(fraction=.8)
    fake=SimpleNamespace(mps=SimpleNamespace(
        recommended_max_memory=lambda:12000*MIB,
        driver_allocated_memory=lambda:1000*MIB))
    assert not can_allocate_mps_epoch_shadow(hold,fake,device='mps')


def test_recover_previous_successful_context_after_competing_model_release():
    args=SimpleNamespace(max_length=57,grad_accum=1,
        pt_weight=1.,hf_task='causal-lm',sft_jsonl=None,ppo_jsonl=None,
        sft_hf_repo='',ppo_hf_repo='')
    runner=MpsPTGradientReplay(args,device='mps')
    opt=object()
    calls=[]
    async def step(record):
        calls.append(args.max_length)
        return 7.0
    res=asyncio.run(runner.step(step,model=object(),adapter=object(),
            optimizer=opt,run_step=lambda *a:None))
    assert res==7.0 and runner.last_good_context==57
    runner.reset()  # a real optimizer.commit clears in-flight replay history
    args.max_length=16  # OOM rewind during competing shadow allocation
    assert runner.recover_context_after_transient_oom(headroom_mib=500) is None
    assert args.max_length==16
    assert runner.recover_context_after_transient_oom(headroom_mib=1943)==(16,57)
    assert args.max_length==57
    assert runner.recover_context_after_transient_oom(headroom_mib=1943) is None
    assert calls==[57]


def test_never_restore_without_full_backward_success():
    args=SimpleNamespace(max_length=16,grad_accum=1,pt_weight=1.,
            hf_task='causal-lm',sft_jsonl=None,ppo_jsonl=None,
            sft_hf_repo='',ppo_hf_repo='')
    runner=MpsPTGradientReplay(args,device='mps')
    assert runner.last_good_context is None
    assert runner.recover_context_after_transient_oom(headroom_mib=4000) is None
    assert args.max_length==16


def test_runtime_version_outputs_imported_tree_not_zip_filename():
    status=runtime_source_status()
    assert status['release']=='150.55'
    # This is the immutable v150.55 checksum contract. Its detector must
    # identify the intentionally changed v150.56 sources as a newer tree.
    assert status['integrity']=='mixed-or-modified'
    assert status['files']!=EXPECTED_SHA256
    messages=[]
    result=emit_runtime_source_status(printer=lambda msg,**kw:messages.append(msg))
    assert result==status and 'release=150.55' in messages[0]
    assert 'source=' in messages[0] and 'epoch_live_rebase_v52.py:' in messages[0]


def test_old_or_edited_source_is_detectable_without_mutating_it(tmp_path):
    from patchlib.release_provenance_v15055 import FILES
    for name in FILES:
        (tmp_path/name).write_bytes(b'old or mixed KCIA version')
    assert runtime_source_status(root=tmp_path)['integrity']=='mixed-or-modified'
    assert all((tmp_path/name).read_bytes()==b'old or mixed KCIA version' for name in FILES)
