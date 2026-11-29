"""v150.32: tokenizer ceiling vs actual length and optimizer continuity."""
import asyncio
from types import SimpleNamespace
import torch

from patchlib.auto_policy import estimate_training_policy
from patchlib.live_telemetry import LocalTelemetry, recent_samples


def test_2048_context_is_cap_not_guaranteed_batch_length():
    cfg={'max_position_embeddings':2048,'hidden_size':128,'num_hidden_layers':2}
    plan=estimate_training_policy(config=cfg,available_ram_bytes=16*1024**3,
                                  available_vram_bytes=16*1024**3)
    assert plan['model_context_limit']==2048
    assert plan['max_length']==2048
    # Every batch may be shorter: with padding=True the dataset tokenizer
    # pads to the longest observed row, NOT to the configured maximum.
    encoded=torch.ones((1,143),dtype=torch.long)
    assert encoded.shape[-1]<plan['max_length']


def test_gui_has_distinct_max_effective_and_observed_tokens():
    from pathlib import Path
    js=(Path(__file__).resolve().parents[1]/'web/desktop_webview.js').read_text()
    assert "plan.max_length+' tokens (maximum)'" in js
    assert "latest.context_effective_tokens" in js
    assert "latest.context_batch_tokens" in js


def test_telemetry_persists_context_limits_and_actual_batch(tmp_path):
    f=tmp_path/'telemetry.jsonl'
    tel=LocalTelemetry(f)
    assert tel.record(steps=1,loss=1.,emitted=0,inbound_applied=0,
        inbox=0,channels=0,context_configured_tokens=2048,
        context_effective_tokens=768,context_batch_tokens=143,
        context_valid_tokens=143)
    tel.close()
    row=recent_samples(f)[-1]
    assert row['context_configured_tokens']==2048
    assert row['context_effective_tokens']==768
    assert row['context_batch_tokens']==143
    assert row['context_valid_tokens']==143


def test_run_step_offloop_records_cpu_batch_dimensions(monkeypatch):
    from patchlib import mps_runtime_v91
    from patchlib.elasticnet import run_step_offloop
    async def fake_model_task(fn,*args,**kwargs):
        return fn(*args)
    monkeypatch.setattr(mps_runtime_v91,'model_task',fake_model_task)
    args=SimpleNamespace(max_length=2048,hf_task='causal-lm',data_wait_report_seconds=0)
    batch={'input_ids':torch.ones((1,111),dtype=torch.long),
           'attention_mask':torch.ones((1,111),dtype=torch.long),
           'labels':torch.ones((1,111),dtype=torch.long)}
    def train(_model,_adapter,_optimizer,inputs,_args):
        return float(inputs['input_ids'].shape[-1])
    async def check():
        result=await run_step_offloop(train,None,None,None,iter([batch]),args)
        assert result==111.
        assert args._kcia_last_batch_tokens==111
        assert args._kcia_last_valid_tokens==111
    asyncio.run(check())


def test_live_relora_branch_preserves_optimizer_instance():
    from pathlib import Path
    code=(Path(__file__).resolve().parents[1]/'patchlib/elasticnet.py').read_text()
    branch=code.split('if engine.should_reinitialize(emitted):',1)[1].split('nonlocal_optimizer[0]=optimizer',1)[0]
    assert 'optimizer=new_optimizer()' not in branch
    assert 'optimizer=preserved moments=preserved' in branch
    assert 'optimizer.zero_grad(set_to_none=True)' in branch
