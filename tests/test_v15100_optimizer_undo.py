"""Static-audit regression cases; execution intentionally deferred."""
import pytest
import torch
from patchlib.mutation_guard import checked_optimizer_step, require_optimizer_healthy, verified_restore
from patchlib.disk_adamw import DiskAdamW


def test_undo_existing_adamw_state(monkeypatch):
    monkeypatch.setenv('KCIA_ADAMW_UNDO_MIB','8')
    p=torch.nn.Parameter(torch.ones(4)); opt=torch.optim.AdamW([p])
    p.grad=torch.ones_like(p); checked_optimizer_step(opt)
    before=p.detach().clone(); saved={k:v.clone() for k,v in opt.state[p].items()}
    original=opt.step
    def fail():
        original(); raise RuntimeError('after update')
    monkeypatch.setattr(opt,'step',fail)
    p.grad=torch.ones_like(p)
    with pytest.raises(RuntimeError,match='after update'):checked_optimizer_step(opt)
    assert opt._kcia_last_undo=='restored'
    assert torch.equal(p,before)
    assert all(torch.equal(opt.state[p][k],v) for k,v in saved.items())
    with pytest.raises(RuntimeError,match='reload last verified'):require_optimizer_healthy(opt)


def test_undo_removes_lazy_state(monkeypatch):
    monkeypatch.setenv('KCIA_ADAMW_UNDO_MIB','8')
    p=torch.nn.Parameter(torch.ones(4)); opt=torch.optim.AdamW([p]); original=opt.step
    def fail():
        original(); raise RuntimeError('after update')
    monkeypatch.setattr(opt,'step',fail);p.grad=torch.ones_like(p)
    with pytest.raises(RuntimeError):checked_optimizer_step(opt)
    assert opt._kcia_last_undo=='restored' and p not in opt.state
    assert torch.equal(p,torch.ones_like(p))


def test_undo_disabled_is_fenced(monkeypatch):
    monkeypatch.setenv('KCIA_ADAMW_UNDO_MIB','0')
    p=torch.nn.Parameter(torch.ones(1));opt=torch.optim.AdamW([p])
    def fail():raise RuntimeError('failed')
    monkeypatch.setattr(opt,'step',fail);p.grad=torch.ones_like(p)
    with pytest.raises(RuntimeError):checked_optimizer_step(opt)
    assert opt._kcia_last_undo=='unavailable'
    with pytest.raises(RuntimeError):require_optimizer_healthy(opt)


def test_restore_pair_fences_both_on_error():
    a=torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))]);b=torch.optim.AdamW([torch.nn.Parameter(torch.ones(1))])
    with pytest.raises(ValueError):
        with verified_restore(a,b):raise ValueError('partial restore')
    for opt in (a,b):
        with pytest.raises(RuntimeError):require_optimizer_healthy(opt)
    with verified_restore(a,b):pass
    require_optimizer_healthy(a);require_optimizer_healthy(b)


def test_disk_unflushed_resume_rejected(tmp_path):
    p=torch.nn.Parameter(torch.ones(4));opt=DiskAdamW([('p',p)],tmp_path)
    p.grad=torch.ones_like(p);opt.step()
    assert (tmp_path/'optimizer.dirty').is_file()
    with pytest.raises(ValueError,match='unflushed'):DiskAdamW([('p',p)],tmp_path,resume=True)
    opt.flush()
    assert not (tmp_path/'optimizer.dirty').exists()
    assert DiskAdamW([('p',p)],tmp_path,resume=True).state[p]['step']==1


def test_disk_failed_step_cannot_flush(tmp_path,monkeypatch):
    p=torch.nn.Parameter(torch.ones(4));opt=DiskAdamW([('p',p)],tmp_path)
    def fail(*args):raise RuntimeError('partial')
    monkeypatch.setattr(opt,'_step_impl',fail)
    with pytest.raises(RuntimeError):opt.step()
    with pytest.raises(RuntimeError):opt.flush()
    assert (tmp_path/'optimizer.dirty').exists()
