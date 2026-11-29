"""Live EVAL: local IPC, no model export, and resume the original training state."""
import asyncio
import socket
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

from patchlib.live_eval import LiveEvalClient, LiveEvalService, Request, evaluate_resident


class Toy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(16, 8)
        self.head = torch.nn.Linear(8, 4)
        self.dropout = torch.nn.Dropout(0.5)
        self.config = SimpleNamespace(max_position_embeddings=64, id2label={0:'zero'}, use_cache=False)
        self.fail = False

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, **kwargs):
        if self.fail:
            raise RuntimeError('synthetic out of memory')
        logits = self.head(self.dropout(self.embedding(input_ids)))
        return SimpleNamespace(logits=logits.mean(dim=1))

    def generate(self, input_ids, max_new_tokens, stopping_criteria, **kwargs):
        assert not self.training and not torch.is_grad_enabled()
        assert kwargs['use_cache'] is False
        assert kwargs['do_sample'] is False
        for _ in range(max_new_tokens):
            if stopping_criteria[0](input_ids, None):
                break
            next_id = self(input_ids).logits.argmax(-1, keepdim=True)
            input_ids = torch.cat((input_ids, next_id), dim=1)
        return input_ids


class Tokenizer:
    model_max_length = 64
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    truncation_side = 'right'
    chat_template = None

    def __call__(self, prompt, *, return_tensors, truncation, max_length):
        ids = torch.tensor([[1, 3, 4, 5][:max_length]])
        return {'input_ids': ids, 'attention_mask': torch.ones_like(ids)}

    def decode(self, ids, skip_special_tokens):
        return ' '.join(map(str, ids.tolist()))


def manifest(task):
    return {'model': {'id': 'test/model', 'architecture': task}}


def test_resident_adapter_gradients_weights_and_training_modes_preserved(monkeypatch):
    from patchlib.core import UniversalAdapter
    model = Toy()
    adapter = UniversalAdapter(model, 'test/model', 'main', rank=2, target_scope='architecture')
    optimizer = torch.optim.AdamW(adapter.trainable_parameters(), lr=0.01)
    model.train()
    model(torch.tensor([[1, 3]])).logits.sum().backward()
    optimizer.step(); optimizer.zero_grad()
    model(torch.tensor([[1, 3]])).logits.sum().backward()  # pending accumulation
    model.dropout.eval()  # intentionally heterogeneous module modes
    params = [(p, p.detach().clone(), None if p.grad is None else p.grad.clone()) for p in model.parameters()]
    modes = [m.training for m in model.modules()]
    moments = {p: {k: v.clone() if torch.is_tensor(v) else v for k, v in state.items()}
               for p, state in optimizer.state.items()}
    result = evaluate_resident(model, adapter, Tokenizer(), manifest('sequence-classification'),
        Request({'prompt': 'hi'}), device='cpu', context=32, metadata={'live_event_count': 3})
    assert result['live_event_count'] == 3 and result['device'] == 'cpu'
    assert [m.training for m in model.modules()] == modes
    for p, data, grad in params:
        assert torch.equal(p, data)
        assert (p.grad is None if grad is None else torch.equal(p.grad, grad))
    for p, state in moments.items():
        for k, value in state.items():
            assert torch.equal(optimizer.state[p][k], value) if torch.is_tensor(value) else optimizer.state[p][k] == value
    # The next backward must work with the SAME adapter/optimizer and pending grads.
    model(torch.tensor([[1, 3]])).logits.sum().backward()
    optimizer.step()


def test_generation_chat_context_cap_and_failure_restore(monkeypatch):
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list))
    model = Toy(); model.train()
    adapter = SimpleNamespace(lock=threading.RLock())
    tok = Tokenizer()
    request = Request({'messages': [{'role': 'user', 'content': 'hi'}], 'max_tokens': 32})
    result = evaluate_resident(model, adapter, tok, manifest('causal-lm'), request,
                               device='cpu', context=8, metadata={})
    assert result['tokens'] == 4 and result['effective_max_tokens'] == 4
    assert result['chat_format'] == 'plain-completion' and tok.truncation_side == 'right'
    assert model.training and model.dropout.training
    model.fail = True
    with pytest.raises(RuntimeError, match='synthetic out of memory'):
        evaluate_resident(model, adapter, tok, manifest('causal-lm'), request, device='cpu', context=8, metadata={})
    assert model.training and model.dropout.training
    request.cancelled.set()
    with pytest.raises(RuntimeError, match='cancelled'):
        evaluate_resident(model, adapter, tok, manifest('causal-lm'), request, device='cpu', context=8, metadata={})


async def until(predicate):
    for _ in range(500):
        if predicate(): return
        await asyncio.sleep(.01)
    raise AssertionError('IPC condition timed out')


def test_socket_roundtrip_cancel_reuse_and_disconnect(tmp_path):
    async def run():
        a, b = socket.socketpair()
        client, service = LiveEvalClient(a), LiveEvalService(b)
        try:
            client.submit({'prompt': 'hello'})
            await until(lambda: service.request is not None)
            async def reply(request):
                return {'text': request.options['prompt']}
            assert await service.serve_pending(reply)
            await until(lambda: client.status()['done'])
            assert client.status()['result'] == {'text': 'hello'}
            client.submit({'prompt': 'cancel me'})
            await until(lambda: service.request is not None)
            async def long_eval(request):
                await until(request.cancelled.is_set)
                return {'text': 'not accepted'}
            task = asyncio.create_task(service.serve_pending(long_eval))
            client.cancel()
            await task
            await until(lambda: client.status()['done'])
            assert 'cancelled' in client.status()['result']['error']
            client.submit({'prompt': 'again'})
            await until(lambda: service.request is not None)
            await service.serve_pending(reply)
            await until(lambda: client.status()['done'])
            assert client.status()['result']['text'] == 'again'
            client.submit({'prompt': 'disconnect'})
            service.close()
            await until(lambda: client.status()['done'])
            assert client.status()['exit_code'] == 1
        finally:
            service.close(); client.close()
    asyncio.run(run())
    assert list(tmp_path.iterdir()) == []


def test_gui_prefers_resident_even_with_disk_unavailable(tmp_path, monkeypatch):
    from patchlib.webview_controller import WebviewController
    from patchlib.roomid import create_room_id
    ctl = WebviewController(tmp_path)
    room = create_room_id()
    ctl.save({'room':room, 'model':'test/tiny', 'revision':'main', 'task':'causal-lm',
        'seed':42, 'sources':[{'repo':'test/data','revision':'main','config':None,
        'split':'train','columns':{'text':'text'},'weight':1.0}]})
    a, b = socket.socketpair()
    client, service = LiveEvalClient(a), LiveEvalService(b)
    ctl.train.live_eval = client
    ctl.train.proc = SimpleNamespace(pid=123, poll=lambda: None)
    ctl._current_room = room
    def forbidden(*args, **kwargs):
        pytest.fail('Live EVAL accessed disk checkpoint path')
    monkeypatch.setattr(ctl, 'available_checkpoints', forbidden)
    monkeypatch.setattr(ctl, '_queue_eval_snapshot', forbidden)
    monkeypatch.setattr(ctl, '_launch_eval_worker', forbidden)
    before = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*'))
    try:
        with pytest.raises(ValueError, match='AUTO'):
            ctl.evaluate({'room':room,'precision':'fp16'})
        response = ctl.evaluate({'room':room, 'prompt':'test', 'precision':'auto'})
        assert response['live'] and response['pid'] == 123
        with pytest.raises(RuntimeError, match='already running'):
            ctl.evaluate({'room':room, 'scope':'base'})
        async def run():
            await until(lambda: service.request is not None)
            async def reply(request):
                assert set(request.options) == {'prompt','max_tokens','precision'}
                return {'text':'OK'}
            await service.serve_pending(reply)
            await until(lambda: ctl.eval_status()['done'])
        asyncio.run(run())
        assert ctl.eval_status()['result']['text'] == 'OK'
        assert before == sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob('*'))
    finally:
        client.close(); service.close()


def test_inherited_socket_survives_asyncio_loop_restart(monkeypatch):
    a,b = socket.socketpair()
    args = SimpleNamespace()
    monkeypatch.setenv('KCIA_LIVE_EVAL_FD', str(b.detach()))
    client = LiveEvalClient(a)
    service = LiveEvalService.from_environment(args)
    try:
        assert LiveEvalService.from_environment(args) is service
        client.submit({'prompt':'across restart'})
        asyncio.run(until(lambda: service.request is not None))
        async def reply(req): return {'text':req.options['prompt']}
        asyncio.run(service.serve_pending(reply))
        asyncio.run(until(lambda: client.status()['done']))
        assert client.status()['result']['text'] == 'across restart'
    finally:
        client.close(); service.close()


@pytest.mark.skipif(sys.platform == 'win32', reason='POSIX inherited socket')
def test_desktop_child_inherits_private_socket(tmp_path):
    from patchlib.gui import DesktopController
    manager = DesktopController()
    code = '''import asyncio
from types import SimpleNamespace
from patchlib.live_eval import LiveEvalService
async def main():
    service=LiveEvalService.from_environment(SimpleNamespace())
    async def reply(request): return {'text': request.options['prompt']}
    for _ in range(500):
        if await service.serve_pending(reply): break
        await asyncio.sleep(.01)
    service.close()
asyncio.run(main())'''
    manager.start([sys.executable, '-c', code, '--eval-snapshot-request-file', str(tmp_path/'unused')], tmp_path/'trainer.log')
    try:
        manager.live_eval.submit({'prompt':'private IPC'})
        asyncio.run(until(lambda: manager.live_eval.status()['done']))
        assert manager.live_eval.status()['result'] == {'text':'private IPC'}
        manager.proc.wait(timeout=5)
        assert manager.proc.returncode == 0
        assert not (tmp_path/'unused').exists()
    finally:
        manager.live_eval.close()
        manager.stop(wait=True)
        manager.log_handle.close()


def test_signed_append_hold_services_eval_without_publishing():
    from patchlib.signed_append_wait_v15049 import wait_for_signed_append_capacity
    from patchlib.disk_health_v86 import DiskPressureError
    async def run():
        a,b=socket.socketpair()
        client, service = LiveEvalClient(a), LiveEvalService(b)
        shutdown = asyncio.Event()
        try:
            client.submit({'prompt':'still available'})
            await until(lambda: service.request is not None)
            def check(*args, **kwargs): raise DiskPressureError('disk full')
            async def reply(req): return {'text':req.options['prompt']}
            async def on_pressure():
                await service.serve_pending(reply)
            async def stop_wait(_): shutdown.set()
            ready = await wait_for_signed_append_capacity('unused', reserve_mib=512, additional_bytes=123,
                shutdown=shutdown, on_hold=lambda _:None, on_pressure_async=on_pressure, sleep=stop_wait, space_check=check)
            assert ready is False
            await until(lambda: client.status()['done'])
            assert client.status()['result']['text']=='still available'
        finally:
            service.close(); client.close()
    asyncio.run(run())


def test_time_budget_returns_partial_instead_of_discarding_tokens(monkeypatch):
    import patchlib.live_eval as live
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(StoppingCriteria=object, StoppingCriteriaList=list))
    monkeypatch.setattr(live, 'generation_timeout', lambda: 10.0)
    clock = iter([0., 0., 2., 11., 12.])
    monkeypatch.setattr(live, 'time', SimpleNamespace(monotonic=lambda: next(clock, 12.)))
    model = Toy(); model.train()
    result = evaluate_resident(model, SimpleNamespace(lock=threading.RLock()), Tokenizer(), manifest('causal-lm'),
        Request({'prompt':'hello','max_tokens':8}), device='cpu',context=32, metadata={})
    assert result['partial'] and result['finish_reason']=='time_budget'
    assert 0 < result['tokens'] < result['effective_max_tokens']
    assert result['text'] and model.training


def test_queued_cancel_and_queue_timeout_do_not_need_model_boundary(monkeypatch):
    import patchlib.live_eval as live
    monkeypatch.setattr(live, 'QUEUE_TIMEOUT', .2)
    async def run():
        a,b=socket.socketpair(); client,service=LiveEvalClient(a),LiveEvalService(b)
        try:
            client.submit({'prompt':'queued'})
            await until(lambda: service.request is not None)
            assert client.status()['phase']=='queued'
            client.cancel()
            await until(lambda: client.status()['done'])
            assert 'cancelled' in client.status()['result']['error'] and service.request is None
            client.submit({'prompt':'timeout'})
            await until(lambda: client.status()['done'])
            assert 'safe training boundary' in client.status()['result']['error']
            assert service.request is None
            client.submit({'prompt':'retry'})
            await until(lambda: service.request is not None)
            async def reply(req):
                req.progress(7)
                await until(lambda: client.status()['generated_tokens']==7)
                assert client.status()['phase']=='generating'
                return {'text':'OK'}
            assert await service.serve_pending(reply)
            await until(lambda: client.status()['done'])
            assert client.status()['result']=={'text':'OK'}
        finally:
            service.close();client.close()
    asyncio.run(run())


def test_eval_status_does_not_wait_for_busy_controller(tmp_path):
    from patchlib.webview_controller import WebviewController
    ctl = WebviewController(tmp_path)
    locked = threading.Event(); release = threading.Event()
    def occupy():
        with ctl.lock:
            locked.set(); release.wait(3)
    thread=threading.Thread(target=occupy);thread.start()
    try:
        assert locked.wait(1)
        assert ctl.eval_status()['busy'] is True
        assert ctl.cancel_eval()['busy'] is True
    finally:
        release.set();thread.join()
