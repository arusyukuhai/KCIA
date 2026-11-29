"""v150.33: EVAL uses CPU when training on MPS, retries genuine GPU OOM once."""
import json
from pathlib import Path
from types import SimpleNamespace

from patchlib.roomid import create_room_id
from patchlib.webview_controller import WebviewController
from patchlib.kcia_eval_worker import _compute_device, resolve_precision, model_options


class TorchLike:
    float32 = 'torch.float32'
    float16 = 'torch.float16'
    bfloat16 = 'torch.bfloat16'
    cuda = SimpleNamespace(is_available=lambda: False)
    backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: True))


def _controller(tmp_path):
    ctl = WebviewController(tmp_path)
    room = create_room_id()
    ctl.save({'room':room,'model':'test/tiny','revision':'main','task':'causal-lm',
              'seed':42,'sources':[{'repo':'test/data','revision':'main',
                'config':None,'split':'train','columns':{'text':'text'},'weight':1.0}]})
    return ctl, room


def test_cpu_device_override_prevents_mps_and_auto_fp16():
    torch=TorchLike()
    assert _compute_device(torch,'cpu')=='cpu'
    assert resolve_precision(torch,'auto','cpu')=='fp32'
    opts=model_options(torch,'fp32','cpu')
    assert opts['device_map']=='cpu' and opts.get('dtype',opts.get('torch_dtype'))=='torch.float32'


def test_running_macos_training_launches_cpu_eval(tmp_path,monkeypatch):
    ctl,room=_controller(tmp_path)
    monkeypatch.setattr('patchlib.webview_controller.sys.platform','darwin')
    monkeypatch.setattr(ctl.train,'status',lambda: True)
    fake=SimpleNamespace(pid=999,poll=lambda:None,terminate=lambda:None)
    monkeypatch.setattr('patchlib.webview_controller.subprocess.Popen',lambda *a,**kw:fake)
    out=ctl.evaluate({'room':room,'scope':'base','prompt':'Once','max_tokens':8})
    assert out['device']=='cpu'
    path=ctl._eval_result.with_name(ctl._eval_result.name.replace('.output.json','.input.json'))
    assert json.loads(path.read_text())['device_preference']=='cpu'
    assert out['precision']=='auto'


def test_gpu_oom_retries_once_with_fresh_cpu_worker(tmp_path,monkeypatch):
    ctl,room=_controller(tmp_path)
    monkeypatch.setattr(ctl.train,'status',lambda:False)
    monkeypatch.setattr('patchlib.webview_controller.sys.platform','linux')
    processes=[]
    class Proc:
        pid=42
        def poll(self):return 0
    def popen(*a,**kw):
        processes.append(a)
        return Proc()
    monkeypatch.setattr('patchlib.webview_controller.subprocess.Popen',popen)
    ctl.evaluate({'room':room,'scope':'base','prompt':'Once','max_tokens':8})
    first=ctl._eval_result
    first.write_text(json.dumps({'error':'RuntimeError: MPS backend out of memory (MPS allocated 4.1 GiB)'}))
    status=ctl.eval_status()
    assert status['running'] and status['retry']=='cpu'
    assert len(processes)==2 and ctl._eval_result!=first
    second_input=ctl._eval_result.with_name(ctl._eval_result.name.replace('.output.json','.input.json'))
    options=json.loads(second_input.read_text())
    assert options['scope']=='base'
    assert options['device_preference']=='cpu' and options['precision']=='fp32'
    ctl._eval_result.write_text(json.dumps({'text':'OK','scope':'Hugging Face base (explicit)'}))
    status=ctl.eval_status()
    assert status['done'] and status['result']['text']=='OK' and status['cpu_retry']
    assert len(processes)==2


def test_checkpoint_error_never_retries_cpu(tmp_path,monkeypatch):
    ctl,room=_controller(tmp_path)
    monkeypatch.setattr('patchlib.webview_controller.sys.platform','linux')
    fake=SimpleNamespace(pid=42,poll=lambda:0)
    launched=[]
    monkeypatch.setattr('patchlib.webview_controller.subprocess.Popen',lambda *a,**kw:(launched.append(1) or fake))
    ctl.evaluate({'room':room,'scope':'base','prompt':'hi','max_tokens':8})
    ctl._eval_result.write_text(json.dumps({'error':'No SHA256-valid learned checkpoint'}))
    status=ctl.eval_status()
    assert status['done'] and not status['cpu_retry'] and len(launched)==1
