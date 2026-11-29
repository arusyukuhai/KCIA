import io
import os
import struct
import sys
from types import SimpleNamespace
from pathlib import Path
import xml.etree.ElementTree as ET
import pytest

from patchlib import mps_policy_v92 as policy
from patchlib.app_icon_v15027 import ICON_ROOT, favicon_link, register_native_icon, install_macos_dock_icon


def test_auto_prefers_cuda_then_mps_then_cpu(monkeypatch):
    monkeypatch.setattr(policy.sys, 'platform', 'darwin')
    monkeypatch.delenv('KCIA_DISABLE_MPS', raising=False)
    monkeypatch.delenv('KCIA_EXPERIMENTAL_MPS', raising=False)
    assert policy.safe_auto_device(cuda=True, mps=True) == 'cuda'
    assert policy.safe_auto_device(cuda=False, mps=True) == 'mps'
    assert policy.safe_auto_device(cuda=False, mps=False) == 'cpu'
    policy.check_device('mps')


def test_mps_explicit_opt_out_rejected(monkeypatch):
    monkeypatch.setattr(policy.sys, 'platform', 'darwin')
    monkeypatch.delenv('KCIA_EXPERIMENTAL_MPS', raising=False)
    monkeypatch.setenv('KCIA_DISABLE_MPS', '1')
    assert policy.safe_auto_device(mps=True) == 'cpu'
    with pytest.raises(RuntimeError, match='KCIA_DISABLE_MPS'):
        policy.check_device('mps')
    monkeypatch.delenv('KCIA_DISABLE_MPS', raising=False)
    monkeypatch.setenv('KCIA_EXPERIMENTAL_MPS', '0')
    assert policy.safe_auto_device(mps=True) == 'cpu'


def test_auto_resolves_to_mps_for_compute_and_inference(monkeypatch):
    from patchlib import model_loading_v110, mps_runtime_v91, kcia_eval_worker
    monkeypatch.setattr(policy.sys, 'platform', 'darwin')
    monkeypatch.delenv('KCIA_EXPERIMENTAL_MPS', raising=False)
    monkeypatch.delenv('KCIA_DISABLE_MPS', raising=False)
    torch = model_loading_v110.torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    assert str(model_loading_v110.resolve_device('auto')) == 'mps'
    assert str(mps_runtime_v91.execution_device(SimpleNamespace(device='auto'))) == 'mps'
    assert kcia_eval_worker._compute_device(torch) == 'mps'
    assert kcia_eval_worker.resolve_precision(torch, 'auto') == 'fp16'


def test_cli_default_is_auto():
    from patchlib.cli_arguments_v110 import add_model_args
    import argparse
    p=argparse.ArgumentParser()
    add_model_args(p)
    assert p.get_default('device') == 'auto'


def test_svg_is_original_symbol_only_and_has_no_wordmark():
    base=ICON_ROOT / 'kcia.svg'
    source=ET.parse(base).getroot()
    icon=ET.parse(ICON_ROOT / 'kcia-icon.svg').getroot()
    ns='{http://www.w3.org/2000/svg}'
    assert '560 560' == icon.get('viewBox').split(' ',2)[2]
    source_shapes=[p.attrib.get('d') for p in source.findall('.//'+ns+'path')[:3]]
    icon_shapes=[p.attrib.get('d') for p in icon.findall('.//'+ns+'path')]
    assert len(icon_shapes)==3 and icon_shapes==source_shapes
    assert 'KCIA symbol' in ''.join(icon.itertext())
    assert '<link rel="icon"' in favicon_link()


def test_icon_png_icns_are_valid():
    from PIL import Image
    image=Image.open(ICON_ROOT / 'kcia-icon.png')
    assert image.size==(1024,1024)
    assert image.mode=='RGBA'
    assert image.getextrema()[3][0] == 0  # transparent edge, no wordmark
    data=(ICON_ROOT/'kcia-icon.icns').read_bytes()
    assert data[:4]==b'icns' and int.from_bytes(data[4:8], 'big')==len(data)
    pos=8; entries=[]
    while pos<len(data):
        typ,size=struct.unpack('>4sI', data[pos:pos+8]);entries.append(typ)
        assert data[pos+8:pos+12]==b'\x89PNG'
        pos+=size
    assert pos==len(data) and b'ic10' in entries and b'icp4' in entries


def test_native_icon_install_optional_and_main_thread(monkeypatch):
    import patchlib.app_icon_v15027 as ic
    seen=[]
    class FakeImage:
        @classmethod
        def alloc(cls):return cls()
        def initWithContentsOfFile_(self,path):
            seen.append(('read',Path(path).name));return self
    class FakeApp:
        @classmethod
        def sharedApplication(cls):return cls()
        def setApplicationIconImage_(self,image):seen.append(('applied',image.__class__.__name__))
    monkeypatch.setattr(ic.sys,'platform','darwin')
    monkeypatch.setitem(sys.modules,'AppKit',SimpleNamespace(NSImage=FakeImage,NSApplication=FakeApp))
    monkeypatch.setitem(sys.modules,'PyObjCTools',SimpleNamespace(AppHelper=SimpleNamespace(callAfter=lambda f: (seen.append(('scheduled',None)),f()))))
    assert ic.install_macos_dock_icon()
    assert seen[0][0]=='scheduled' and seen[-1][0]=='applied'
    class Event:
        def __iadd__(self,cb):
            seen.append(('event',cb.__name__)); return self
    assert ic.register_native_icon(SimpleNamespace(events=SimpleNamespace(loaded=Event())))
    assert seen[-1][0]=='event'


def test_disabled_mps_is_not_offered_by_gui(monkeypatch, tmp_path):
    from patchlib.webview_controller import WebviewController
    import patchlib.device_planner as planner
    import torch
    monkeypatch.setattr(policy.sys, 'platform', 'darwin')
    monkeypatch.setenv('KCIA_DISABLE_MPS', '1')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.setattr(planner, '_ram_available', lambda: (1 << 31, 'test'))
    c=WebviewController(tmp_path)
    try:
        caps=c.device_capabilities()
        assert caps['device']=='cpu'
        assert caps['mps_available'] is False
    finally:
        c.close()


def test_fallback_env_for_auto_mps_launcher(monkeypatch):
    from patchlib import mps_launch_v108 as launch
    monkeypatch.setattr(launch.os.sys, 'platform', 'darwin')
    output=launch.launch_environment(['--device','auto'],env={})
    assert output['PYTORCH_ENABLE_MPS_FALLBACK']=='1'
    assert 'KCIA_EXPERIMENTAL_MPS' not in output
    disabled=launch.launch_environment(['--device','auto'],env={'PYTORCH_ENABLE_MPS_FALLBACK':'0', 'KCIA_DISABLE_MPS':'1'})
    assert disabled['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert disabled['KCIA_DISABLE_MPS']=='1'
