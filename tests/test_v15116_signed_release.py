from pathlib import Path
import importlib.util
import sys
import pytest
ROOT=Path(__file__).resolve().parents[1]

def load(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/'packaging'/f'{name}.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def test_windows_provider_requires_explicit_configuration(monkeypatch):
    s=load('sign_windows')
    for key in ['KCIA_SIGN_DLIB','KCIA_SIGN_METADATA','KCIA_SIGN_CERT_THUMBPRINT','KCIA_SIGNTOOL']:
        monkeypatch.delenv(key,raising=False)
    with pytest.raises(RuntimeError):s.sign_args()
    monkeypatch.setenv('KCIA_SIGNTOOL','C:/SDK/signtool.exe')
    monkeypatch.setenv('KCIA_SIGN_CERT_THUMBPRINT','a'*40)
    args=s.sign_args();assert '/sha1' in args and '/tr' in args and args.count('SHA256')==2
    monkeypatch.setenv('KCIA_SIGN_DLIB','C:/dlib.dll');monkeypatch.setenv('KCIA_SIGN_METADATA','C:/metadata.json')
    with pytest.raises(RuntimeError):s.sign_args()
    monkeypatch.delenv('KCIA_SIGN_CERT_THUMBPRINT')
    args=s.sign_args();assert '/dlib' in args and '/dmdf' in args
    assert '$f' in s.inno_sign_tool()

def test_macos_refuses_ad_hoc_and_non_developer_id(monkeypatch,tmp_path):
    s=load('sign_macos')
    for value in ('','-','Apple Development: Name'):
        monkeypatch.setenv('KCIA_MAC_SIGN_IDENTITY',value)
        with pytest.raises(RuntimeError):s.identity()
    monkeypatch.setenv('KCIA_MAC_SIGN_IDENTITY','Developer ID Application: Name (TEAM)')
    assert s.identity().startswith('Developer ID Application:')
    test=tmp_path/'binary';test.write_bytes(bytes.fromhex('cffaedfe')+b'0'*100)
    assert s.macho(test)
    test.write_text('not an executable');assert not s.macho(test)

def test_notarization_rejected_stops_without_staple(monkeypatch,tmp_path):
    from types import SimpleNamespace
    s=load('sign_macos');calls=[]
    monkeypatch.setenv('KCIA_NOTARY_PROFILE','test')
    monkeypatch.setenv('KCIA_MAC_SIGN_IDENTITY','Developer ID Application: Name (TEAM)')
    monkeypatch.setattr(s,'run',lambda *args:calls.append(args))
    monkeypatch.setattr(s.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=0,stdout='{"status":"Invalid"}',stderr=''))
    with pytest.raises(RuntimeError,match='not accepted'):s.sign_and_notarize_dmg(tmp_path/'test.dmg')
    assert not any('staple' in args for args in calls)

def test_notarization_accepts_then_staples(monkeypatch,tmp_path):
    from types import SimpleNamespace
    s=load('sign_macos');calls=[]
    monkeypatch.setenv('KCIA_NOTARY_PROFILE','test')
    monkeypatch.setenv('KCIA_MAC_SIGN_IDENTITY','Developer ID Application: Name (TEAM)')
    monkeypatch.setattr(s,'run',lambda *args:calls.append(args))
    monkeypatch.setattr(s.subprocess,'run',lambda *args,**kwargs:SimpleNamespace(returncode=0,stdout='{"status":"Accepted"}',stderr=''))
    s.sign_and_notarize_dmg(tmp_path/'test.dmg')
    assert any('staple' in args for args in calls) and any('validate' in args for args in calls)

def test_public_ui_has_no_debug_indicators_and_preserves_wan_controls():
    from patchlib.webview_gui import compose_html
    html=compose_html()
    for value in ('id="fontStatus"','id="bridgeState"','FONT CDN!','LOCAL · デバッグ専用'):
        assert value not in html
    assert 'id="retryBridge" hidden' in html
    assert 'id="networkMode" value="internet"' in html
    for element in ('connectNetwork','networkGraph','trainRelayOnly','ws','start','stop'):
        assert f'id="{element}"' in html
    assert 'window.__kciaFontStatus' in html
