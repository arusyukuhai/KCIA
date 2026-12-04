import base64
import json
from pathlib import Path
import sys
import os
import subprocess
import zipfile

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import kcia_update as u


def newer_version(offset=1):
    major, minor = u.version(u.VERSION)
    major, minor = divmod(
        major * 1000000 + minor + offset, 1000000
    )
    return f'{major}.{minor}'


@pytest.fixture
def release(tmp_path):
    key=Ed25519PrivateKey.generate()
    config={'manifest_url':'https://example.test/manifest.json','public_key':base64.b64encode(key.public_key().public_bytes_raw()).decode()}
    archive=tmp_path/'test.zip'
    def make(extra=None,ver=None,contract=None):
        if ver is None:
            ver = newer_version()
        contract = u.runtime_contract() if contract is None else contract
        with zipfile.ZipFile(archive,'w') as z:
            for name,content in {'kcia.py':'print("new")','kcia_update.py':f'VERSION = {ver!r}\nRUNTIME_VERSION = {contract["runtime_version"]}', **{name:(u.ROOT/name).read_bytes() for name in u.RUNTIME_REQUIREMENTS}, 'patchlib/webview_gui.py':'pass','web/desktop_webview.html':'html','web/desktop_webview.js':'//js',**(extra or {})}.items():
                # Preserve malformed names even on Windows, where zipfile rewrites backslashes.
                z.writestr(name.replace('\\', '~').replace('\x00', '~'),content)
        for name in extra or {}:
            if '\\' in name or '\x00' in name:
                placeholder=name.replace('\\', '~').replace('\x00', '~').encode()
                data=archive.read_bytes()
                assert data.count(placeholder)==2  # local and central ZIP headers
                archive.write_bytes(data.replace(placeholder,name.encode()))
        p={'schema':2,'version':ver,'url':'https://example.test/release.zip','sha256':u.file_hash(archive),'size':archive.stat().st_size,**contract}
        return p,json.dumps({'payload':p,'signature':base64.b64encode(key.sign(u.canonical(p))).decode()}).encode()
    return config,archive,make


def fake_fetch(archive,raw):
    def f(url,limit,target=None):
        if target is None:return raw
        target.write_bytes(archive.read_bytes())
    return f


def test_stage_and_bootstrap(tmp_path,release,monkeypatch):
    config,archive,make=release;p,raw=make();root=tmp_path/'data';root.mkdir()
    history=root/'history';history.write_text('unchanged')
    assert u.check(root,config=config,downloader=fake_fetch(archive,raw))['state']=='ready'
    d=u.cached(u.cache_dir(root),config,u.VERSION)[0][1];u.validate_installed(d,p)
    monkeypatch.setattr(u,'load_config',lambda:config)
    monkeypatch.delenv('KCIA_UPDATE_CHILD',raising=False)
    calls=[];monkeypatch.setattr(u.os,'execve',lambda *a:calls.append(a))
    if os.name=='nt':
        monkeypatch.setattr(subprocess,'call',lambda cmd,**kw:(calls.append((cmd[0],cmd,kw['env'])) or 0))
        with pytest.raises(SystemExit):u.bootstrap(root)
    else:u.bootstrap(root)
    assert len(calls)==1 and calls[0][1][1]==str(d/'app'/'kcia.py')
    assert calls[0][2]['KCIA_DATA_DIR']==str(root) and history.read_text()=='unchanged'
    monkeypatch.setenv('KCIA_UPDATE_CHILD','1');u.bootstrap(root);assert len(calls)==1


def test_bad_signature(tmp_path,release):
    config,archive,make=release;p,raw=make();env=json.loads(raw);env['payload']['version']=newer_version(2)
    with pytest.raises(Exception):u.check(tmp_path,config=config,downloader=fake_fetch(archive,json.dumps(env).encode()))
    assert not u.cached(u.cache_dir(tmp_path),config,u.VERSION)


def test_hash_failure(tmp_path,release):
    config,archive,make=release;p,raw=make();archive.write_bytes(b'corrupted')
    with pytest.raises(ValueError,match='SHA-256'):u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))
    assert not list(u.cache_dir(tmp_path).iterdir())


@pytest.mark.parametrize('name',['../evil.py','patchlib/../../evil.py','patchlib/.git/evil','patchlib/.kcia-gui/x','patchlib/CON.py','patchlib/x.pem','/absolute.py','patchlib\\evil.py','patchlib/evil.py\x00suffix'])
def test_unsafe_paths(tmp_path,release,name):
    config,archive,make=release;p,raw=make({name:'x'})
    with pytest.raises(ValueError):u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))
    assert not list(u.cache_dir(tmp_path).iterdir())



@pytest.mark.parametrize('name,normalized', [('patchlib\\evil.py','patchlib/evil.py'), ('patchlib/evil.py\x00suffix','patchlib/evil.py')])
def test_normalized_archive_names_rejected(tmp_path,release,monkeypatch,name,normalized):
    config,archive,make=release;p,raw=make({name:'x'})
    # Simulate Windows ZipInfo normalization when running on a POSIX CI host.
    original_init=zipfile.ZipInfo.__init__
    def normalize(self,filename='NoName',*a,**kw):
        original_init(self,filename,*a,**kw)
        if self.orig_filename==name: self.filename=normalized
    monkeypatch.setattr(zipfile.ZipInfo,'__init__',normalize)
    with zipfile.ZipFile(archive) as z:
        assert any(i.orig_filename==name and i.filename==normalized for i in z.infolist())
    with pytest.raises(ValueError,match='unsafe archive path'):
        u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))
    assert not list(u.cache_dir(tmp_path).iterdir())


def test_old_and_disabled(tmp_path,release,monkeypatch):
    config,archive,make=release;p,raw=make(ver='0.0')
    assert u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))['state']=='current'
    monkeypatch.setenv('KCIA_AUTO_UPDATE','0');assert u.load_config() is None


def test_modified_source_not_launched(tmp_path,release,monkeypatch):
    config,archive,make=release;p,raw=make();u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))
    d=u.cached(u.cache_dir(tmp_path),config,u.VERSION)[0][1];(d/'app'/'kcia.py').write_text('modified')
    with pytest.raises(ValueError,match='modified'):u.validate_installed(d,p)
    monkeypatch.setattr(u,'load_config',lambda:config);monkeypatch.delenv('KCIA_UPDATE_CHILD',raising=False)
    monkeypatch.setattr(u.os,'execve',lambda *a:pytest.fail('invalid release started'));u.bootstrap(tmp_path)


def test_existing_newer_release_not_replaced(tmp_path,release):
    config,archive,make=release;p,raw=make(ver=newer_version(2));u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))
    p,raw=make(ver=newer_version());assert u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))['version']==newer_version(2)


def test_mismatched_archive_version(tmp_path,release):
    config,archive,make=release;p,raw=make({'kcia_update.py':f'VERSION={newer_version(2)!r}'})
    with pytest.raises(ValueError,match='version differs'):u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))


def test_https_only():
    for url in ['http://example.test','file:///tmp/x','https://a:b@example.test/','https://example.test/#x']:
        with pytest.raises(ValueError):u.https(url)


def test_unsigned_extra_rejected(tmp_path,release):
    config,archive,make=release;p,raw=make();u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))
    d=u.cached(u.cache_dir(tmp_path),config,u.VERSION)[0][1];(d/'app'/'patchlib'/'extra.py').write_text('pass')
    with pytest.raises(ValueError,match='unexpected executable'):u.validate_installed(d,p)


@pytest.mark.parametrize('change', ['runtime_version','requirements_sha256'])
def test_incompatible_runtime_requires_installer(tmp_path, release, monkeypatch, change):
    config,archive,make=release
    contract=u.runtime_contract()
    contract[change]=contract[change]+1 if change=='runtime_version' else '0'*64
    p,raw=make(contract=contract)
    def download_manifest_only(url,limit,target=None):
        assert target is None, 'incompatible source must not be downloaded'
        return raw
    result=u.check(tmp_path,config=config,downloader=download_manifest_only)
    assert result['state']=='installer_required'
    assert result['installer_url']==u.INSTALLER_URL
    assert not list(u.cache_dir(tmp_path).iterdir())


def test_cached_release_rejected_after_runtime_change(tmp_path,release,monkeypatch):
    config,archive,make=release;p,raw=make()
    u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))
    monkeypatch.setattr(u,'installed_runtime_contract',lambda:{**u.runtime_contract(),'runtime_version':999})
    assert not u.cached(u.cache_dir(tmp_path),config,u.VERSION)
    monkeypatch.setattr(u,'load_config',lambda:config)
    monkeypatch.delenv('KCIA_UPDATE_CHILD',raising=False)
    monkeypatch.setattr(u.os,'execve',lambda *a:pytest.fail('incompatible source started'))
    monkeypatch.setattr(subprocess,'call',lambda *a,**kw:pytest.fail('incompatible source started'))
    u.bootstrap(tmp_path)


def test_archive_runtime_declaration_mismatch(tmp_path,release):
    config,archive,make=release
    p,raw=make({'kcia_update.py':f'VERSION = {newer_version()!r}\nRUNTIME_VERSION = 999'})
    with pytest.raises(ValueError,match='runtime contract differs'):
        u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))


def test_archive_requirements_mismatch(tmp_path,release):
    config,archive,make=release
    p,raw=make({'requirements-desktop.txt':'tokenizers==0.22.2'})
    with pytest.raises(ValueError,match='runtime contract differs'):
        u.check(tmp_path,config=config,downloader=fake_fetch(archive,raw))


def test_runtime_inventory_detects_old_tokenizers(tmp_path,monkeypatch):
    from importlib import metadata
    from types import SimpleNamespace
    marker=tmp_path/u.RUNTIME_MARKER
    marker.write_text(json.dumps({**u.runtime_contract(),'versions':{'transformers':'5.3.0','tokenizers':'0.23.1'}}))
    monkeypatch.setattr(u,'runtime_marker_path',lambda:marker)
    monkeypatch.setattr(metadata,'requires',lambda name:['tokenizers>=0.23.1,<0.24.0'])
    def d(name,version):return SimpleNamespace(metadata={'Name':name},version=version)
    monkeypatch.setattr(metadata,'distributions',lambda:[d('transformers','5.3.0'),d('tokenizers','0.22.2')])
    with pytest.raises(ValueError,match='tokenizers'):
        u.ensure_runtime()
    monkeypatch.setattr(metadata,'distributions',lambda:[d('transformers','5.3.0'),d('tokenizers','0.23.1')])
    u.ensure_runtime()
    monkeypatch.setattr(metadata,'distributions',lambda:[d('transformers','5.3.0'),d('tokenizers','0.23.1'),d('tokenizers','0.22.2')])
    with pytest.raises(ValueError,match='tokenizers'):
        u.ensure_runtime()


def test_runtime_digest_normalizes_crlf(tmp_path):
    for name in u.RUNTIME_REQUIREMENTS:
        (tmp_path/name).write_bytes((u.ROOT/name).read_bytes().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'))
    assert u.requirements_digest(tmp_path)==u.requirements_digest(u.ROOT)
