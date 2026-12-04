"""Signed, side-by-side desktop updates. No network or writes on module import."""
from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
import urllib.request
from urllib.parse import urlsplit
import zipfile

VERSION = '151.19'
RUNTIME_VERSION = 2
RUNTIME_REQUIREMENTS = ('requirements-patches.txt', 'requirements-gui.txt',
                        'requirements-eval.txt', 'requirements-desktop.txt')
RUNTIME_MARKER = 'kcia-runtime.json'
INSTALLER_URL = 'https://github.com/arusyukuhai/KCIA/releases/latest'
ROOT = Path(__file__).resolve().parent
MAX_MANIFEST = 64 * 1024
MAX_ARCHIVE = 128 * 1024 * 1024
MAX_EXPANDED = 512 * 1024 * 1024
SOURCE_DIRS = {'patchlib','web','src','scripts','tests','docs','deploy','examples','benchmarks','notebooks','tools','sandbox'}
SOURCE_FILES = {'kcia.py','kcia_update.py','update-channel.json','nim.cfg','webrtc_mummy.nimble','.gitignore','.dockerignore'}


def requirements_digest(root):
    """Hash the actual input constraints, not platform-specific wheel names."""
    digest=hashlib.sha256()
    for name in RUNTIME_REQUIREMENTS:
        # Git can use CRLF on Windows; match the Linux release signer.
        data=(Path(root)/name).read_bytes().replace(b'\r\n',b'\n')
        digest.update(name.encode('ascii')+b'\0'+data+b'\0')
    return digest.hexdigest()


def runtime_contract(root=ROOT):
    return {'runtime_version':RUNTIME_VERSION,'requirements_sha256':requirements_digest(root)}


def runtime_marker_path():
    return Path(sys.base_prefix)/RUNTIME_MARKER


def packaged_runtime():
    return runtime_marker_path().is_file() or Path(sys.base_prefix).name.lower()=='runtime'


def installed_runtime_contract():
    if not packaged_runtime():  # developer checkout / ordinary venv
        return runtime_contract()
    marker=json.loads(runtime_marker_path().read_text(encoding='utf-8'))
    contract={k:marker[k] for k in ('runtime_version','requirements_sha256')}
    # Check real installed metadata, not just a marker left by an old setup.
    from importlib import metadata
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name
    expected=marker['versions']
    if not isinstance(expected,dict) or not {'transformers','tokenizers'} <= expected.keys():
        raise ValueError('Missing runtime dependency inventory')
    found={name:[] for name in expected}
    for dist in metadata.distributions():
        name=canonicalize_name(dist.metadata.get('Name') or '')
        if name in found: found[name].append(dist.version)
    for name,wanted in expected.items():
        if found[name]!=[wanted]:
            raise ValueError(f'{name}: expected {wanted}, found {found[name]}')
    requirements=[Requirement(r) for r in metadata.requires('transformers') or []]
    tokenizers=[r for r in requirements if canonicalize_name(r.name)=='tokenizers' and
                (r.marker is None or r.marker.evaluate({'extra':''}))]
    if not tokenizers or any(not r.specifier.contains(expected['tokenizers']) for r in tokenizers):
        raise ValueError('Transformers/tokenizers dependency mismatch')
    return contract


def ensure_runtime():
    if packaged_runtime() and installed_runtime_contract()!=runtime_contract():
        raise ValueError('KCIA application/runtime versions do not match')


def runtime_compatible(payload):
    try:
        return installed_runtime_contract()=={k:payload[k] for k in ('runtime_version','requirements_sha256')}
    except Exception:
        return False


def version(value):
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{1,6}\.[0-9]{1,6}', value):
        raise ValueError('invalid release version')
    return tuple(map(int, value.split('.')))


def canonical(payload):
    return json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii')


def https(url):
    if not isinstance(url,str): raise ValueError('HTTPS URL required')
    p = urlsplit(url)
    if p.scheme != 'https' or not p.hostname or p.username or p.password or p.fragment:
        raise ValueError('HTTPS URL required, without credentials or fragment')
    return url


class HTTPSOnly(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        https(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch(url, limit, target=None):
    opener = urllib.request.build_opener(HTTPSOnly())
    req = urllib.request.Request(https(url), headers={'User-Agent': 'KCIA-Updater/1', 'Accept-Encoding':'identity'})
    with opener.open(req, timeout=15) as response:
        https(response.geturl())
        if target is None:
            data = response.read(limit+1)
            if len(data)>limit: raise ValueError('response exceeds size limit')
            return data
        total=0; deadline=time.monotonic()+180
        with Path(target).open('xb') as out:
            while chunk := response.read(65536):
                total += len(chunk)
                if time.monotonic()>deadline: raise TimeoutError('update download deadline exceeded')
                if total>limit: raise ValueError('download exceeds signed size')
                out.write(chunk)
            out.flush(); os.fsync(out.fileno())
        if total!=limit: raise ValueError('download size mismatch')


def config_path():
    override=os.environ.get('KCIA_UPDATE_CONFIG')
    if override: return Path(override).expanduser().resolve()
    user=Path.home()/'.config'/'kcia'/'update-channel.json'
    return user if user.exists() else ROOT/'update-channel.json'


def load_config(path=None):
    if os.environ.get('KCIA_AUTO_UPDATE','1').strip()=='0': return None
    path=Path(path or config_path())
    if not path.is_file(): return None
    with path.open('rb') as stream: raw=stream.read(MAX_MANIFEST+1)
    if len(raw)>MAX_MANIFEST: raise ValueError('update configuration too large')
    c=json.loads(raw)
    if c.get('enabled',True) is False: return None
    https(c['manifest_url'])
    key=base64.b64decode(c['public_key'],validate=True)
    if len(key)!=32: raise ValueError('invalid Ed25519 public key')
    return c


def verify_manifest(raw, config):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    if len(raw)>MAX_MANIFEST: raise ValueError('manifest too large')
    envelope=json.loads(raw)
    p=envelope['payload']
    Ed25519PublicKey.from_public_bytes(base64.b64decode(config['public_key'],validate=True)).verify(
        base64.b64decode(envelope['signature'],validate=True), canonical(p))
    if set(p)!={'schema','version','url','sha256','size','runtime_version','requirements_sha256'} or p['schema']!=2: raise ValueError('unsupported update manifest; install the latest KCIA desktop package')
    if type(p['runtime_version']) is not int or p['runtime_version']<1: raise ValueError('invalid runtime version')
    if not isinstance(p['requirements_sha256'],str) or not re.fullmatch('[0-9a-f]{64}',p['requirements_sha256']): raise ValueError('invalid requirements hash')
    version(p['version']); https(p['url'])
    if not isinstance(p['sha256'],str) or not re.fullmatch('[0-9a-f]{64}',p['sha256']): raise ValueError('invalid archive hash')
    if type(p['size']) is not int or not 0<p['size']<=MAX_ARCHIVE: raise ValueError('invalid archive size')
    return p


def file_hash(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()


def verify_archive(path,p):
    if path.stat().st_size!=p['size'] or file_hash(path)!=p['sha256']:
        raise ValueError('archive SHA-256 or size mismatch')


def source_path(name):
    p=PurePosixPath(name)
    parts=p.parts
    if not parts or p.is_absolute() or '\\' in name or ':' in name or '\x00' in name or any(x in ('','.','..') for x in name.rstrip('/').split('/')):
        raise ValueError('unsafe archive path')
    if len(parts)==1:
        if parts[0] not in SOURCE_FILES and not (name.endswith('/') and parts[0] in SOURCE_DIRS) and not re.fullmatch(r'README[^/]*\.(?:md|txt)|requirements[^/]*\.txt',parts[0]):
            raise ValueError('unexpected root file: '+name)
    elif parts[0] not in SOURCE_DIRS: raise ValueError('unexpected source directory: '+name)
    if any(x.rstrip(' .')!=x or re.fullmatch(r'(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\..*)?',x,re.I) for x in parts): raise ValueError('nonportable archive path')
    if any(x in {'.git','.kcia-gui','.kcia-updates','__pycache__','.env','private','wan_state'} for x in parts) or p.suffix in {'.sqlite3','.pem','.pt','.pth','.ckpt','.safetensors','.pyc'}:
        raise ValueError('state or secret in source archive')
    return p


def archive_entries(z):
    seen=set(); total=0; entries=[]
    if len(z.infolist())>10000: raise ValueError('too many archive entries')
    for i in z.infolist():
        # zipfile may normalize backslashes on Windows or truncate NULs.
        # Validate the original archive name before trusting its normalized form.
        p=source_path(i.orig_filename)
        if i.orig_filename != i.filename:
            raise ValueError('normalized archive path differs from original')
        mode=stat.S_IFMT(i.external_attr>>16)
        if mode not in (0,stat.S_IFREG,stat.S_IFDIR) or (mode==stat.S_IFDIR and not i.is_dir()): raise ValueError('non-regular archive entry')
        # Case-insensitive filesystems (macOS/Windows) must not alias entries.
        key=str(p).casefold()
        if key in seen: raise ValueError('duplicate archive path')
        seen.add(key)
        total+=i.file_size
        if total>MAX_EXPANDED: raise ValueError('expanded archive too large')
        if not i.is_dir(): entries.append((i,p))
    required={'kcia.py','kcia_update.py','patchlib/webview_gui.py','web/desktop_webview.html','web/desktop_webview.js'}
    if not required.issubset({str(p) for _,p in entries}): raise ValueError('incomplete KCIA release')
    return entries


def extract(archive,dest,payload):
    verify_archive(archive,payload)
    with zipfile.ZipFile(archive) as z:
        entries=archive_entries(z)
        for i,p in entries:
            out=dest.joinpath(*p.parts); out.parent.mkdir(parents=True,exist_ok=True)
            with z.open(i) as src,out.open('xb') as dst: shutil.copyfileobj(src,dst)
            if i.external_attr & (0o100<<16): out.chmod(0o700)
            if out.suffix=='.py': compile(out.read_bytes(),str(p),'exec')
        # Verify version without executing downloaded Python.
        import ast
        tree=ast.parse((dest/'kcia_update.py').read_text(encoding='utf8'))
        values=[n.value.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='VERSION' for t in n.targets) and isinstance(n.value,ast.Constant)]
        if values!=[payload['version']]: raise ValueError('archive version differs from signed manifest')
        runtime_values=[n.value.value for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='RUNTIME_VERSION' for t in n.targets) and isinstance(n.value,ast.Constant)]
        if runtime_values!=[payload['runtime_version']] or requirements_digest(dest)!=payload['requirements_sha256']:
            raise ValueError('archive runtime contract differs from signed manifest')


def cache_dir(data_root):
    return Path(data_root)/'.kcia-updates'


def cached(cache,config,minimum):
    candidates=[]
    if not cache.is_dir(): return candidates
    for d in cache.iterdir():
        if not d.is_dir() or d.is_symlink() or not re.fullmatch(r'release-[0-9]+\.[0-9]+-[0-9a-f]{64}',d.name): continue
        try:
            with (d/'manifest.json').open('rb') as f: raw=f.read(MAX_MANIFEST+1)
            p=verify_manifest(raw,config)
            if d.name!=release_name(p) or version(p['version'])<=version(minimum) or not runtime_compatible(p): continue
            if (d/'release.zip').is_symlink() or (d/'manifest.json').is_symlink() or (d/'app').is_symlink(): continue
            verify_archive(d/'release.zip',p)
            candidates.append((p,d))
        except Exception: continue
    return sorted(candidates,key=lambda x:version(x[0]['version']),reverse=True)


def release_name(p): return 'release-'+p['version']+'-'+p['sha256']


def check(data_root, *, current=VERSION, config=None, downloader=fetch):
    config=load_config() if config is None else config
    if not config: return {'state':'unconfigured','current':current}
    cache=cache_dir(data_root); cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    prior=cached(cache,config,current)
    raw=downloader(config['manifest_url'],MAX_MANIFEST)
    p=verify_manifest(raw,config)
    if version(p['version'])>version(current) and not runtime_compatible(p):
        return {'state':'installer_required','current':current,'version':p['version'],
                'message':'Runtime changed. Install the latest KCIA desktop package: '+INSTALLER_URL,
                'installer_url':INSTALLER_URL}
    if prior and version(prior[0][0]['version'])>=version(p['version']):
        validate_installed(prior[0][1],prior[0][0])
        return {'state':'ready','current':current,'version':prior[0][0]['version']}
    if version(p['version'])<=version(current): return {'state':'current','current':current}
    stage=Path(tempfile.mkdtemp(prefix='.download-',dir=cache))
    try:
        downloader(p['url'],p['size'],stage/'release.zip')
        app=stage/'app'; app.mkdir()
        extract(stage/'release.zip',app,p)
        (stage/'manifest.json').write_bytes(raw)
        dest=cache/release_name(p)
        try: stage.rename(dest)
        except OSError:
            # Another GUI may have downloaded the same signed release.
            if not any(d==dest for _,d in cached(cache,config,current)): raise
            validate_installed(dest,p)
        return {'state':'ready','current':current,'version':p['version']}
    finally:
        if stage.exists(): shutil.rmtree(stage,ignore_errors=True)


def validate_installed(d,p):
    # Never execute an incomplete installation. Verify the staged source files
    # against the signed ZIP, including the launcher, before switching.
    with zipfile.ZipFile(d/'release.zip') as z:
        entries=archive_entries(z)
        expected={str(rel) for _,rel in entries}
        for path in (d/'app').rglob('*'):
            if path.is_symlink(): raise ValueError('symlink in staged source')
            if path.is_file() and path.relative_to(d/'app').as_posix() not in expected and path.suffix.lower() in {'.py','.pyc','.pyd','.so','.dll','.dylib','.js','.html','.pth'}:
                raise ValueError('unexpected executable in staged source')
        for i,rel in entries:
            out=d/'app'/Path(*rel.parts)
            if out.is_symlink() or not out.is_file() or not out.resolve().is_relative_to((d/'app').resolve()): raise ValueError('missing staged source')
            with z.open(i) as src: expected_hash=hashlib.file_digest(src,'sha256').hexdigest()
            if out.stat().st_size!=i.file_size or file_hash(out)!=expected_hash: raise ValueError('modified staged source')


def bootstrap(data_root):
    """Only on ordinary desktop startup; never mutate the old source tree."""
    if os.environ.get('KCIA_UPDATE_CHILD')=='1': return
    try:
        config=load_config()
        if not config:return
        for p,d in cached(cache_dir(data_root),config,VERSION):
            try:
                if not runtime_compatible(p): continue
                validate_installed(d,p)
            except Exception as exc:
                print('KCIA update skipped:',exc,file=sys.stderr); continue
            env=os.environ.copy()
            env.update(KCIA_UPDATE_CHILD='1', KCIA_UPDATE_CONFIG=str(config_path()), KCIA_DATA_DIR=str(Path(data_root).resolve()), PYTHONDONTWRITEBYTECODE='1')
            # Preserve the interpreter/venv. No shell, pip or remote command.
            command=[sys.executable,str(d/'app'/'kcia.py'),*sys.argv[1:]]
            if os.name=='nt':
                import subprocess
                raise SystemExit(subprocess.call(command,env=env,creationflags=subprocess.CREATE_NO_WINDOW))
            os.execve(sys.executable,command,env)
    except Exception as exc:
        print('KCIA update startup fallback:',exc,file=sys.stderr)


class UpdateMonitor:
    """Single background download per GUI; RPC returns immediately."""
    def __init__(self,data_root):
        self.data_root=data_root; self.lock=threading.Lock(); self.running=False
        self.result={'state':'idle','current':VERSION}
    def request(self):
        with self.lock:
            if not self.running:
                self.running=True
                self.result={'state':'checking','current':VERSION}
                threading.Thread(target=self._run,daemon=True,name='KCIA-update').start()
            return dict(self.result)
    def _run(self):
        try: result=check(self.data_root)
        except Exception as exc: result={'state':'error','current':VERSION,'message':str(exc) or type(exc).__name__}
        with self.lock: self.result=result; self.running=False
    def status(self):
        with self.lock:return dict(self.result)


def cli(argv):
    import argparse
    parser=argparse.ArgumentParser(description='KCIA signed desktop update manager')
    parser.add_argument('action',choices=['check','status'])
    args=parser.parse_args(argv)
    from patchlib.storage_location import choose_data_root
    root=choose_data_root()
    try:
        if args.action=='check': result=check(root)
        else:
            c=load_config()
            releases=cached(cache_dir(root),c,VERSION) if c else []
            result={'current':VERSION,'state':'ready' if releases else 'idle' if c else 'unconfigured', 'cached':[p['version'] for p,_ in releases]}
        print(json.dumps(result,ensure_ascii=False)); return 0
    except Exception as exc:
        print('KCIA update:',str(exc) or type(exc).__name__,file=sys.stderr);return 1
