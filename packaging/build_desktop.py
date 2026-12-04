"""Build native desktop distribution using a relocatable uv-managed CPython.
Run on the target OS, not via cross compilation. No runtime download on launch.
"""
from __future__ import annotations
import argparse, json, os, plistlib, platform, shutil, subprocess, sys, tempfile, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import kcia_update as update


def run(*args, **kwargs):
    subprocess.run([str(a) for a in args],check=True,**kwargs)


def source_archive(target):
    # Only tracked, updater-allowed source. Refuse unsafe content, not arbitrary
    # local trees. Build from a clean Git checkout; staged changes are included.
    files=subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name in sorted(set(files)):
            if not name or name.startswith(('.github/','packaging/')) or name in {'.DS_Store','.gitattributes'} or '/.DS_Store' in name: continue
            p=ROOT/name
            if not p.is_file() or p.is_symlink(): raise ValueError('not a regular tracked file: '+name)
            try: update.source_path(name)
            except ValueError: raise ValueError('refusing to package unexpected tracked file: '+name)
            z.write(p,name)
    with zipfile.ZipFile(target) as z: update.archive_entries(z)


def prepare(tmp, torch_index):
    if sys.platform not in ('darwin','win32'): raise SystemExit('Build on macOS or Windows')
    win=sys.platform=='win32'; arch=platform.machine().lower()
    torch_index=torch_index or ('https://download.pytorch.org/whl/cu128' if win else '')
    cuda128=win and torch_index.rstrip('/').endswith('/cu128')
    if (win and arch not in ('amd64','x86_64')) or (not win and arch!='arm64'):
        raise SystemExit('Supported targets: Windows x64 and macOS Apple Silicon')
    tmp.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy(); env['UV_PYTHON_INSTALL_DIR']=str(tmp/'managed')
    run('uv','python','install','3.12',env=env)
    managed=Path(subprocess.check_output(['uv','python','find','--managed-python','3.12'],env=env,text=True).strip())
    base=Path(subprocess.check_output([str(managed),'-c','import sys; print(sys.base_prefix)'],text=True).strip())
    bundle=tmp/('KCIA' if win else 'KCIA.app'); resources=bundle if win else bundle/'Contents'/'Resources'
    resources.mkdir(parents=True); runtime=resources/'runtime'; app=resources/'app'; app.mkdir()
    shutil.copytree(base,runtime,symlinks=True)
    py=runtime/('python.exe' if win else 'bin/python3.12')
    if not py.is_file(): raise RuntimeError('bundled interpreter not found: '+str(py))
    archive=tmp/'source.zip'; source_archive(archive)
    with zipfile.ZipFile(archive) as z:z.extractall(app)
    # Requirements are installed inside the bundled interpreter rather than
    # a non-relocatable venv or a frozen executable which breaks -m workers.
    install=['uv','pip','install','--python',py,'--system','--break-system-packages','--no-cache']
    requirements=[arg for name in update.RUNTIME_REQUIREMENTS for arg in ('-r',app/name)]
    if cuda128:
        # The PyTorch CUDA index also contains outdated non-torch packages.
        # Use an explicit Windows CPython 3.12 CUDA wheel and resolve all other
        # packages from PyPI, in one transaction. Avoid unsafe global index merging.
        wheel='https://download.pytorch.org/whl/cu128/torch-2.11.0%2Bcu128-cp312-cp312-win_amd64.whl'
        run(*install,'--index-url','https://pypi.org/simple','torch @ '+wheel,*requirements)
    elif torch_index:
        # Optional custom index is an explicit local builder choice. Permit
        # fallback for packages absent at a compatible version on that index.
        run(*install,'torch>=2.3','--extra-index-url',torch_index,'--index-strategy','unsafe-first-match')
        version=subprocess.check_output([str(py),'-c','import torch; print(torch.__version__)'],text=True).strip()
        constraint=tmp/'torch-constraint.txt'
        constraint.write_text('torch=='+version+'\n',encoding='utf-8')
        run(*install,'--constraint',constraint,'--extra-index-url',torch_index,'--index-strategy','unsafe-first-match',*requirements)
    else:
        run(*install,*requirements)
    run('uv','pip','check','--python',py)
    # Capture the exact resolved environment (per OS / architecture) for audit
    # and runtime validation. Do not reuse an old lock from another platform.
    lock=subprocess.check_output(['uv','pip','freeze','--python',str(py)],text=True)
    (runtime/'kcia-runtime-lock.txt').write_text(lock,encoding='utf-8')
    versions=json.loads(subprocess.check_output([str(py),'-c',
        'import json, importlib.metadata as m; from packaging.utils import canonicalize_name; '
        'print(json.dumps({canonicalize_name(d.metadata["Name"]):d.version for d in m.distributions()}))'],text=True))
    marker={**update.runtime_contract(app),'versions':versions}
    (runtime/update.RUNTIME_MARKER).write_text(json.dumps(marker,sort_keys=True,indent=2),encoding='utf-8')
    run(py,'-c','import kcia_update; kcia_update.ensure_runtime()',cwd=app)

    # Verify Qwen3.5 support in the bundled runtime.
    run(py, '-c', '''
import transformers, tokenizers
from transformers import AutoConfig, Qwen3_5ForCausalLM
cfg = AutoConfig.for_model("qwen3_5")
assert cfg.model_type == "qwen3_5"
print("Transformers:", transformers.__version__, "tokenizers:", tokenizers.__version__)
print("Qwen3.5 compatibility: PASS")
''', cwd=app)

    if cuda128:
        run(py,'-c',"""
import torch
from patchlib.mps_policy_v92 import safe_auto_device
assert torch.backends.cuda.is_built() and torch.version.cuda == '12.8'
assert torch.__version__ == '2.11.0+cu128', torch.__version__
assert safe_auto_device(cuda=False,mps=False) == 'cpu'
assert safe_auto_device(cuda=True,mps=False) == 'cuda'
for device in ['cpu'] + (['cuda'] if torch.cuda.is_available() else []):
    x=torch.ones(8,device=device,requires_grad=True)
    (x*x).sum().backward()
    assert torch.all(x.grad==2).item()
print(torch.__version__,torch.version.cuda,torch.cuda.is_available())
""",cwd=app)
    run(py,'-m','compileall','-q',app/'patchlib')
    # Verify imports and native training dependencies on the target OS.
    run(py,'-c','import torch, webview, aiortc, transformers, datasets; import patchlib.cli; print(torch.__version__, torch.cuda.is_available())',cwd=app)
    run(py,app/'kcia.py','update','status',cwd=app)
    run(py,'-m','pytest','-q','tests/test_v15115_update.py','tests/test_v15115_platform.py',cwd=app)
    # Remove bytecode: the staged signed updater never trusts unsigned pyc.
    for pattern in ('__pycache__','.pytest_cache'):
        for p in list(app.rglob(pattern)): shutil.rmtree(p)
    if win:
        run('powershell','-NoProfile','-NonInteractive','-File',ROOT/'packaging'/'build_launcher.ps1',bundle)
    else:
        macos=bundle/'Contents'/'MacOS'; macos.mkdir()
        launcher=macos/'KCIA'; run('clang','-O2','-Wall','-Wextra','-o',launcher,ROOT/'packaging'/'mac_launcher.c')
        shutil.copyfile(app/'web/assets/kcia-icon.icns',resources/'KCIA.icns')
        (bundle/'Contents'/'Info.plist').write_bytes(plistlib.dumps({'CFBundleExecutable':'KCIA','CFBundleIdentifier':'com.arusyukuhai.kcia','CFBundleName':'KCIA','CFBundleDisplayName':'KCIA','CFBundlePackageType':'APPL','CFBundleShortVersionString':update.VERSION,'CFBundleVersion':update.VERSION,'CFBundleIconFile':'KCIA.icns','LSMinimumSystemVersion':'13.0','NSHighResolutionCapable':True}))


def finish(tmp, out, signed=False):
    win=sys.platform=='win32'
    if not win and sys.platform!='darwin': raise SystemExit('Native build OS required')
    bundle=tmp/('KCIA' if win else 'KCIA.app')
    if not bundle.is_dir(): raise ValueError('Prepare the bundle first')
    out.mkdir(parents=True,exist_ok=True)
    if win:
        setup=out/f'KCIA-{update.VERSION}-windows-x64-runtime.exe'
        from build_online_setup import build_online_setup, release_tag
        release_tag(update.VERSION)  # Fail before compiling if target release is unknown.
        online=out/f'KCIA-{update.VERSION}-windows-x64-setup.exe'
        if online.exists() or (out/'windows-payload-tag.txt').exists() or setup.exists() or any(out.glob(setup.stem+'-*.bin')) or any(out.glob(online.stem+'-*.bin')):
            raise RuntimeError('Use a fresh output directory: existing Windows installer assets could be mixed with this build')
        sign_options=[]
        if signed:
            from sign_windows import sign, verify, inno_sign_tool
            sign(bundle/'KCIA.exe'); verify(bundle/'KCIA.exe')
            (tmp/'signed-uninstallers').mkdir(exist_ok=True)
            sign_options=['/DSignedRelease=1',inno_sign_tool()]
        run('iscc.exe','/Qp',f'/DSourceDir={bundle}',f'/DOutputDir={out}',f'/DVersion={update.VERSION}',*sign_options,ROOT/'packaging'/'windows.iss')
        setup=out/f'KCIA-{update.VERSION}-windows-x64-runtime.exe'
        slices=list(out.glob(setup.stem+'-*.bin'))
        if not slices or {p.name for p in slices}!={f'{setup.stem}-{n}.bin' for n in range(1,len(slices)+1)}:
            raise RuntimeError('Missing or non-contiguous installer slices')
        for p in [setup,*slices]:
            if not 0<p.stat().st_size<2*1024**3:
                raise RuntimeError('Invalid release asset size: '+str(p))
        if signed: verify(setup)
        build_online_setup(tmp,online,setup,sorted(slices),update.VERSION,signed)
    else:
        from sign_macos import sign_app, sign_and_notarize_dmg
        if signed: sign_app(bundle)
        else: run('codesign','--force','--deep','--sign','-',bundle)
        stage=tmp/'dmg';stage.mkdir();shutil.move(bundle,stage/'KCIA.app');(stage/'Applications').symlink_to('/Applications')
        dmg=out/f'KCIA-{update.VERSION}-macos-arm64.dmg'
        run('hdiutil','create','-volname','KCIA','-srcfolder',stage,'-ov','-format','UDZO',dmg)
        if signed: sign_and_notarize_dmg(dmg)
        if not 0<dmg.stat().st_size<2*1024**3:
            raise RuntimeError('Invalid GitHub release DMG size: '+str(dmg))


def build(out,torch_index,signed=False):
    with tempfile.TemporaryDirectory(prefix='kcia-build-') as tmp:
        stage=Path(tmp)/'stage';prepare(stage,torch_index);finish(stage,out,signed)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'dist');p.add_argument('--source-only',action='store_true');p.add_argument('--torch-index',default='');p.add_argument('--prepare',type=Path);p.add_argument('--finish',type=Path);p.add_argument('--signed',action='store_true');a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if sum(bool(x) for x in (a.source_only,a.prepare,a.finish))>1:p.error('Choose one build phase')
    if a.source_only:source_archive(a.out/f'KCIA-{update.VERSION}-source.zip')
    elif a.prepare:prepare(a.prepare.resolve(),a.torch_index)
    elif a.finish:finish(a.finish.resolve(),a.out,a.signed)
    else:build(a.out,a.torch_index,a.signed)
