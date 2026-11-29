"""Build native desktop distribution using a relocatable uv-managed CPython.
Run on the target OS, not via cross compilation. No runtime download on launch.
"""
from __future__ import annotations
import argparse, os, plistlib, platform, shutil, subprocess, sys, tempfile, zipfile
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


def build(out, torch_index):
    if sys.platform not in ('darwin','win32'): raise SystemExit('Build on macOS or Windows')
    win=sys.platform=='win32'; arch=platform.machine().lower()
    if (win and arch not in ('amd64','x86_64')) or (not win and arch!='arm64'):
        raise SystemExit('Supported targets: Windows x64 and macOS Apple Silicon')
    out.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='kcia-build-') as tmp:
        tmp=Path(tmp); env=os.environ.copy(); env['UV_PYTHON_INSTALL_DIR']=str(tmp/'managed')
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
        run('uv','pip','install','--python',py,'--system','--break-system-packages','--no-cache','torch>=2.3',*(['--index-url',torch_index] if torch_index else []))
        run('uv','pip','install','--python',py,'--system','--break-system-packages','--no-cache', '-r',app/'requirements-patches.txt','-r',app/'requirements-gui.txt','-r',app/'requirements-eval.txt','transformers<5')
        run(py,'-m','compileall','-q',app/'patchlib')
        # Verify imports and native training dependencies on the target OS.
        run(py,'-c','import torch, webview, aiortc, transformers, datasets; import patchlib.cli; print(torch.__version__, torch.cuda.is_available())',cwd=app)
        run(py,app/'kcia.py','update','status',cwd=app)
        run(py,'-m','pytest','-q','tests/test_v15115_update.py','tests/test_v15115_platform.py',cwd=app)
        # Remove bytecode: the staged signed updater never trusts unsigned pyc.
        for p in app.rglob('__pycache__'): shutil.rmtree(p)
        if win:
            # Convert the existing artwork without changing its design.
            run(sys.executable, '-c', 'from PIL import Image; import sys; Image.open(sys.argv[1]).save(sys.argv[2], format="ICO", sizes=[(16,16),(24,24),(32,32),(48,48),(64,64),(128,128),(256,256)])', app/'web/assets/kcia-icon.png', bundle/'KCIA.ico')
            run('powershell','-NoProfile','-NonInteractive','-File',ROOT/'packaging'/'build_launcher.ps1',bundle)
            run('iscc.exe','/Qp',f'/DSourceDir={bundle}',f'/DOutputDir={out}',f'/DVersion={update.VERSION}',ROOT/'packaging'/'windows.iss')
        else:
            macos=bundle/'Contents'/'MacOS'; macos.mkdir()
            launcher=macos/'KCIA'; shutil.copyfile(ROOT/'packaging'/'mac_launcher.sh',launcher);launcher.chmod(0o755)
            shutil.copyfile(app/'web/assets/kcia-icon.icns',resources/'KCIA.icns')
            (bundle/'Contents'/'Info.plist').write_bytes(plistlib.dumps({'CFBundleExecutable':'KCIA','CFBundleIdentifier':'com.arusyukuhai.kcia','CFBundleName':'KCIA','CFBundleDisplayName':'KCIA','CFBundlePackageType':'APPL','CFBundleShortVersionString':update.VERSION,'CFBundleVersion':update.VERSION,'CFBundleIconFile':'KCIA.icns','LSMinimumSystemVersion':'13.0','NSHighResolutionCapable':True}))
            # Ad hoc only. Developer ID/notarization is a separate release step.
            run('codesign','--force','--deep','--sign','-',bundle)
            stage=tmp/'dmg';stage.mkdir();shutil.move(bundle,stage/'KCIA.app');(stage/'Applications').symlink_to('/Applications')
            run('hdiutil','create','-volname','KCIA','-srcfolder',stage,'-ov','-format','UDZO',out/f'KCIA-{update.VERSION}-macos-arm64.dmg')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'dist');p.add_argument('--source-only',action='store_true');p.add_argument('--torch-index',default='');a=p.parse_args();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if a.source_only:source_archive(a.out/f'KCIA-{update.VERSION}-source.zip')
    else:build(a.out,a.torch_index)
