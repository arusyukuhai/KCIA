"""Developer ID signing of nested code, then Apple notary submission and staple."""
from __future__ import annotations
import json, os, subprocess
from pathlib import Path

MACHO={bytes.fromhex(x) for x in ('feedface','cefaedfe','feedfacf','cffaedfe','cafebabe','bebafeca','cafebabf','bfbafeca')}

def run(*args): subprocess.run([str(x) for x in args],check=True)
def identity():
    ident=os.environ.get('KCIA_MAC_SIGN_IDENTITY','')
    if not ident.startswith('Developer ID Application:'):raise RuntimeError('Developer ID Application identity required')
    return ident

def codesign(path,*,hardened=True,entitlements=None):
    args=['codesign','--force','--timestamp','--sign',identity()]
    if hardened:args+=['--options','runtime']
    keychain=os.environ.get('KCIA_MAC_KEYCHAIN')
    if keychain:args+=['--keychain',keychain]
    if entitlements:args+=['--entitlements',str(entitlements)]
    run(*args,path)

def macho(path):
    if path.is_symlink() or not path.is_file():return False
    with path.open('rb') as f:magic=f.read(4)
    if magic not in MACHO:return False
    if magic in {bytes.fromhex('cafebabe'),bytes.fromhex('bebafeca')}:
        # Java class files share the universal-binary magic.
        return 'Mach-O' in subprocess.check_output(['file','-b',str(path)],text=True)
    return True

def sign_app(bundle):
    bundle=Path(bundle);identity()
    # Never follow runtime symlinks out of the app. Leaf Mach-O files first,
    # then framework/app bundles deepest first and the outer app last.
    nodes=list(bundle.rglob('*'))
    for path in nodes:
        if path.is_symlink() and not path.resolve().is_relative_to(bundle.resolve()):
            raise RuntimeError('External symlink in app: '+str(path))
    main=bundle/'Contents/MacOS/KCIA'
    for path in sorted(nodes,key=lambda p:len(p.parts),reverse=True):
        if path==main or not macho(path):continue
        ent=Path(__file__).with_name('python-entitlements.plist') if path.name.startswith('python') and path.parent.name=='bin' else None
        codesign(path,entitlements=ent)
    for path in sorted(nodes,key=lambda p:len(p.parts),reverse=True):
        if not path.is_symlink() and path.is_dir() and path.suffix in {'.framework','.app','.xpc','.appex'}:
            codesign(path)
    codesign(bundle)
    run('codesign','--verify','--deep','--strict','--verbose=2',bundle)
    # Check the interpreter after signing without creating bytecode in bundle.
    py=bundle/'Contents/Resources/runtime/bin/python3.12'
    subprocess.run([str(py),'-B','-c','import torch, webview, aiortc; print(torch.__version__)'],check=True,env={**os.environ,'PYTHONNOUSERSITE':'1'})
    run('codesign','--verify','--deep','--strict','--verbose=2',bundle)

def sign_and_notarize_dmg(dmg):
    profile=os.environ.get('KCIA_NOTARY_PROFILE','')
    if not profile:raise RuntimeError('Notary credential profile required')
    codesign(dmg,hardened=False)
    run('codesign','--verify','--verbose=2',dmg)
    credentials=['--keychain-profile',profile]
    if os.environ.get('KCIA_MAC_KEYCHAIN'):credentials+=['--keychain',os.environ['KCIA_MAC_KEYCHAIN']]
    command=['xcrun','notarytool','submit',str(dmg),*credentials,'--wait','--output-format','json','--timeout','60m']
    proc=subprocess.run(command,capture_output=True,text=True)
    try:result=json.loads(proc.stdout)
    except ValueError:raise RuntimeError('Notarization did not return JSON: '+proc.stderr[-1000:]) from None
    if proc.returncode or result.get('status')!='Accepted':
        if result.get('id'):subprocess.run(['xcrun','notarytool','log',result['id'],*credentials],check=False)
        raise RuntimeError('Notarization not accepted: '+str(result.get('status')))
    run('xcrun','stapler','staple',dmg);run('xcrun','stapler','validate',dmg)
    run('spctl','-a','-t','open','--context','context:primary-signature','-v',dmg)
