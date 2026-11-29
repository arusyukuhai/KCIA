"""Sign and verify PE files using SignTool (cloud dlib or Windows cert store).
Called by Inno Setup for both its installer and generated uninstaller.
"""
from __future__ import annotations
import os, re, subprocess, sys
from pathlib import Path

def tool():
    value=os.environ.get('KCIA_SIGNTOOL','')
    if not value: raise RuntimeError('KCIA_SIGNTOOL must point to Windows SDK SignTool')
    return value

def sign_args():
    dlib=os.environ.get('KCIA_SIGN_DLIB',''); metadata=os.environ.get('KCIA_SIGN_METADATA','')
    thumb=os.environ.get('KCIA_SIGN_CERT_THUMBPRINT','').replace(' ','')
    if dlib and metadata and not thumb:
        provider=['/dlib',dlib,'/dmdf',metadata]; timestamp='http://timestamp.acs.microsoft.com'
    elif thumb and not dlib and not metadata and re.fullmatch(r'[0-9a-fA-F]{40}',thumb):
        provider=['/sha1',thumb,'/s','My']; timestamp=os.environ.get('KCIA_SIGN_TIMESTAMP','http://timestamp.digicert.com')
    else: raise RuntimeError('Configure exactly one signing provider (Azure dlib + metadata, or certificate thumbprint)')
    return [tool(),'sign','/fd','SHA256','/tr',timestamp,'/td','SHA256',*provider]

def sign(path): subprocess.run([*sign_args(),str(path)],check=True)
def verify(path): subprocess.run([tool(),'verify','/pa','/all','/v','/tw',str(path)],check=True)
def inno_sign_tool():
    # Inno expands $q into quotes and $f into a quoted target file. No shell
    # command or secret is passed through the installer compiler command line.
    return '/SKCIASign=$q'+sys.executable+'$q $q'+str(Path(__file__).resolve())+'$q $f'

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: sign_windows.py FILE')
    sign(Path(sys.argv[1]));verify(Path(sys.argv[1]))
