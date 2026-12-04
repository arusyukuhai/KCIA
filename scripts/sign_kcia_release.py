"""Offline release signing. Never upload the private key or embed it in KCIA."""
import argparse
import base64
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import kcia_update as u
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives import serialization


def main():
    parser=argparse.ArgumentParser()
    sub=parser.add_subparsers(dest='command',required=True)
    gen=sub.add_parser('init');gen.add_argument('--key',type=Path,required=True);gen.add_argument('--manifest-url',required=True);gen.add_argument('--config',type=Path,required=True)
    sign=sub.add_parser('sign');sign.add_argument('--key',type=Path,required=True);sign.add_argument('--archive',type=Path,required=True);sign.add_argument('--version',required=True);sign.add_argument('--url',required=True);sign.add_argument('--output',type=Path,required=True)
    a=parser.parse_args()
    if a.command=='init':
        u.https(a.manifest_url)
        if a.key.resolve().is_relative_to(u.ROOT): parser.error('private key must be outside the source tree')
        key=Ed25519PrivateKey.generate()
        fd=os.open(a.key,os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600)
        with os.fdopen(fd,'wb') as f: f.write(key.private_bytes_raw())
        config={'enabled':True,'manifest_url':a.manifest_url,'public_key':base64.b64encode(key.public_key().public_bytes_raw()).decode('ascii')}
        with a.config.open('x',encoding='utf8') as f:json.dump(config,f,indent=2);f.write('\n')
    else:
        u.version(a.version);u.https(a.url)
        size=a.archive.stat().st_size
        if not 0<size<=u.MAX_ARCHIVE: parser.error('archive size out of range')
        payload={'schema':2,'version':a.version,'url':a.url,'sha256':u.file_hash(a.archive),'size':size,**u.runtime_contract()}
        # Check full archive and the declared version before signing.
        with tempfile.TemporaryDirectory() as tmp:u.extract(a.archive,Path(tmp),payload)
        key=Ed25519PrivateKey.from_private_bytes(a.key.read_bytes())
        envelope={'payload':payload,'signature':base64.b64encode(key.sign(u.canonical(payload))).decode('ascii')}
        with a.output.open('x',encoding='utf8') as f:json.dump(envelope,f,indent=2);f.write('\n')

if __name__=='__main__': main()
