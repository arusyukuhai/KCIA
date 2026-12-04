"""CI entrypoint: match a pre-established public key and sign release assets."""
import argparse, base64, json, os, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import kcia_update as u
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--tag',required=True);a=p.parse_args()
    if a.tag!='v'+u.VERSION:raise SystemExit('tag must match kcia_update.VERSION')
    config=u.load_config(ROOT/'update-channel.json')
    if not config:raise SystemExit('missing trusted release channel')
    base='https://github.com/arusyukuhai/KCIA/releases/'
    if config['manifest_url']!=base+'latest/download/manifest.json':raise SystemExit('unexpected manifest URL')
    secret=os.environ.pop('KCIA_RELEASE_SIGNING_KEY','')
    if not secret:raise SystemExit('missing protected release signing secret')
    key=Ed25519PrivateKey.from_private_bytes(base64.b64decode(secret,validate=True))
    if key.public_key().public_bytes_raw()!=base64.b64decode(config['public_key'],validate=True):raise SystemExit('signing key does not match pinned public key')
    archive=a.out/f'KCIA-{u.VERSION}-source.zip'
    payload={'schema':2,'version':u.VERSION,'url':base+'download/'+a.tag+'/'+archive.name,'sha256':u.file_hash(archive),'size':archive.stat().st_size,**u.runtime_contract()}
    envelope={'payload':payload,'signature':base64.b64encode(key.sign(u.canonical(payload))).decode('ascii')}
    raw=u.canonical(envelope);u.verify_manifest(raw,config)
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:u.extract(archive,Path(tmp),payload)
    (a.out/'manifest.json').write_bytes(raw)

if __name__=='__main__':main()
