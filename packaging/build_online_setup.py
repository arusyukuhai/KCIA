"""Compile a small Windows EXE with immutable, hash-pinned GitHub payloads."""
import hashlib
import json
import os
import re
import subprocess
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent
REPOSITORY = 'arusyukuhai/KCIA'


def release_tag(version):
    tag = os.environ.get('KCIA_WINDOWS_PAYLOAD_TAG', '')
    if tag != 'v'+version and not re.fullmatch(r'preview-[0-9]+-[0-9]+', tag):
        raise ValueError('Set KCIA_WINDOWS_PAYLOAD_TAG to v'+version+' or preview-RUN_ID-ATTEMPT')
    return tag


def manifest_source(tag, installer, assets):
    def literal(s):
        return json.dumps(s, ensure_ascii=True)
    rows = []
    for path in assets:
        if not 0 < path.stat().st_size < 2*1024**3:
            raise ValueError('Invalid release payload size: '+str(path))
        with path.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        url = f'https://github.com/{REPOSITORY}/releases/download/{quote(tag, safe="")}/{quote(path.name, safe="")}'
        rows.append(f'        new Payload({literal(path.name)}, {literal(url)}, {path.stat().st_size}L, {literal(digest)})')
    return ('internal static class PayloadManifest {\n'
            f'    internal const string Installer = {literal(installer.name)};\n'
            '    internal static readonly Payload[] Files = new Payload[] {\n'
            + ',\n'.join(rows) + '\n    };\n}\n')


def build_online_setup(stage, output, installer, slices, version, signed=False):
    tag = release_tag(version)
    source = stage/'PayloadManifest.cs'
    source.write_text(manifest_source(tag, installer, [installer, *slices]), encoding='utf-8')
    csc = Path(os.environ['WINDIR'])/'Microsoft.NET'/'Framework64'/'v4.0.30319'/'csc.exe'
    subprocess.run([str(csc), '/nologo', '/target:winexe', '/platform:x64',
                    '/reference:System.Windows.Forms.dll', '/reference:System.Drawing.dll',
                    '/win32icon:'+str(ROOT/'kcia-icon.ico'), '/out:'+str(output),
                    str(ROOT/'windows_online_setup.cs'), str(source)], check=True)
    subprocess.run([str(output), '--self-test'], check=True)
    if signed:
        from sign_windows import sign, verify
        sign(output); verify(output)
    if not 0 < output.stat().st_size < 5*1024**2:
        raise RuntimeError('Expected lightweight online installer below 5 MiB')
    (output.parent/'windows-payload-tag.txt').write_text(tag+'\n', encoding='ascii', newline='\n')
