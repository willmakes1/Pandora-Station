"""Package committed public source and verified redistributable runtime payloads.

Never reads application settings, model caches, databases or a running VM.
The Windows bootstrap contributes only pinned payloads, never its older app.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
BOOTSTRAP_SHA256 = '67ba913d2dc68bf0f0b04915f2568f07b26b325b14853d53ea095ab1bd6a9f8d'
PRIVATE_MODULES = {'pandora/private_integrations.py', 'pandora/private_knowledge_reader.py',
                   'pandora/private_owner_email.py'}


def safe_name(name):
    path = PurePosixPath(name)
    if (not name or '\\' in name or ':' in name or path.is_absolute() or
            any(part in {'..', '.', ''} for part in path.parts) or path.as_posix() != name):
        raise ValueError('Unsafe package member: ' + name)
    if (any(part in {'user_data', '.git', 'models', 'reference', '.ssh', '.idea', '__pycache__'}
            or part.startswith(('.venv', '.env')) for part in path.parts)
            or name in PRIVATE_MODULES or path.suffix.lower() in {
                '.gguf', '.safetensors', '.key', '.pem', '.token', '.pyc', '.blend', '.blend1'}):
        raise ValueError('Private/runtime state cannot be packaged: ' + name)
    return name


def committed_files():
    rows = subprocess.check_output(['git', 'ls-tree', '-rz', 'HEAD'], cwd=ROOT).split(b'\0')
    files = {}
    for row in rows:
        if not row:
            continue
        metadata, raw_name = row.split(b'\t', 1)
        mode, kind, sha = metadata.split()
        name = safe_name(raw_name.decode('utf8'))
        if kind != b'blob' or mode not in {b'100644', b'100755'}:
            raise ValueError('Linked/submodule entry is not distributable: ' + name)
        if name == 'SOURCE-FILES.sha256':
            continue  # Recalculate against the exact committed bytes below.
        data = subprocess.check_output(['git', 'cat-file', 'blob', sha.decode()], cwd=ROOT)
        files[name] = (data, int(mode, 8))
    if 'Pandora.command' not in files or files['Pandora.command'][1] & 0o111 == 0:
        raise ValueError('Committed Mac launcher must have executable permissions.')
    return files


def version_of(files):
    tree = ast.parse(files['pandora/__init__.py'][0].decode('utf8'))
    version = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == '__version__' for t in node.targets))
    if not re.fullmatch(r'\d+\.\d+\.\d+', version):
        raise ValueError('Expected a semantic release version.')
    return version


def write_member(archive, name, data, mode=0o100644):
    entry = zipfile.ZipInfo(name)
    entry.create_system = 3
    entry.external_attr = mode << 16
    entry.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(entry, data)


def inventory(files):
    return ''.join(f'{hashlib.sha256(data).hexdigest()}  {name}\n'
                   for name, (data, _) in sorted(files.items())).encode('utf8')


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def finish(path):
    # Verify exact member bytes, CRCs and inventory before a release can upload.
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len({name.casefold() for name in names}):
            raise ValueError('Duplicate output archive members.')
        manifest = next((name for name in ('FILES.sha256', 'SOURCE-FILES.sha256',
            'Pandora-Station/SOURCE-FILES.sha256') if name in names), None)
        if manifest is None:
            raise ValueError('Output archive has no checksum inventory.')
        prefix = 'Pandora-Station/' if manifest.startswith('Pandora-Station/') else ''
        expected = {prefix + line.split('  ', 1)[1]: line.split('  ', 1)[0]
            for line in archive.read(manifest).decode('utf8').splitlines()}
        if set(expected) != set(names) - {manifest}:
            raise ValueError('Output archive inventory differs from its members.')
        for name, expected_hash in expected.items():
            with archive.open(name) as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != expected_hash:
                raise ValueError('Output archive member failed verification: ' + name)
    digest = checksum(path)
    path.with_suffix('.zip.sha256').write_text(digest + '  ' + path.name + '\n', encoding='ascii')
    return {'name': path.name, 'bytes': path.stat().st_size, 'sha256': digest}


def package_source(files, output, version, *, mac=False):
    target = output / f'Pandora-Station-{"macOS" if mac else "Source"}-v{version}.zip'
    prefix = 'Pandora-Station/' if mac else ''
    with zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name, (data, mode) in sorted(files.items()):
            write_member(archive, prefix + name, data, mode)
        write_member(archive, prefix + 'SOURCE-FILES.sha256', inventory(files))
    return finish(target)


def package_windows(files, bootstrap, output, version):
    if checksum(bootstrap) != BOOTSTRAP_SHA256:
        raise ValueError('Windows bootstrap archive checksum mismatch.')
    target = output / f'Pandora-Station-Windows-v{version}.zip'
    entries = {}
    for name, record in files.items():
        if name.startswith('distribution/installer/'):
            entries[name.removeprefix('distribution/')] = record
        elif name in {'distribution/distribution_profile.json', 'distribution/python_manifest.json',
                      'distribution/runtime_manifest.json'}:
            entries[name.removeprefix('distribution/')] = record
        elif not name.startswith(('distribution/', 'tests/', '.github/')) and name != '.gitattributes':
            entries['app/' + name] = record
    for name in ('Pandora.cmd', 'LICENSE'):
        entries[name] = files[name]
    for name, record in files.items():
        if name.startswith('LICENSES/'):
            entries[name] = record
    readme = files['README.md'][0].decode('utf8').replace('](assets/docs/', '](app/assets/docs/').replace('](docs/guide/', '](app/docs/guide/')
    entries['README.md'] = (readme.encode('utf8'), 0o100644)
    digests = {name: hashlib.sha256(data).hexdigest() for name, (data, _) in entries.items()}
    with zipfile.ZipFile(bootstrap) as previous, zipfile.ZipFile(target, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        names = previous.namelist()
        if len(names) != len(set(name.casefold() for name in names)):
            raise ValueError('Duplicate bootstrap members.')
        old_inventory = dict((line.split('  ', 1)[1], line.split('  ', 1)[0])
                             for line in previous.read('FILES.sha256').decode('utf8').splitlines())
        for name, (data, mode) in sorted(entries.items()):
            safe_name(name)
            write_member(archive, name, data, mode)
        payloads = [name for name in names if name.startswith('payloads/') and not name.endswith('/')]
        if not payloads:
            raise ValueError('Bootstrap has no redistributable payloads.')
        for name in payloads:
            # Model-shaped suffixes are allowed here only because the entire
            # published bootstrap and each payload hash are pinned above/below.
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
                raise ValueError('Unsafe bootstrap payload name.')
            digest = hashlib.sha256()
            with previous.open(name) as source, archive.open(name, 'w', force_zip64=True) as dest:
                while chunk := source.read(1024 * 1024):
                    digest.update(chunk)
                    dest.write(chunk)
            value = digest.hexdigest()
            if value != old_inventory.get(name):
                raise ValueError('Bootstrap payload checksum mismatch: ' + name)
            digests[name] = value
        manifest = ''.join(f'{value}  {name}\n' for name, value in sorted(digests.items())).encode('utf8')
        write_member(archive, 'FILES.sha256', manifest)
    return finish(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('dist'))
    parser.add_argument('--payload-archive', type=Path, required=True)
    args = parser.parse_args()
    files = committed_files()
    version = version_of(files)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = [package_source(files, output, version), package_source(files, output, version, mac=True),
               package_windows(files, args.payload_archive.resolve(strict=True), output, version)]
    print(json.dumps({'version': version, 'assets': results, 'private_state_included': False}, indent=2))


if __name__ == '__main__':
    main()
