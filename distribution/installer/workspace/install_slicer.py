"""Install pinned Orca software inside the new distro; never contact a printer."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import urllib.request

VERSION = '2.5.3'
COMMIT = '40c05129f566f3aef354ef4f9a6b3761fc678365'
FILES = (
    ('OrcaSlicer_Linux_AppImage_Ubuntu2404_V2.5.3.AppImage',
     'https://github.com/OrcaSlicer/OrcaSlicer/releases/download/v2.5.3/OrcaSlicer_Linux_AppImage_Ubuntu2404_V2.5.3.AppImage',
     '9f267beb0d6264d0326c888616d2a5a81461acb847de1c44a5a3178b3049b89a'),
    ('orca-source-40c0512.tar.gz', 'https://codeload.github.com/OrcaSlicer/OrcaSlicer/tar.gz/' + COMMIT,
     'e4e0d4701ef2cdbeca1a03140bb5b58fcc3c2b5161eb4304a6cea123f60b64c3'),
)
ARM_APPIMAGE = (
    'OrcaSlicer_Linux_AppImage_Ubuntu2404_aarch64_V2.5.3.AppImage',
    'https://github.com/OrcaSlicer/OrcaSlicer/releases/download/v2.5.3/OrcaSlicer_Linux_AppImage_Ubuntu2404_aarch64_V2.5.3.AppImage',
    'c81ccb6553e92d138d3a67e887029cf82f7f68c44df7a6c9fea9eb0675f53810',
)


def files_for_architecture(machine=None):
    """Official release artifacts; the profile source stays identical on both CPUs."""
    machine = (machine or platform.machine()).lower()
    if machine in {'aarch64', 'arm64'}:
        return (ARM_APPIMAGE, FILES[1])
    if machine in {'x86_64', 'amd64'}:
        return FILES
    raise RuntimeError('No verified OrcaSlicer artifact for architecture: ' + machine)


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def acquire(root, payloads, row):
    name, url, expected = row
    target = root / name
    if target.exists():
        if digest(target) != expected:
            raise RuntimeError('Existing Orca installer checksum mismatch: ' + name)
        return target
    supplied = payloads / name
    temporary = target.with_suffix('.partial')
    if supplied.is_file():
        shutil.copyfile(supplied, temporary)
    else:
        with urllib.request.urlopen(url, timeout=120) as response, temporary.open('wb') as output:
            shutil.copyfileobj(response, output, 1024 * 1024)
    if digest(temporary) != expected:
        raise RuntimeError('Orca installer checksum mismatch: ' + name)
    temporary.replace(target)
    return target


def install(payloads):
    files = files_for_architecture()
    root = Path('/opt/pandora-slicer')
    root.mkdir(exist_ok=True)
    archive, source = [acquire(root, payloads, row) for row in files]
    archive.chmod(0o755)
    runtime = root / 'squashfs-root'
    # The executable can appear early in an interrupted extraction. A marker
    # written only after validation makes Repair re-extract incomplete installs.
    ready = root / 'runtime-ready.sha256'
    if (not (runtime / 'bin/orca-slicer').is_file()
            or not ready.is_file() or ready.read_text().strip() != files[0][2]):
        subprocess.run([str(archive), '--appimage-extract'], cwd=root,
                       stdout=subprocess.DEVNULL, check=True)
    runtime.chmod(0o755)
    for path in runtime.rglob('*'):
        if not path.is_symlink():
            path.chmod(0o755 if path.is_dir() or path.stat().st_mode & 0o111 else 0o644)
    profiles = root / 'profiles'
    profiles.mkdir(exist_ok=True)
    prefix = 'OrcaSlicer-' + COMMIT + '/resources/profiles/'
    with tarfile.open(source) as bundle:
        for member in bundle:
            if member.isfile() and member.name.startswith(prefix) and member.name.endswith('.json'):
                relative = PurePosixPath(member.name[len(prefix):])
                if relative.is_absolute() or '..' in relative.parts:
                    raise ValueError('Unsafe Orca profile archive path')
                target = profiles / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.extractfile(member) as stream:
                    target.write_bytes(stream.read())
    manifest = {
        'name': 'OrcaSlicer', 'version': VERSION, 'runtime_root': str(runtime),
        'release_url': 'https://github.com/OrcaSlicer/OrcaSlicer/releases/tag/v' + VERSION,
        'download_url': files[0][1], 'sha256': files[0][2],
        'architecture': platform.machine().lower(),
        'hash_source': 'GitHub official release asset digest',
        'source_commit': COMMIT, 'source_archive_url': files[1][1],
        'source_archive_sha256': files[1][2], 'profiles_root': str(profiles),
        'executable_sha256': digest(runtime / 'bin/orca-slicer'),
        'offline_runtime': True, 'printer_dispatch': False,
    }
    (root / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Preserve source and its license alongside the binary for redistribution.
    env = dict(os.environ, APPDIR=str(runtime),
        LD_LIBRARY_PATH=str(runtime/'lib/orca-runtime') + ':' + str(runtime/'bin'))
    subprocess.run([str(runtime/'bin/orca-slicer'), '--help'], env=env, cwd=root,
                   stdout=subprocess.DEVNULL, check=True, timeout=90)
    ready.write_text(files[0][2] + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--payloads', type=Path, required=True)
    install(parser.parse_args().payloads)
