"""Verified local macOS image runtime; installation and downloads are separate."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform

SOURCE_COMMIT = '5a1ba5d895bec4e07deab80d6d791721cd59d9c2'
SOURCE_URL = 'https://github.com/leejet/stable-diffusion.cpp.git'


def runtime_root(shared_data):
    base = Path(shared_data).resolve()
    root = base / 'runtime/image-native'
    if root.is_symlink() or root.parent.is_symlink():
        raise ValueError('Native image runtime directories cannot be symbolic links.')
    return root


def file_record(path):
    path = Path(path).resolve(strict=True)
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    stat = path.stat()
    return {'path': str(path), 'size_bytes': stat.st_size,
            'mtime_ns': stat.st_mtime_ns, 'sha256': digest.hexdigest()}


def native_manifest(shared_data, *, mode='cpu', verify=False, machine=None):
    root = runtime_root(shared_data)
    receipt = root / 'profile.json'
    if receipt.is_symlink():
        raise ValueError('Native image runtime receipt cannot be a symbolic link.')
    value = json.loads(receipt.read_text(encoding='utf-8'))
    machine = machine or platform.machine()
    if (value.get('schema_version'), value.get('platform'), value.get('architecture'),
            value.get('commit')) != (1, 'darwin', machine, SOURCE_COMMIT):
        raise ValueError('Image runtime was built for another platform, architecture or source revision.')
    if mode not in {'cpu', 'metal'} or mode not in value.get('backends', []):
        raise ValueError('Selected image backend was not built. Run bash Pandora.command images.')
    artifacts = value.get('artifacts')
    if not isinstance(artifacts, dict) or 'sd-server' not in artifacts:
        raise ValueError('Incomplete native image runtime receipt.')
    for name, record in artifacts.items():
        path = Path(record['path'])
        if (not path.is_absolute() or not path.resolve(strict=True).is_relative_to(root)
                or not path.is_file() or path.stat().st_size != record['size_bytes']):
            raise ValueError('Native image runtime artifact is missing or outside its cache: ' + name)
        if any(item.is_symlink() for item in (path, *path.parents) if item.is_relative_to(root)):
            raise ValueError('Native image runtime artifacts cannot use symbolic links: ' + name)
        if verify or path.stat().st_mtime_ns != record['mtime_ns']:
            if file_record(path)['sha256'] != record['sha256']:
                raise ValueError('Native image runtime checksum changed: ' + name)
    if value.get('files', {}).get('server') != artifacts['sd-server']:
        raise ValueError('Native image server identity differs from its receipt.')
    return value


def resolved_mode(mode, *, machine=None):
    machine = machine or platform.machine()
    if mode == 'auto':
        return 'metal' if machine == 'arm64' else 'cpu'
    if mode == 'metal' and machine != 'arm64':
        raise ValueError('This Mac image setup uses CPU on Intel; choose CPU or Auto.')
    if mode not in {'cpu', 'metal'}:
        raise ValueError('Choose CPU, Metal or Auto for Mac image generation; NVIDIA modes require Windows.')
    return mode
