"""Operator-only optional coding/game dependencies for the owned Ubuntu guest.

No services are enabled or started. No model, Unity, Unreal, or project packages
are downloaded. Run with --plan to inspect without changing the guest.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import zipfile

ROOT = Path('/opt/pandora-projects')
GODOT_VERSION = '4.5.1-stable'
EDITOR_VERSION = '4.150.0'
# Reviewed official GitHub release asset SHA-256 digests, 2026-12-15.
# Godot digests were also checked against that release's SHA512-SUMS.txt.
GODOT_HASHES = {
    'x86_64': '02ec53d1cc7dbb9cc6355393c61b9ab43d1244751a124f10248a4802830788cd',
    'aarch64': '4a2c6bd5066aca9d207c75f540645e29272b129f2cf321d8ba30d922af11b00f',
}
EDITOR_HASHES = {
    'x86_64': 'd3f85e164e984c41c763fe15583a3c12644849fa353f10a04c48e96a5a4ff210',
    'aarch64': 'be3c30e6e4269081324c52347035f1cb50a9f2f7ff22ede7fe5a20a9a8894b59',
}
BASE_COMPONENTS = ('python', 'web', 'cpp', 'godot', 'display')
PACKAGES = {
    'python': ('python3-venv', 'python3-dev', 'python3-pygame', 'python3-opencv'),
    'web': ('nodejs', 'npm'),
    'cpp': ('build-essential', 'cmake', 'ninja-build', 'pkg-config',
            'libsdl2-dev', 'libsdl2-image-dev', 'libsdl2-mixer-dev', 'libsdl2-ttf-dev'),
    'godot': ('libasound2t64', 'libpulse0', 'libx11-6', 'libxcursor1', 'libxi6',
              'libxinerama1', 'libxrandr2', 'libxrender1', 'libgl1', 'libegl1',
              'libgl1-mesa-dri', 'libvulkan1', 'libfontconfig1', 'fonts-dejavu-core'),
    'display': ('xvfb', 'xauth', 'x11vnc', 'websockify', 'novnc', 'x11-utils', 'x11-xkb-utils', 'xkb-data',
                'libgl1-mesa-dri', 'pulseaudio', 'pulseaudio-utils', 'ffmpeg'),
    'editor': ('ca-certificates', 'libatomic1'),
}


def architecture(value=None):
    value = (value or platform.machine()).lower()
    value = {'amd64': 'x86_64', 'arm64': 'aarch64'}.get(value, value)
    if value not in GODOT_HASHES:
        raise ValueError('Coding runtimes support only Ubuntu x86_64 and aarch64 guests.')
    return value


def components(values=None):
    values = values or ('all',)
    if isinstance(values, str):
        values = values.split(',')
    selected = set()
    for value in values:
        if value == 'all':
            selected.update(BASE_COMPONENTS)
        elif value in PACKAGES:
            selected.add(value)
        else:
            raise ValueError('Unknown runtime component: ' + str(value))
    return tuple(name for name in PACKAGES if name in selected)


def archive_spec(kind, arch):
    arch = architecture(arch)
    if kind == 'godot':
        suffix = 'x86_64' if arch == 'x86_64' else 'arm64'
        name = f'Godot_v{GODOT_VERSION}_linux.{suffix}.zip'
        return {'name': name, 'sha256': GODOT_HASHES[arch],
                'url': f'https://github.com/godotengine/godot/releases/download/{GODOT_VERSION}/{name}',
                'max_bytes': 200_000_000}
    if kind == 'editor':
        suffix = 'amd64' if arch == 'x86_64' else 'arm64'
        name = f'code-server-{EDITOR_VERSION}-linux-{suffix}.tar.gz'
        return {'name': name, 'sha256': EDITOR_HASHES[arch],
                'url': f'https://github.com/coder/code-server/releases/download/v{EDITOR_VERSION}/{name}',
                'max_bytes': 400_000_000}
    raise ValueError('Unsupported archive runtime.')


def install_plan(selected=None, arch=None):
    selected, arch = components(selected), architecture(arch)
    packages = sorted({'ca-certificates', *(package for name in selected for package in PACKAGES[name])})
    return {'schema': 1, 'architecture': arch, 'components': list(selected),
            'apt_commands': [['/usr/bin/apt-get', 'update'],
                ['/usr/bin/apt-get', 'install', '-y', '--no-install-recommends', '--no-upgrade', *packages]],
            'downloads': [archive_spec(name, arch) for name in selected if name in ('godot', 'editor')],
            'root': str(ROOT), 'models_included': False, 'services_started': False,
            'notes': ['all includes Python/Pygame with OpenCV, Ubuntu Node/npm, C++/CMake, Godot and private display tools.',
                      'editor is a separate opt-in code-server download with its own bundled Node.',
                      'Unity and Unreal are user-installed optional engines; no license acceptance is automated.']}


def local_setup_argv(config, selected=None, *, plan=False):
    """Build a fixed operator command; callers validate their installation receipt.

    Passing source allows existing guests to install without a source deployment.
    GUI callers should obtain config from vm_workspace_cleanup._config first.
    """
    from .workspace_backend import local_operator_argv
    if config.get('executor_available') is not True:
        raise PermissionError('Set up and verify the local workspace before adding coding runtimes.')
    source = Path(__file__).read_text('utf8')
    command = ['/usr/bin/python3', '-I', '-u', '-c', source,
               '--components', ','.join(components(selected))]
    instance = config.get('_cleanup_install_instance')
    if instance:
        command.extend(['--instance', instance])
    if plan:
        command.append('--plan')
    return local_operator_argv(config, command)


def verify_download(path, expected):
    with Path(path).open('rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    if actual != expected:
        raise ValueError('Runtime archive checksum mismatch; nothing was extracted.')


def download(spec, destination):
    request = urllib.request.Request(spec['url'], headers={'User-Agent': 'Pandora-runtime-setup/1'})
    with urllib.request.urlopen(request, timeout=90) as source, Path(destination).open('wb') as target:
        size = 0
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > spec['max_bytes']:
                raise ValueError('Runtime archive exceeds the reviewed download limit.')
            target.write(chunk)
    verify_download(destination, spec['sha256'])


def extract_godot(archive, destination, spec):
    """Extract just the reviewed executable, never archive-authored paths."""
    verify_download(archive, spec['sha256'])
    member = spec['name'].removesuffix('.zip')
    with zipfile.ZipFile(archive) as package:
        info = package.getinfo(member)
        if info.is_dir() or info.file_size > 400_000_000:
            raise ValueError('Invalid Godot executable in archive.')
        with package.open(info) as source, Path(destination).open('wb') as target:
            shutil.copyfileobj(source, target)
    Path(destination).chmod(0o755)


def extract_editor(archive, destination, spec):
    verify_download(archive, spec['sha256'])
    prefix = spec['name'].removesuffix('.tar.gz')
    with tarfile.open(archive, 'r:gz') as package:
        members = package.getmembers()
        if sum(item.size for item in members) > 2_000_000_000:
            raise ValueError('Editor archive exceeds the extraction limit.')
        for item in members:
            if item.name != prefix and not item.name.startswith(prefix + '/'):
                raise ValueError('Editor archive contains an unexpected root.')
        # Ubuntu 24.04 Python 3.12 data filter rejects path/link escapes and devices.
        package.extractall(destination, members=members, filter='data')
    executable = Path(destination) / prefix / 'bin/code-server'
    if not executable.is_file():
        raise ValueError('Editor archive is missing its executable.')
    return executable.parent.parent


def run(command, *, capture=False):
    print('Runtime setup: ' + ' '.join(map(str, command[:5])), flush=True)
    env = dict(os.environ, DEBIAN_FRONTEND='noninteractive', NEEDRESTART_MODE='l',
               PYTHONDONTWRITEBYTECODE='1')
    result = subprocess.run(list(map(str, command)), check=True, env=env,
                            capture_output=capture, text=True, timeout=1800)
    return (result.stdout or '').strip() if capture else ''


def _safe_root(path):
    path = Path(path)
    for item in (path, *path.parents):
        if item.is_symlink():
            raise ValueError('Runtime installation paths must not contain symbolic links.')
    path.mkdir(parents=True, exist_ok=True)
    path.chmod(0o755)


def install_archive(kind, arch):
    spec = archive_spec(kind, arch)
    target = ROOT / kind
    _safe_root(target)
    marker = target / 'archive.sha256'
    executable = target / ('godot' if kind == 'godot' else 'bin/code-server')
    if marker.is_file() and marker.read_text().strip() == spec['sha256'] and executable.is_file():
        return run([executable, '--version'], capture=True)
    with tempfile.TemporaryDirectory(prefix='pandora-runtime-') as temporary:
        temporary = Path(temporary)
        archive = temporary / spec['name']
        download(spec, archive)
        if kind == 'godot':
            staged = temporary / 'godot'
            extract_godot(archive, staged, spec)
            version = run([staged, '--headless', '--version'], capture=True)
            # Same filesystem atomic replace leaves a working previous binary on failure.
            pending = target / '.godot-installing'
            if pending.is_symlink() or executable.is_symlink():
                raise ValueError('Godot target must not be a symbolic link.')
            shutil.copyfile(staged, pending)
            pending.chmod(0o755)
            pending.replace(executable)
        else:
            staged = extract_editor(archive, temporary, spec)
            version = run([staged / 'bin/code-server', '--version'], capture=True)
            # Never replace an existing different editor build silently.
            if any(target.iterdir()):
                raise ValueError('Editor directory is incomplete or differs from the pin; move it aside before repair.')
            shutil.copytree(staged, target, dirs_exist_ok=True, symlinks=True)
        marker.write_text(spec['sha256'] + '\n', encoding='utf8')
    return version


def validate_guest(instance=''):
    if sys.platform != 'linux' or os.geteuid() != 0:
        raise PermissionError('Run setup as the operator inside the owned Ubuntu workspace guest.')
    release = platform.freedesktop_os_release()
    if release.get('ID') != 'ubuntu' or release.get('VERSION_ID') != '24.04':
        raise ValueError('This runtime setup targets Ubuntu 24.04 only.')
    marker = Path('/var/lib/pandora-install/instance')
    if marker.is_symlink() or not marker.is_file() or (instance and marker.read_text().strip() != instance):
        raise PermissionError('Workspace installation identity does not match runtime setup.')
    architecture()


def install(selected=None, instance=''):
    validate_guest(instance)
    plan = install_plan(selected)
    import fcntl
    with open('/run/pandora-project-runtime-setup.lock', 'a+b') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('Another coding runtime setup is already running.') from None
        _safe_root(ROOT)
        ready = ROOT / 'ready.json'
        previous = json.loads(ready.read_text('utf8')) if ready.is_file() else {}
        # Never retain a success receipt for a component being repaired.
        verified = {k: v for k, v in previous.get('verified', {}).items() if k not in plan['components']}
        receipt = dict(plan, verified=verified, complete=False)
        ready.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf8')
        for command in plan['apt_commands']:
            run(command)
        for name in plan['components']:
            if name == 'python':
                runtime = ROOT / 'python'
                _safe_root(runtime)
                if not (runtime / 'bin/python').is_file():
                    run(['/usr/bin/python3', '-m', 'venv', '--system-site-packages', runtime])
                verified[name] = run([runtime / 'bin/python', '-I', '-c',
                    'import pygame, cv2; print(pygame.version.ver, "OpenCV", cv2.__version__)'], capture=True)
            elif name in ('godot', 'editor'):
                verified[name] = install_archive(name, plan['architecture'])
            elif name == 'web':
                verified[name] = {'node': run(['/usr/bin/node', '--version'], capture=True),
                                  'npm': run(['/usr/bin/npm', '--version'], capture=True)}
            elif name == 'cpp':
                verified[name] = {'cmake': run(['/usr/bin/cmake', '--version'], capture=True),
                                  'compiler': run(['/usr/bin/g++', '--version'], capture=True)}
            else:
                required = ('Xvfb', 'x11vnc', 'websockify', 'pactl', 'parec', 'ffmpeg')
                if any(not shutil.which(tool) for tool in required) or not Path('/usr/share/novnc/vnc.html').is_file():
                    raise RuntimeError('Private display tools failed availability checks.')
                verified[name] = list(required)
        receipt.update(verified=verified, complete=True, installed_at=datetime.now(timezone.utc).isoformat(),
                       evidence='Dependency versions/imports checked; interactive runtime tests are separate.')
        ready.write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf8')
        packages = run(['/usr/bin/dpkg-query', '-W', '-f=${Package}\t${Version}\n'], capture=True)
        (ROOT / 'packages.tsv').write_text(packages + '\n', encoding='utf8')
        print(json.dumps(receipt, indent=2), flush=True)
        return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--components', default='all', help='Comma-separated all,python,web,cpp,godot,display,editor. all excludes editor.')
    parser.add_argument('--plan', action='store_true', help='Print downloads and package commands without executing anything.')
    parser.add_argument('--arch', help='Plan only: x86_64 or aarch64.')
    parser.add_argument('--instance', default='', help='Expected owned guest installation UUID.')
    parser.add_argument('--local', action='store_true', help='Use the selected local WSL2/Lima workspace from the Pandora host.')
    args = parser.parse_args(argv)
    selected = components(args.components)
    if args.local:
        if not args.plan:
            from .sandbox_runtime_sync import ensure_local_runtime
            ensure_local_runtime()
        from .vm_workspace_cleanup import _config
        command = local_setup_argv(_config(None), selected, plan=args.plan)
        return subprocess.run(command, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).returncode
    if args.plan:
        print(json.dumps(install_plan(selected, args.arch), indent=2))
    else:
        if args.arch:
            parser.error('--arch is only valid with --plan; actual setup uses the guest architecture.')
        install(selected, args.instance)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print('Coding runtime setup failed: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
