"""Operator installer for an owned Lima VM. No model downloads or host execution.

Uses Lima's native Ubuntu image and plain mode (no shared host directories,
agent forwarding, containerd, or automatic port forwards). Agent code keeps
the same unprivileged offline bubblewrap/seccomp boundary as the Windows VM.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import uuid
try:
    from profile_paths import resolve_paths, verify_workspace_owner, record_workspace_ready
except ModuleNotFoundError:
    from distribution.installer.profile_paths import resolve_paths, verify_workspace_owner, record_workspace_ready


ENTRY = '/opt/mini-harley/local_workspace_entry.sh'


def atomic_json(path, value):
    for item in (path, *path.parents):
        if item.is_symlink():
            raise ValueError('Workspace setup paths cannot contain symbolic links.')
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n', encoding='utf8')
    temporary.replace(path)


def find_executable(name):
    found = shutil.which(name)
    if found:
        return found
    for prefix in ('/opt/homebrew/bin', '/usr/local/bin'):
        candidate = Path(prefix) / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def shell_argv(limactl, name, command, *, start=False):
    args = [str(limactl), 'shell', '--tty=false', '--workdir=/']
    if start:
        args.append('--start')
    return [*args, name, '--', 'sudo', '-n', '--', *command]


def create_argv(limactl, name, disk_gib, cpus, memory_gib):
    # The artifact filesystem is sparse, but its full logical capacity plus
    # OS/tool overhead must fit within the sparse VM root disk.
    return [str(limactl), 'create', '--tty=false', '--name=' + name,
            '--vm-type=vz', '--arch=default', '--plain', '--mount-none',
            '--disk=' + str(disk_gib + 16), '--memory=' + str(memory_gib),
            '--cpus=' + str(cpus), 'template:ubuntu-24.04']


def instance_names(listing):
    """Accept JSON Lines and array output, refusing an unreadable registry."""
    rows = (json.loads(listing) if listing.lstrip().startswith('[')
            else [json.loads(line) for line in listing.splitlines() if line.strip()])
    if any(not isinstance(row, dict) or not isinstance(row.get('name'), str)
           or not row['name'].strip() for row in rows):
        raise ValueError('Could not identify the existing Lima instances. No VM was changed.')
    return {row['name'] for row in rows}


def public_payload(root):
    """Copy fixed runtime sources only; never user_data, env, models or projects."""
    files = [(p, 'pandora/' + p.name) for p in (root / 'pandora').iterdir()
             if p.is_file() and p.suffix in {'.py', '.md', '.sh'} and not p.is_symlink()
             and not p.name.startswith(('.', 'private_', '_private'))]
    workspace = Path(__file__).parent / 'workspace'
    files.extend((workspace / name, 'workspace/' + name) for name in
                 ('provision.sh', 'local_workspace_entry.sh', 'install_smoke.py',
                  'install_slicer.py', 'create_avatar_source.py'))
    required = {'pandora/mini_task_executor.py', 'pandora/install_document_runtime.sh'}
    if not required.issubset({name for _, name in files}):
        raise ValueError('Workspace source package is incomplete; no VM was created.')
    avatar = root / 'assets/avatar/harley/harley.glb'
    if avatar.is_file() and not avatar.is_symlink():
        files.append((avatar, 'assets/harley.glb'))
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode='w:gz') as archive:
        for source, name in sorted(files, key=lambda row: row[1]):
            if source.is_symlink() or not source.is_file():
                raise ValueError('Missing or linked runtime source: ' + str(source))
            data = source.read_bytes()
            if source.suffix in {'.py', '.sh', '.md'}:
                data = data.replace(b'\r\n', b'\n')
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            archive.addfile(info, io.BytesIO(data))
    return output.getvalue()


def load_receipt(path, root, disk_gib, *, profile_id='legacy'):
    if not path.exists():
        instance = str(uuid.uuid4())
        return {'schema': 1, 'backend': 'lima', 'state': 'preparing',
                'install_root': str(root), 'profile_id': profile_id, 'instance_id': instance,
                'distro': 'pandora-' + instance[:8], 'work_disk_gib': disk_gib,
                'vm_disk_gib': disk_gib + 16}
    receipt = json.loads(path.read_text('utf8'))
    if receipt.get('profile_id', 'legacy') != profile_id:
        raise ValueError('Workspace receipt belongs to another agent profile.')
    if (receipt.get('backend') != 'lima' or receipt.get('state') not in {'preparing', 'verified'}
            or Path(receipt.get('install_root', '')).resolve() != root
            or not isinstance(receipt.get('instance_id'), str)
            or str(uuid.UUID(receipt['instance_id'])) != receipt['instance_id']
            or receipt.get('distro') != 'pandora-' + receipt['instance_id'][:8]):
        raise ValueError('Workspace receipt does not belong to this installation. No VM was changed.')
    if receipt.get('work_disk_gib') != disk_gib:
        raise ValueError('Repair cannot resize an existing workspace. Use its recorded --work-disk-gib value.')
    return receipt


def setup(root, *, disk_gib=32, cpus=2, memory_gib=4, project_runtimes=False, project_editor=False):
    if sys.platform != 'darwin':
        raise RuntimeError('This installer requires macOS.')
    if int(platform.mac_ver()[0].split('.')[0]) < 13:
        raise RuntimeError('The Lima workspace requires macOS 13 or later.')
    if platform.machine() not in {'arm64', 'x86_64'}:
        raise RuntimeError('Only native Apple Silicon and Intel Macs are supported.')
    root = Path(root).resolve()
    if not (root / 'pandora/mini_task_executor.py').is_file():
        raise ValueError('Choose the extracted Pandora Station source folder.')
    if not 1 <= disk_gib <= 372 or not 1 <= cpus <= 64 or not 2 <= memory_gib <= 128:
        raise ValueError('Invalid workspace disk, CPU or RAM allocation.')
    # Check all required source files before downloads, VM creation or repair.
    payload = public_payload(root)
    limactl = find_executable('limactl')
    if not limactl:
        brew = find_executable('brew')
        if not brew:
            raise RuntimeError('Install Homebrew, then run brew install lima and repeat workspace setup.')
        subprocess.run([brew, 'install', 'lima'], check=True)
        limactl = find_executable('limactl')
    if not limactl:
        raise RuntimeError('Lima installation did not provide limactl.')
    version = subprocess.check_output([limactl, '--version'], text=True)
    found = re.search(r'\b(\d+)\.(\d+)\.(\d+)', version)
    if not found or int(found.group(1)) < 2:
        raise RuntimeError('Lima 2.0 or later is required. Run brew upgrade lima.')
    paths = resolve_paths(root)
    data = Path(paths['data_root'])
    receipt_path = data / 'install/workspace.json'
    receipt = load_receipt(receipt_path, root, disk_gib, profile_id=paths['profile_id'])
    name = receipt['distro']
    verify_workspace_owner(root, paths, 'lima', name)
    config_path = data / 'local_vm/config.json'
    config = json.loads(config_path.read_text('utf8')) if config_path.exists() else {}
    if config and (config.get('backend') != 'lima' or config.get('distro') != name
                   or config.get('location') != 'this_pc'):
        raise ValueError('A different workspace is configured; no existing workspace was replaced.')
    rows = subprocess.check_output([limactl, 'list', '--json'], text=True)
    exists = name in instance_names(rows)
    if exists and not receipt_path.exists():
        raise ValueError('Refusing to adopt an existing VM without its installation receipt.')
    # Repair is fail-closed too; preserve the work/session but require new real
    # boundary checks before the application may use a modified guest runtime.
    if config:
        atomic_json(config_path, dict(config, executor_available=False))
    receipt['state'] = 'preparing'
    atomic_json(receipt_path, receipt)
    if not exists:
        subprocess.run(create_argv(limactl, name, disk_gib, cpus, memory_gib), check=True)
    subprocess.run([limactl, 'start', '--tty=false', name], check=True)
    def guest(*args, **kwargs):
        return subprocess.run(shell_argv(limactl, name, list(args)), check=True, **kwargs)
    # Check before any source transfer: even the control side has no host mount.
    guest('/usr/bin/python3', '-c',
        'import subprocess; m=subprocess.check_output(["findmnt","-rn","-o","FSTYPE"],text=True).splitlines(); '
        'assert not {"virtiofs","9p","fuse.sshfs"}&set(m), "Host directory sharing must be disabled"',
        capture_output=True)
    guest('/usr/bin/python3', '-c',
        'from pathlib import Path;import sys;'
        'p=Path("/var/lib/pandora-install/instance");'
        'assert (p.is_file() and p.read_text().strip()==sys.argv[1]) if p.exists() else '
        '(not Path("/opt/mini-harley/config.json").exists() and not Path("/var/lib/pandora-data.ext4").exists()),'
        '"Guest installation identity differs; no source was transferred"',
        receipt['instance_id'], capture_output=True)
    guest('/usr/bin/install', '-d', '-m', '0755', '/var/lib/pandora-install/source')
    guest('/usr/bin/tar', '-xzf', '-', '-C', '/var/lib/pandora-install/source', input=payload)
    guest('/bin/bash', '/var/lib/pandora-install/source/workspace/provision.sh',
          str(disk_gib), receipt['instance_id'], 'lima',
          'all,editor' if project_editor else 'all' if project_runtimes else '')
    guest('/bin/sh', ENTRY, '--install-check')
    result = guest('/usr/bin/cat', '/var/lib/pandora-install/checks/verification.json', capture_output=True)
    verification = json.loads(result.stdout)
    if verification.get('passed') is not True:
        raise RuntimeError('Workspace boundary checks failed; execution remains disabled.')
    avatar = subprocess.run(shell_argv(limactl, name,
        ['/usr/bin/test', '-f', '/var/lib/pandora-install/harley.blend']), check=False)
    # Public avatar source only, independently created by recipient Blender.
    if avatar.returncode == 0:
        result = guest('/usr/bin/cat', '/var/lib/pandora-install/harley.blend', capture_output=True)
        target = root / 'assets/avatar/harley/harley.blend'
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(result.stdout)
    config.update(backend='lima', location='this_pc', distro=name,
        executor_available=True, collaboration_enabled=False,
        task_session_id=config.get('task_session_id') or str(uuid.uuid4()),
        remote_argv=shell_argv(limactl, name, ['/bin/sh', ENTRY], start=True))
    atomic_json(config_path, config)
    receipt.update(state='verified', verification=verification,
                   verified_at=datetime.now(timezone.utc).isoformat())
    atomic_json(receipt_path, receipt)
    record_workspace_ready(root, paths, receipt['instance_id'])
    print(json.dumps({'state': 'verified', 'instance': name,
        'work_disk_gib': disk_gib, 'vm_disk_gib': disk_gib + 16,
        'capabilities': verification.get('capabilities', {}), 'model_downloads': False}, indent=2))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install-root', '--app-root', dest='root', type=Path, required=True)
    parser.add_argument('--work-disk-gib', '--disk-gib', dest='disk_gib', type=int, default=32)
    parser.add_argument('--cpus', type=int, default=2)
    parser.add_argument('--memory-gib', type=int, default=4)
    parser.add_argument('--project-runtimes', action='store_true', help='Include the optional coding/game runtime bundle.')
    parser.add_argument('--project-editor', action='store_true', help='Include coding runtimes and the optional code-server IDE.')
    parser.add_argument('--yes', action='store_true', help='Approve Lima, Ubuntu and tool downloads; no AI weights.')
    args = parser.parse_args(argv)
    if not args.yes:
        answer = input('Install a local Linux VM and Python/Blender/document tools (several GB; no models)? [y/N] ')
        if answer.strip().lower() not in {'y', 'yes'}:
            print('Workspace setup cancelled. Nothing was changed.')
            return 0
    setup(args.root, disk_gib=args.disk_gib, cpus=args.cpus, memory_gib=args.memory_gib,
          project_runtimes=args.project_runtimes, project_editor=args.project_editor)
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print('Workspace setup failed: ' + str(error), file=sys.stderr)
        raise SystemExit(1)
