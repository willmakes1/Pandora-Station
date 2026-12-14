"""Explicit software/boundary check on a fresh GitHub-hosted Ubuntu ARM runner.

Uses the public Lima guest payload and installer directly on disposable Linux.
This is NOT a macOS, Apple Virtualization Framework or Lima end-to-end test.
No models, user profiles, imported backups or agent tasks are loaded.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import subprocess
import sys
import tarfile
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
DISK_GIB = 4
INSTALL_ROOT = Path('/var/lib/pandora-install')
FRESH_PATHS = (
    INSTALL_ROOT, Path('/var/lib/pandora-data.ext4'), Path('/var/lib/mini-harley'),
    Path('/opt/mini-harley'), Path('/opt/mini-harley-cad'),
    Path('/opt/pandora-documents'), Path('/opt/pandora-slicer'),
    Path('/srv/mini-harley-data'),
)
CAPABILITIES = ('execution_available', 'blender_available', 'cad_available',
                'slicer_available', 'documents_available')
EXPECTED_CHECKS = ('python_boundary.py', 'blender_smoke.py', 'cad_smoke.py')


def service_user_exists():
    import pwd
    try:
        pwd.getpwnam('miniharley')
    except KeyError:
        return False
    return True


def require_disposable_runner(root, approve_software):
    """Fail before sudo, downloads or writes outside the requested report."""
    if not approve_software:
        raise ValueError('Explicit --approve-software is required; no installation was attempted.')
    if sys.platform != 'linux' or platform.machine().lower() != 'aarch64':
        raise ValueError('This check requires native Linux aarch64, not a simulated platform.')
    expected = {'GITHUB_ACTIONS': 'true', 'RUNNER_OS': 'Linux',
                'RUNNER_ARCH': 'ARM64', 'RUNNER_ENVIRONMENT': 'github-hosted'}
    if any(os.environ.get(key) != value for key, value in expected.items()):
        raise ValueError('Only a disposable GitHub-hosted Linux ARM64 runner is supported.')
    release = platform.freedesktop_os_release()
    if release.get('ID') != 'ubuntu' or release.get('VERSION_ID') != '24.04':
        raise ValueError('The public guest installer requires Ubuntu 24.04.')
    workspace = os.environ.get('GITHUB_WORKSPACE')
    if not workspace or Path(workspace).resolve() != root.resolve():
        raise ValueError('Run this check from the fresh GitHub checkout.')
    if (root / 'user_data').exists() or (root / 'user_data').is_symlink():
        raise ValueError('The checkout contains agent data; no installation was attempted.')
    if any(path.exists() or path.is_symlink() for path in FRESH_PATHS) or service_user_exists():
        raise ValueError('An existing sandbox, installation marker or service user was found; nothing was adopted.')
    if shutil.disk_usage('/').free < 8 * 1024**3:
        raise ValueError('At least 8 GiB free space is required for the disposable software check.')


def validate_payload(payload):
    """Reject links, duplicates or unexpected paths before privileged extraction."""
    names, size = set(), 0
    with tarfile.open(fileobj=io.BytesIO(payload), mode='r:gz') as archive:
        for item in archive:
            path = PurePosixPath(item.name)
            allowed = (len(path.parts) == 2 and path.parts[0] in {'pandora', 'workspace'}
                       and path.suffix in {'.py', '.md', '.sh'}) or item.name == 'assets/harley.glb'
            if (not item.isfile() or path.is_absolute() or '..' in path.parts or '\\' in item.name
                    or item.name != path.as_posix()
                    or not allowed or item.name in names or item.pax_headers
                    or path.name.startswith(('.', 'private_', '_private'))):
                raise ValueError('The public source payload contains an unsafe or unexpected entry.')
            names.add(item.name)
            size += item.size
            if len(names) > 2048 or size > 512 * 1024**2:
                raise ValueError('The public source payload exceeds its fixed installation bounds.')
    if not {'workspace/provision.sh', 'workspace/install_smoke.py',
            'pandora/mini_task_executor.py', 'pandora/install_document_runtime.sh'} <= names:
        raise ValueError('The public guest payload is incomplete.')
    return {'files': len(names), 'uncompressed_bytes': size,
            'sha256': hashlib.sha256(payload).hexdigest()}


def run_fixed(command, *, timeout=60, payload=None, capture=False, check=True):
    """Bound the privileged process group, including installer subprocesses."""
    result = subprocess.run(
        ['sudo', '-n', '--', '/usr/bin/timeout', '--signal=TERM', '--kill-after=30s',
         str(timeout) + 's', *command], input=payload,
        stdout=subprocess.PIPE if capture else None, timeout=timeout + 60, check=False)
    if check and result.returncode:
        # Do not embed provider output, config contents or generated auth tokens.
        raise RuntimeError('Fixed installation/check command failed with exit code ' + str(result.returncode) + '.')
    return result


# Fixed operator inspection only. Never print the generated node tokens/config.
READ_EVIDENCE = r'''
import json, os, pathlib, platform, subprocess, sys
assert os.getuid() != 0
root = pathlib.Path('/var/lib/pandora-install')
assert (root/'instance').read_text().strip() == sys.argv[1], 'Installation identity mismatch'
assert pathlib.Path('/var/lib/pandora-data.ext4').stat().st_size == 4*1024**3
assert os.path.ismount('/srv/mini-harley-data'), 'Private data volume is not mounted'
label = subprocess.check_output(['findmnt','-n','-o','LABEL','--target','/srv/mini-harley-data'], text=True).strip()
assert label == 'pandora-data', 'Unexpected private data filesystem'
config = json.loads(pathlib.Path('/opt/mini-harley/config.json').read_text())
assert config['collaboration_enabled'] is False and config['model_id'] == 'local-workspace-no-inference'
sys.path.insert(0, '/opt/mini-harley')
from mini_harley_worker import MiniHarleyWorker
worker = MiniHarleyWorker(config)
try:
    status = worker.handle({'op':'status'})
finally:
    worker.close()
keys = ('execution_available','blender_available','cad_available','slicer_available','documents_available')
verification_path = root/'checks/verification.json'
verification = json.loads(verification_path.read_text()) if verification_path.exists() else {}
checks = verification.get('checks', [])
result = {'architecture':platform.machine(), 'instance_verified':True, 'data_volume_verified':True,
          'capabilities':{key:status.get(key) is True for key in keys},
          'installation_checks_passed':verification.get('passed') is True,
          'checks':[name for name in ('python_boundary.py','blender_smoke.py','cad_smoke.py') if name in checks],
          'versions':{'python':platform.python_version()}}
result['versions']['blender'] = subprocess.check_output(['/usr/bin/blender','--version'], text=True, timeout=30).splitlines()[0]
if status.get('cad_available'):
    # The canonical check already executed and exported real CAD inside the
    # sandbox. Read package metadata here without initializing libraries against
    # inherited host XDG/config locations from the privileged operator process.
    result['versions']['cadquery'] = subprocess.check_output(['/opt/mini-harley-cad/bin/python','-I','-c',
        'from importlib.metadata import version; print(version("cadquery"))'], text=True, timeout=30).strip()
docs = pathlib.Path('/opt/pandora-documents/ready.json')
if docs.exists():
    value = json.loads(docs.read_text())
    result['versions']['documents'] = {key:value[key] for key in ('packages','office') if key in value}
slicer = pathlib.Path('/opt/pandora-slicer/manifest.json')
if slicer.exists():
    value = json.loads(slicer.read_text())
    result['versions']['orca'] = {key:value[key] for key in ('version','commit','architecture') if key in value}
print(json.dumps(result))
'''


def check_evidence(value):
    if not isinstance(value, dict) or value.get('architecture') != 'aarch64':
        raise ValueError('Expected an actual aarch64 software-check receipt.')
    if value.get('instance_verified') is not True or value.get('data_volume_verified') is not True:
        raise ValueError('Installation identity or private data volume was not verified.')
    if value.get('installation_checks_passed') is not True:
        raise ValueError('The canonical installation boundary check did not pass.')
    if not set(EXPECTED_CHECKS) <= set(value.get('checks', [])):
        raise ValueError('Python boundary, Blender save or CAD export checks are missing.')
    if any(value.get('capabilities', {}).get(key) is not True for key in CAPABILITIES):
        raise ValueError('One or more required ARM sandbox software capabilities are unavailable.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--approve-software', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        require_disposable_runner(ROOT, args.approve_software)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    sys.path.insert(0, str(ROOT))
    from distribution.installer.setup_workspace_macos import public_payload
    started, stage = time.monotonic(), 'payload'
    instance = str(uuid.uuid4())
    report = {'passed': False, 'coverage': 'Linux ARM sandbox software and unprivileged boundary only',
              'macos_lima_end_to_end': False, 'architecture': platform.machine(), 'disk_gib': DISK_GIB,
              'model_downloads': False, 'inference_calls': 0, 'errors': [], 'capabilities': {}}
    try:
        payload = public_payload(ROOT)
        report['source_payload'] = validate_payload(payload)
        stage = 'fresh_installation'
        # Atomic mkdir refuses a concurrent/stale installation; no reuse/repair.
        run_fixed(['/usr/bin/mkdir', '-m', '0755', str(INSTALL_ROOT)])
        run_fixed(['/usr/bin/mkdir', '-m', '0755', str(INSTALL_ROOT / 'source')])
        run_fixed(['/usr/bin/tar', '--no-same-owner', '--no-same-permissions', '-xzf', '-',
                   '-C', str(INSTALL_ROOT / 'source')], payload=payload)
        stage = 'software_provisioning'
        run_fixed(['/bin/bash', str(INSTALL_ROOT / 'source/workspace/provision.sh'),
                   str(DISK_GIB), instance, 'lima'], timeout=1800)
        stage = 'installation_checks'
        check = run_fixed(['/bin/sh', '/opt/mini-harley/local_workspace_entry.sh', '--install-check'],
                          timeout=600, check=False)
        stage = 'capability_receipt'
        evidence = run_fixed(['/usr/sbin/runuser', '-u', 'miniharley', '--', '/usr/bin/python3', '-I',
                              '-c', READ_EVIDENCE, instance], timeout=120, capture=True)
        value = json.loads(evidence.stdout)
        # Evidence is generated by the fixed operator code, never a model.
        report.update(value)
        check_evidence(value)
        if check.returncode:
            raise RuntimeError('The canonical installation check exited with code ' + str(check.returncode) + '.')
        report['passed'] = True
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        report['errors'].append({'stage': stage, 'type': type(exc).__name__, 'message': str(exc)[:400]})
    finally:
        report['elapsed_seconds'] = round(time.monotonic() - started, 2)
        report['cleanup'] = 'Dedicated installation retained only until the disposable hosted runner is destroyed.'
        report['scope_limits'] = ['No macOS/VZ/Lima lifecycle or host integration tested.',
                                  'Orca availability/version checked; no G-code or physical print quality verified.',
                                  'Document dependencies imported; no document layout or conversion quality verified.']
        output = args.output.resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + '\n', encoding='utf8')
    print(json.dumps(report), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
