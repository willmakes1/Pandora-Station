"""Refresh trusted local executor helpers before use, never project data or VM setup.

Only verified, operator-enabled local WSL2 and Lima workspaces are supported.
Remote transports retain their own installers. A busy old guest is left
running; no tool is dispatched through a known-stale contract after a sync error.
"""
from __future__ import annotations

import base64
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

FILES = ('limits_policy.py', 'mini_harley_worker.py', 'workspace_registry.py', 'contract_validation.py',
         'project_contract.py', 'project_preflight.py', 'project_runtime.py', 'project_runner.py', 'project_display.py', 'project_transport.py',
         'project_exercise.py', 'project_controller.py',
         'lesson_contract.py', 'fabrication_contract.py', 'slicer_backend.py',
         'mini_task_contract.py', 'mini_task_executor.py', 'mini_task_runner.py', 'harley_cv.py', 'workspace_edits.py',
         'blender_api_probe.py', 'cad_api_probe.py',
         'workspace_source.py', 'peer_work_protocol.py',
         'document_contract.py', 'document_guides.py', 'document_templates.py',
         'harley_documents.py', 'document_edits.py', 'document_publications.py',
         'document_spreadsheets.py', 'document_office.py', 'document_runner.py', 'connector_contract.py')
_LOCK = threading.Lock()
# One verified guest runtime per installation and controller process. Editing
# helpers on disk must not hot-swap the guest under already-loaded host code.
_READY = {}


class WorkspaceRuntimeBusy(RuntimeError):
    """A live workspace operation temporarily owns the runtime update lock."""

# This fixed operator program accepts only the named runtime modules and
# the existing fixed entry script. Nothing beneath /work, /data or /srv changes.
_GUEST_SYNC = r'''
import base64, fcntl, hashlib, json, os, pathlib, sys, tempfile, time
payload = json.load(sys.stdin)
instance = sys.argv[1] if len(sys.argv) > 1 else ''
if instance:
 marker = pathlib.Path('/var/lib/pandora-install/instance')
 if marker.is_symlink() or not marker.is_file() or marker.read_text().strip() != instance:
  raise RuntimeError('Workspace installation identity does not match the runtime update.')
base = pathlib.Path('/opt/mini-harley')
allowed = {'limits_policy.py','mini_harley_worker.py','workspace_registry.py','contract_validation.py',
 'project_contract.py','project_preflight.py','project_runtime.py','project_runner.py','project_display.py','project_transport.py',
 'project_exercise.py','project_controller.py',
 'lesson_contract.py','fabrication_contract.py','slicer_backend.py',
 'mini_task_contract.py','mini_task_executor.py','mini_task_runner.py','harley_cv.py','workspace_edits.py',
 'blender_api_probe.py','cad_api_probe.py',
 'workspace_source.py','peer_work_protocol.py','local_workspace_entry.sh',
 'document_contract.py','document_guides.py','document_templates.py',
 'harley_documents.py','document_edits.py','document_publications.py',
 'document_spreadsheets.py','document_office.py','document_runner.py','connector_contract.py'}
if not base.is_dir() or base.is_symlink() or set(payload) != allowed:
 raise RuntimeError('Local runtime bundle or installation is invalid.')
decoded = {}
for name, item in payload.items():
 content = base64.b64decode(item['content'], validate=True)
 if hashlib.sha256(content).hexdigest() != item['sha256']:
  raise RuntimeError('Runtime bundle checksum failed.')
 if name.endswith('.py'): compile(content, name, 'exec')
 path = base / name
 if path.is_symlink() or (path.exists() and not path.is_file()):
  raise RuntimeError('Runtime target is not a regular installed file.')
 decoded[name] = content
# A live streaming preview holds a shared lock. An identical bundle needs
# no exclusive upgrade and can safely join it without disturbing the viewer.
lock = open('/run/pandora-workspace-runtime.lock', 'a+b')
# Let a brief status poll finish. Never sleep with a lock held or retry a
# submitted operation. Long-lived readers still block an incompatible update.
for delay in (0, .1, .25, .5):
 if delay: time.sleep(delay)
 try:
  fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
  if all((base/name).is_file() and (base/name).read_bytes()==content for name,content in decoded.items()):
   print(json.dumps({'ok':True,'updated':False,'files':len(decoded)})); sys.exit(0)
  fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
  break
 except BlockingIOError:
  fcntl.flock(lock, fcntl.LOCK_UN)
else:
 print(json.dumps({'ok':False,'reason':'busy','stage':'lock'})); sys.exit(0)
def install(name, content):
 descriptor, temporary = tempfile.mkstemp(prefix='.pandora-runtime-', dir=base)
 try:
  with os.fdopen(descriptor, 'wb') as stream:
   stream.write(content); stream.flush(); os.fsync(stream.fileno())
  os.chmod(temporary, 0o755 if name.endswith('.sh') else 0o444)
  os.replace(temporary, base/name)
 finally:
  if os.path.exists(temporary): os.unlink(temporary)
changed = [name for name, content in decoded.items()
           if not (base/name).exists() or (base/name).read_bytes() != content]
if changed:
 # Install the lock-aware entry first. Already-running scripts keep their old
 # code; any new worker now waits for this exclusive update lock.
 if 'local_workspace_entry.sh' in changed:
  install('local_workspace_entry.sh', decoded['local_workspace_entry.sh'])
 for proc in pathlib.Path('/proc').iterdir():
  if not proc.name.isdecimal() or int(proc.name) == os.getpid(): continue
  try: args = (proc/'cmdline').read_bytes().split(b'\0')
  except OSError: continue
  # A detached supervisor already loaded its code. Its immutable namespace
  # binds the original runner inode, unaffected by the atomic replacements.
  if args[:5] == [b'/usr/bin/python3',b'-I',b'-B',b'/opt/mini-harley/project_runtime.py',b'--supervise']: continue
  if args[:2] == [b'/usr/bin/bwrap', b'--unshare-all'] and b'/opt/mini-harley/project_runner.py' in args: continue
  if any(arg.startswith(b'/opt/mini-harley/') and arg.endswith((b'.py', b'.sh')) for arg in args):
   print(json.dumps({'ok':False,'reason':'busy','stage':'worker'})); sys.exit(0)
 previous = {name: (base/name).read_bytes() if (base/name).exists() else None
             for name in changed if name != 'local_workspace_entry.sh'}
 try:
  for name in previous: install(name, decoded[name])
 except BaseException:
  for name, content in previous.items():
   if content is None: (base/name).unlink(missing_ok=True)
   else: install(name, content)
  raise
for name, content in decoded.items():
 if (base/name).read_bytes() != content: raise RuntimeError('Installed runtime verification failed.')
print(json.dumps({'ok':True,'updated':bool(changed),'files':len(decoded)}))
'''


def runtime_bundle(root=None):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    paths = [(name, root / 'pandora' / name) for name in FILES]
    paths.append(('local_workspace_entry.sh', root / 'scripts/local_workspace_entry.sh'))
    fingerprint = tuple((name, str(path), path.stat().st_mtime_ns, path.stat().st_size) for name, path in paths)
    return _bundle_from_files(fingerprint)


@lru_cache(maxsize=1)
def _bundle_from_files(fingerprint):
    bodies = {name: Path(path).read_bytes() for name, path, _, _ in fingerprint}
    bodies['local_workspace_entry.sh'] = bodies['local_workspace_entry.sh'].replace(b'\r\n', b'\n')
    entries = {name: {'content': base64.b64encode(body).decode('ascii'),
                      'sha256': hashlib.sha256(body).hexdigest()} for name, body in bodies.items()}
    digest = hashlib.sha256(json.dumps({name: row['sha256'] for name, row in entries.items()},
                                      sort_keys=True).encode()).hexdigest()
    return entries, digest


def ensure_local_runtime(config_path=None):
    from .workspace_backend import workspace_config_path, local_operator_argv
    path = Path(config_path) if config_path is not None else workspace_config_path()
    if not path.is_file():
        return {'status': 'not_applicable'}
    config = json.loads(path.read_text('utf8'))
    backend = config.get('backend')
    if (backend not in {'wsl2', 'lima'} or config.get('location') != 'this_pc'
            or config.get('executor_available') is not True):
        return {'status': 'not_applicable'}
    if (backend == 'wsl2' and os.name != 'nt') or (backend == 'lima' and sys.platform != 'darwin'):
        return {'status': 'not_applicable'}
    # Reuse the existing strict local-install ownership/receipt check. This
    # reads configuration only; no cleanup function is called.
    from .vm_workspace_cleanup import _config
    config = _config(path)
    argv = config.get('remote_argv')
    entry = ['/bin/sh', '/opt/mini-harley/local_workspace_entry.sh']
    expected = local_operator_argv(config, entry)
    executable_matches = (isinstance(argv, list) and bool(argv) and
        (str(argv[0]).casefold() in {str(expected[0]).casefold(), 'wsl.exe'} if backend == 'wsl2'
         else argv[0] == expected[0]))
    if not executable_matches or argv[1:] != expected[1:]:
        raise RuntimeError('Workspace runtime update requires the installed local entry transport; no task dispatched.')
    instance = config.get('_cleanup_install_instance', '')
    identity = (os.getpid(), str(path.resolve()), backend, config['distro'], instance)
    with _LOCK:
        if identity in _READY:
            return {'status': 'current', 'files': _READY[identity]}
        command = local_operator_argv(config, ['/usr/bin/python3', '-I', '-c', _GUEST_SYNC, instance])
        bundle, _ = runtime_bundle()
        result = subprocess.run(command, input=json.dumps(bundle).encode('utf8'),
            capture_output=True, timeout=120, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        if result.returncode:
            detail = result.stderr.decode('utf8', errors='replace').strip()[-1000:]
            raise RuntimeError('Workspace runtime update failed; no task dispatched. ' + detail)
        try:
            receipt = json.loads(result.stdout)
        except (ValueError, TypeError):
            raise RuntimeError('Workspace runtime update did not return a valid receipt; no task dispatched.') from None
        if receipt.get('ok') is not True:
            if receipt.get('reason') == 'busy':
                detail = {'lock': 'runtime lock', 'worker': 'active worker'}.get(receipt.get('stage'), 'busy')
                raise WorkspaceRuntimeBusy(
                    f'Local VM tools are waiting for an existing sandbox operation ({detail}). No task was dispatched.')
            raise RuntimeError('Workspace runtime update was not verified; no task dispatched.')
        _READY[identity] = len(bundle)
        return {'status': 'updated' if receipt.get('updated') else 'current', 'files': receipt.get('files')}
