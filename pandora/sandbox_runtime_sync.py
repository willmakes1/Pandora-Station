"""Refresh trusted local executor helpers before use, never project data or VM setup.

Only the verified, operator-enabled WSL workspace is supported here. Remote and
other platform transports retain their own installers. A busy old guest is left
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
import threading

FILES = ('limits_policy.py', 'mini_harley_worker.py', 'workspace_registry.py',
         'mini_task_contract.py', 'mini_task_executor.py', 'workspace_edits.py',
         'workspace_source.py', 'peer_work_protocol.py')
_LOCK = threading.Lock()
_READY = set()

# This fixed operator program accepts only the eight named runtime modules and
# the existing fixed entry script. Nothing beneath /work, /data or /srv changes.
_GUEST_SYNC = r'''
import base64, fcntl, hashlib, json, os, pathlib, sys, tempfile
payload = json.load(sys.stdin)
base = pathlib.Path('/opt/mini-harley')
allowed = {'limits_policy.py','mini_harley_worker.py','workspace_registry.py',
 'mini_task_contract.py','mini_task_executor.py','workspace_edits.py',
 'workspace_source.py','peer_work_protocol.py','local_workspace_entry.sh'}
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
lock = open('/run/pandora-workspace-runtime.lock', 'a+b')
try:
 fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
 print(json.dumps({'ok':False,'reason':'busy'})); sys.exit(0)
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
  if any(arg.startswith(b'/opt/mini-harley/') and arg.endswith((b'.py', b'.sh')) for arg in args):
   print(json.dumps({'ok':False,'reason':'busy'})); sys.exit(0)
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
    from .workspace_backend import workspace_config_path
    path = Path(config_path) if config_path is not None else workspace_config_path()
    if os.name != 'nt' or not path.is_file():
        return {'status': 'not_applicable'}
    config = json.loads(path.read_text('utf8'))
    if (config.get('backend') != 'wsl2' or config.get('location') != 'this_pc'
            or config.get('executor_available') is not True):
        return {'status': 'not_applicable'}
    # Reuse the existing strict local-install ownership/receipt check. This
    # reads configuration only; no cleanup function is called.
    from .vm_workspace_cleanup import _config
    config = _config(path)
    wsl = Path(os.environ['WINDIR']) / 'System32' / 'wsl.exe'
    argv = config.get('remote_argv')
    if (not isinstance(argv, list) or len(argv) != 8
            or str(argv[0]).casefold() not in {str(wsl).casefold(), 'wsl.exe'}
            or argv[1:] != ['-d', config['distro'], '-u', 'root', '--exec',
                            '/bin/sh', '/opt/mini-harley/local_workspace_entry.sh']):
        raise RuntimeError('Workspace runtime update requires the installed local entry transport; no task dispatched.')
    bundle, digest = runtime_bundle()
    identity = (str(path.resolve()), config['distro'], digest)
    with _LOCK:
        if identity in _READY:
            return {'status': 'current', 'files': len(bundle)}
        result = subprocess.run([str(wsl), '-d', config['distro'], '-u', 'root', '--exec',
            '/usr/bin/python3', '-c', _GUEST_SYNC], input=json.dumps(bundle).encode('utf8'),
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
                raise RuntimeError('Workspace runtime update is waiting for an existing sandbox operation to finish. Retry after it completes; no task was dispatched.')
            raise RuntimeError('Workspace runtime update was not verified; no task dispatched.')
        _READY.add(identity)
        return {'status': 'updated' if receipt.get('updated') else 'current', 'files': receipt.get('files')}
