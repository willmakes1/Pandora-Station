"""Operator-owned binary workspace snapshots; never exposed as an agent tool.

Fixed guest roots only. Requires a mounted, idle owned workspace and preserves
both binary data and executor source/receipts. Installed runtimes are inventory,
not bundled model/software copies. No guest code from the archive is executed.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import tarfile
import tempfile


GUEST_SNAPSHOT = r'''
import fcntl, json, os, pathlib, stat, subprocess, sys, tarfile
mount_lock = open('/run/pandora-workspace-mount.lock', 'a+b')
fcntl.flock(mount_lock, fcntl.LOCK_EX)
data = pathlib.Path('/srv/mini-harley-data')
if not os.path.ismount(data):
 image = pathlib.Path('/var/lib/pandora-data.ext4')
 if not image.is_file() or image.is_symlink() or not data.is_dir() or data.is_symlink():
  raise RuntimeError('The installed workspace data volume is unavailable.')
 subprocess.run(['/usr/bin/mount','-o','loop,nodev,nosuid,noexec',str(image),str(data)],check=True,stdout=subprocess.DEVNULL)
fcntl.flock(mount_lock, fcntl.LOCK_UN)
mount_lock.close()
lock = open('/run/pandora-workspace-runtime.lock', 'a+b')
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
state = pathlib.Path('/var/lib/mini-harley')
if not os.path.ismount(data) or data.is_symlink() or not state.is_dir() or state.is_symlink():
 raise RuntimeError('The workspace data volume must be mounted before backup; no underlying directory is exported.')
for proc in pathlib.Path('/proc').iterdir():
 if not proc.name.isdecimal() or int(proc.name) == os.getpid(): continue
 try: args = (proc/'cmdline').read_bytes().split(b'\0')
 except OSError: continue
 if any(arg.startswith(b'/opt/mini-harley/') and arg.endswith((b'.py',b'.sh')) for arg in args):
  raise RuntimeError('A sandbox operation is still running. Close work before backup.')
rows=[]
def unreadable(error):
 raise error
for prefix, root in [('data',data),('state',state)]:
 for base, dirs, files in os.walk(root,followlinks=False,onerror=unreadable):
  if pathlib.Path(base)==data: dirs[:]=[x for x in dirs if x!='lost+found']
  for name in dirs+files:
   path=pathlib.Path(base)/name
   info=path.lstat()
   if stat.S_ISLNK(info.st_mode) or not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
    raise RuntimeError('Unsupported linked or special workspace file: '+str(path))
   if stat.S_ISREG(info.st_mode):
    rows.append((prefix+'/'+path.relative_to(root).as_posix(),path,info))
header={'format':'pandora-workspace-snapshot','version':1,'files':len(rows),'bytes':sum(r[2].st_size for r in rows),
 'software':{'blender':pathlib.Path('/usr/bin/blender').exists(),'cad':pathlib.Path('/opt/mini-harley-cad').exists(),
 'documents':pathlib.Path('/opt/pandora-documents').exists(),'slicer':pathlib.Path('/opt/pandora-slicer').exists()},
 'installed_software_included':False}
sys.stdout.buffer.write(json.dumps(header).encode()+b'\n');sys.stdout.buffer.flush()
with tarfile.open(fileobj=sys.stdout.buffer,mode='w|') as archive:
 for name,path,before in rows:
  archive.add(str(path),arcname=name,recursive=False)
  after=path.stat()
  if (before.st_ino,before.st_size,before.st_mtime_ns)!=(after.st_ino,after.st_size,after.st_mtime_ns):
   raise RuntimeError('A workspace file changed during backup.')
'''


def snapshot_command(config_path):
    """Never accept an arbitrary shell/SSH command from settings or a model."""
    from .vm_workspace_cleanup import _config
    from .workspace_backend import local_operator_argv
    config = _config(config_path)
    return local_operator_argv(config, ['/usr/bin/python3', '-I', '-c', GUEST_SNAPSHOT])


def extract_snapshot(stream, root, header, progress=None):
    """Validate every streamed member before writing; no tar extractall."""
    from .agent_archive import _path
    progress = progress or (lambda message: None)
    if (header.get('format') != 'pandora-workspace-snapshot' or header.get('version') != 1
            or type(header.get('bytes')) is not int or not 0 <= header['bytes'] <= 1024**4
            or type(header.get('files')) is not int or not 0 <= header['files'] <= 200_000):
        raise ValueError('Invalid workspace snapshot inventory.')
    root = Path(root).resolve()
    if shutil.disk_usage(root).free < header['bytes'] + 256 * 1024**2:
        raise OSError('Not enough temporary disk space to capture the sandbox safely.')
    seen, total, count = set(), 0, 0
    with tarfile.open(fileobj=stream, mode='r|') as archive:
        for member in archive:
            relative = _path(member.name)
            if relative.parts[0] not in {'data', 'state'} or not member.isfile():
                raise ValueError('Snapshot contains an unsupported path or linked file.')
            key = member.name.casefold()
            if key in seen: raise ValueError('Snapshot contains duplicate or case-colliding paths.')
            seen.add(key); total += member.size; count += 1
            if member.size < 0 or total > header['bytes'] or count > header['files']:
                raise ValueError('Snapshot exceeds its declared inventory.')
            target = root.joinpath(*relative.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            source = archive.extractfile(member)
            with target.open('xb') as output:
                shutil.copyfileobj(source, output, length=1024**2)
            if target.stat().st_size != member.size: raise ValueError('Incomplete snapshot file.')
            if count % 20 == 0: progress(f'Sandbox: {count}/{header["files"]} files copied')
    if count != header['files'] or total != header['bytes']:
        raise ValueError('Workspace snapshot ended before the inventory was complete.')


@contextmanager
def snapshot_workspace(config_path, *, progress=None):
    progress = progress or (lambda message: None)
    progress('Capturing the mounted sandbox and saved source files…')
    argv = snapshot_command(config_path)
    with tempfile.TemporaryDirectory(prefix='pandora-workspace-backup-') as folder:
        # Fixed helper errors are small; stderr is a file so a child cannot block
        # a long binary stream on an unread stderr pipe.
        with tempfile.TemporaryFile() as errors, subprocess.Popen(argv, stdout=subprocess.PIPE,
                stderr=errors, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)) as process:
            try:
                line = process.stdout.readline(65537)
                if len(line) > 65536: raise ValueError('Invalid snapshot header size.')
                if not line:
                    process.wait(); errors.seek(0)
                    raise RuntimeError(errors.read(4096).decode('utf8', 'replace') or 'No sandbox snapshot returned.')
                header = json.loads(line)
                extract_snapshot(process.stdout, folder, header, progress)
                # Consume tar padding before waiting for the writer to exit.
                while process.stdout.read(1024**2): pass
                if process.wait():
                    errors.seek(0)
                    raise RuntimeError('Sandbox snapshot failed: ' + errors.read(4096).decode('utf8', 'replace'))
            finally:
                if process.poll() is None: process.kill(); process.wait()
        yield {**header, 'root': Path(folder).resolve()}
