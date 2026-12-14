"""Fixed operator program for restoring data into a newly owned, idle guest.

No archive code is executed. Host setup supplies the new installation identity;
all files are checked and staged before existing installer state is replaced.
"""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import re
import shutil
import stat
import tarfile
import uuid


def relative(name):
    if not isinstance(name, str) or not name or '\\' in name or ':' in name or any(ord(c) < 32 for c in name):
        raise ValueError('Invalid restore path.')
    p = PurePosixPath(name)
    if p.is_absolute() or p.as_posix() != name or len(p.parts) < 2 or p.parts[0] not in {'data', 'state'} or '..' in p.parts:
        raise ValueError('Restore path leaves its data/state root.')
    return p


def inventory(rows):
    if not isinstance(rows, list) or len(rows) > 200000:
        raise ValueError('Invalid restore inventory.')
    result, seen = {}, set()
    for row in rows:
        if not isinstance(row, dict): raise ValueError('Invalid restore file.')
        p = relative(row.get('path'))
        if (p.as_posix().casefold() in seen or type(row.get('bytes')) is not int
                or row['bytes'] < 0 or not isinstance(row.get('sha256'), str)
                or not re.fullmatch(r'[a-f0-9]{64}', row['sha256'])):
            raise ValueError('Invalid or duplicate restore file.')
        seen.add(p.as_posix().casefold()); result[p.as_posix()] = row
    if sum(r['bytes'] for r in result.values()) > 1024**4:
        raise ValueError('Restore inventory exceeds supported size.')
    return result


def unpack_verified(stream, rows, stage, owner=None):
    """Stream a strict file inventory; never trust tar ownership or extractall."""
    expected = inventory(rows); seen = set(); stage = Path(stage)
    with tarfile.open(fileobj=stream, mode='r|') as archive:
        for item in archive:
            p = relative(item.name); name = p.as_posix()
            row = expected.get(name)
            if name in seen or row is None or not item.isfile() or item.size != row['bytes']:
                raise ValueError('Unexpected, linked or incomplete restore member.')
            path = stage.joinpath(*p.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            for parent in (path, *path.parents):
                if parent == stage.parent: break
                if parent.is_symlink(): raise ValueError('Linked restore destination.')
            digest = hashlib.sha256(); size = 0
            with archive.extractfile(item) as source, path.open('xb') as out:
                while chunk := source.read(1024**2):
                    size += len(chunk)
                    if size > row['bytes']: raise ValueError('Restore file exceeds inventory.')
                    out.write(chunk); digest.update(chunk)
                out.flush(); os.fsync(out.fileno())
            if size != row['bytes'] or digest.hexdigest() != row['sha256']:
                raise ValueError('Restore checksum mismatch: ' + name)
            os.chmod(path, 0o600)
            if owner is not None: os.chown(path, *owner)
            seen.add(name)
    if seen != set(expected): raise ValueError('Restore stream ended before all files arrived.')
    for base, dirs, _ in os.walk(stage):
        os.chmod(base, 0o700)
        if owner is not None: os.chown(base, *owner)
    return {'files': len(seen), 'bytes': sum(r['bytes'] for r in expected.values())}


def _safe_tree(root):
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            p = Path(base) / name; mode = p.lstat().st_mode
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)) or p.is_symlink():
                raise ValueError('Linked or special file in new workspace.')


def main():
    import fcntl
    import pwd
    import subprocess
    import sys
    line = sys.stdin.buffer.readline(64 * 1024**2 + 1)
    if len(line) > 64 * 1024**2: raise ValueError('Oversized restore request.')
    request = json.loads(line)
    instance = request['instance_id']
    if not isinstance(instance, str) or str(uuid.UUID(instance)) != instance:
        raise ValueError('Invalid installation identity.')
    marker = Path('/var/lib/pandora-install/instance')
    if marker.is_symlink() or marker.read_text().strip() != instance:
        raise ValueError('Restore cannot adopt another workspace.')
    rows = inventory(request['files'])
    digest = hashlib.sha256(json.dumps(list(rows.values()), sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if digest != request['inventory_sha256']: raise ValueError('Restore inventory checksum mismatch.')
    lock = open('/run/pandora-workspace-runtime.lock', 'a+b')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    for proc in Path('/proc').iterdir():
        if not proc.name.isdecimal() or int(proc.name) == os.getpid(): continue
        try: args = (proc / 'cmdline').read_bytes().split(b'\0')
        except OSError: continue
        if any(a.startswith(b'/opt/mini-harley/') and a.endswith((b'.py', b'.sh')) for a in args):
            raise RuntimeError('A sandbox operation is running; restore did not change it.')
    data, state = Path('/srv/mini-harley-data'), Path('/var/lib/mini-harley')
    if data.is_symlink() or state.is_symlink(): raise ValueError('Invalid workspace roots.')
    mount_lock = open('/run/pandora-workspace-mount.lock', 'a+b')
    fcntl.flock(mount_lock, fcntl.LOCK_EX)
    if not os.path.ismount(data):
        subprocess.run(['/bin/mount', '-o', 'loop,nodev,nosuid,noexec', '/var/lib/pandora-data.ext4', str(data)], check=True)
    if not os.path.ismount(data): raise RuntimeError('Workspace volume is not mounted.')
    receipt_path = marker.parent / 'profile-restore.json'
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if previous.get('instance_id') != instance or previous.get('inventory_sha256') != digest:
            raise ValueError('This workspace already contains another restore.')
        # Consume the stream so a retrying host can finish its pipe safely.
        while sys.stdin.buffer.read(1024**2): pass
        print(json.dumps(previous)); return
    needed = sum(r['bytes'] for r in rows.values())
    if shutil.disk_usage(data).free < needed + 256 * 1024**2:
        raise OSError('The new workspace volume is too small for this backup.')
    state_bytes = sum(r['bytes'] for name, r in rows.items() if name.startswith('state/'))
    if shutil.disk_usage(state.parent).free < state_bytes + 256 * 1024**2:
        raise OSError('The new VM system disk is too small for its saved executor state.')
    # Stage everything on the volume; state publication copies to its own FS.
    stage = data / ('.pandora-restore-' + instance)
    before = data / ('.pandora-before-' + instance)
    state_stage = state.with_name('.pandora-state-' + instance)
    state_before = state.with_name('.pandora-before-' + instance)
    for p in (stage, before, state_stage, state_before):
        if p.exists() or p.is_symlink():
            raise RuntimeError('A previous incomplete restore needs review; existing files were preserved.')
    stage.mkdir(mode=0o700)
    published, moved, state_swapped = [], [], False
    owner_info = pwd.getpwnam('miniharley'); owner = (owner_info.pw_uid, owner_info.pw_gid)
    try:
        summary = unpack_verified(sys.stdin.buffer, list(rows.values()), stage, owner)
        (stage / 'data').mkdir(exist_ok=True); (stage / 'state').mkdir(exist_ok=True)
        _safe_tree(data); _safe_tree(state)
        shutil.copytree(stage / 'state', state_stage)
        for base, dirs, files in os.walk(state_stage):
            os.chown(base, *owner)
            for name in files: os.chown(Path(base) / name, *owner)
        before.mkdir(mode=0o700)
        for p in list(data.iterdir()):
            if p in {stage, before} or p.name == 'lost+found': continue
            p.rename(before / p.name); moved.append(p.name)
        for p in list((stage / 'data').iterdir()):
            p.rename(data / p.name); published.append(p.name)
        state.rename(state_before); state_stage.rename(state); state_swapped = True
        receipt = dict(ok=True, instance_id=instance, inventory_sha256=digest, **summary)
        temp = receipt_path.with_suffix('.tmp')
        with temp.open('x') as out:
            json.dump(receipt, out); out.flush(); os.fsync(out.fileno())
        temp.replace(receipt_path)
    except BaseException:
        if state_swapped:
            state.rename(state_stage); state_before.rename(state)
        elif state_before.exists() and not state.exists(): state_before.rename(state)
        for name in reversed(published): (data / name).rename(stage / 'data' / name)
        for name in reversed(moved): (before / name).rename(data / name)
        for p in (stage, state_stage, before):
            if p.exists():
                if p.is_symlink() or instance not in p.name: raise ValueError('Unsafe restore rollback cleanup.')
                shutil.rmtree(p)
        raise
    else:
        # Only installer data in this newly owned VM is superseded. User's
        # original VM and imported host payload have never been touched.
        for p in (before, state_before, stage):
            if p.is_symlink() or instance not in p.name: raise ValueError('Unsafe cleanup target.')
            shutil.rmtree(p)
        print(json.dumps(receipt))


if __name__ == '__main__':
    main()
