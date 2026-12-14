"""Acquire the explicitly approved, pinned Qwen3-Omni snapshot; never infer.

Weights resume in place and are renamed after SHA256 verification. Previously
completed caches are only inspected locally; corruption never triggers an
online replacement. No Hugging Face blob/snapshot duplicate is created.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time
from urllib.parse import quote
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from filelock import FileLock
from pandora.cache import ModelSpec
from pandora.config import DATA, SHARED_DATA, atomic_json, read_json
from pandora.omni_cache import (MODEL_ID as MODEL, REPOSITORY as REPO, REVISION,
                               TOTAL_BYTES as TOTAL, pinned_manifest)
from pandora.storage_budget import StorageBudget

TARGET = SHARED_DATA / 'models' / MODEL
MARKER = TARGET / '.pandora-verified.json'
# Keep the filename for legacy resumable acquisitions; the owning profile sets
# its location. Public asset metadata never contains a user's approval or paths.
STATE = DATA / 'improvement/omni-acquisition-progress-20261123.json'
BLOCK = 32 * 1024**2


def log(message):
    print(message, flush=True)


def digest(path, asset):
    info = path.lstat()
    if path.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400 or info.st_size != asset['bytes']:
        raise RuntimeError('Cache size/type mismatch: ' + asset['path'])
    sha = hashlib.sha256()
    blob = hashlib.sha1(f"blob {info.st_size}\0".encode())
    with path.open('rb') as stream:
        while chunk := stream.read(8 * 1024**2):
            sha.update(chunk)
            blob.update(chunk)
    after = path.stat()
    if (info.st_size, info.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError('Cache file changed during verification: ' + asset['path'])
    if ((asset.get('sha256') and sha.hexdigest() != asset['sha256'])
            or (asset.get('git_blob_sha1') and blob.hexdigest() != asset['git_blob_sha1'])):
        raise RuntimeError('Pinned checksum mismatch; preserved without online replacement: ' + asset['path'])
    return {'path': asset['path'], 'bytes': info.st_size, 'sha256': sha.hexdigest(),
            'git_blob_sha1': asset.get('git_blob_sha1'), 'mtime_ns': after.st_mtime_ns}


def tree_bytes(path):
    return sum(p.stat().st_size for p in path.rglob('*') if p.is_file() and not p.is_symlink()) if path.exists() else 0


def unchanged_verified_file(path, asset, previous):
    """Reuse the acquisition's verified receipt; rehash changed/unrecorded files."""
    if not previous or previous.get('status') != 'complete':
        return None
    info = path.lstat()
    if (path.is_symlink() or getattr(info, 'st_file_attributes', 0) & 0x400
            or (info.st_size, info.st_mtime_ns) != (previous.get('bytes'), previous.get('mtime_ns'))
            or info.st_size != asset['bytes'] or previous.get('path') != asset['path']
            or not re.fullmatch('[0-9a-f]{64}', str(previous.get('sha256', '')))
            or (asset.get('sha256') and previous['sha256'] != asset['sha256'])
            or (asset.get('git_blob_sha1') and previous.get('git_blob_sha1') != asset['git_blob_sha1'])):
        return None
    return {key: previous[key] for key in ('path', 'bytes', 'sha256', 'git_blob_sha1', 'mtime_ns')}


def fetch_omni(spec, folder, progress, workers):
    """Resume the existing range journal with acquisition-only concurrency."""
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / spec.required[0]
    journal = folder / (spec.sha256 + '.ranges.json')
    count = (spec.file_bytes + BLOCK - 1) // BLOCK
    with FileLock(str(folder / 'acquisition.lock')):
        done = set(read_json(journal, [])) if target.exists() and target.stat().st_size == spec.file_bytes else set()
        if any(type(i) is not int or not 0 <= i < count for i in done):
            raise RuntimeError('Invalid resumable range journal.')
        if not done:
            with target.open('wb') as stream:
                stream.truncate(spec.file_bytes)
        def segment(index):
            start, end = index * BLOCK, min((index + 1) * BLOCK, spec.file_bytes) - 1
            url = f'https://huggingface.co/{spec.repo}/resolve/{spec.revision}/{quote(target.name)}?download=true&part={index}'
            for attempt in range(12):
                try:
                    request = Request(url, headers={'Range': f'bytes={start}-{end}', 'Accept-Encoding': 'identity'})
                    with urlopen(request, timeout=60) as response, target.open('r+b') as stream:
                        if (not response.geturl().startswith('https://') or response.status != 206
                                or response.headers.get('Content-Range') != f'bytes {start}-{end}/{spec.file_bytes}'):
                            raise OSError('Publisher did not return the exact approved HTTPS byte range.')
                        stream.seek(start)
                        remaining = end - start + 1
                        while remaining:
                            data = response.read(min(1024**2, remaining))
                            if not data:
                                raise OSError('Incomplete publisher response.')
                            stream.write(data)
                            remaining -= len(data)
                        stream.flush()
                        os.fsync(stream.fileno())
                    return index
                except OSError:
                    if attempt == 11:
                        raise
                    time.sleep(min(2**attempt, 10))
        progress(f'{spec.name}: {len(done)}/{count} ranges cached; {workers} acquisition workers')
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(segment, index) for index in range(count) if index not in done]
            failures = []
            for future in as_completed(futures):
                try:
                    done.add(future.result())
                except OSError as exc:
                    failures.append(exc)
                    continue  # Preserve other successfully completed ranges.
                atomic_json(journal, sorted(done))
                if len(done) % 20 == 0 or len(done) == count:
                    progress(f'{spec.name}: {len(done)}/{count} ranges cached')
            if failures:
                raise failures[0]
        return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, choices=range(1, 33), default=16)
    parser.add_argument('--approve-bytes', type=int,
                        help=f'Explicitly approve the pinned {TOTAL:,}-byte model download (libraries extra).')
    args = parser.parse_args(argv)
    if args.approve_bytes != TOTAL:
        parser.error(f'Review the 70.531 GB model download, then explicitly pass --approve-bytes {TOTAL}. '
                     'No files were downloaded. Runtime libraries require additional space.')
    assets = pinned_manifest()['files']
    TARGET.mkdir(parents=True, exist_ok=True)
    with FileLock(str(TARGET / '.acquisition.lock')):
        if MARKER.exists():
            marker = read_json(MARKER, {})
            if marker.get('repository') != REPO or marker.get('revision') != REVISION:
                raise RuntimeError('Previously completed local cache has a different identity.')
            for asset in assets:
                digest(TARGET / asset['path'], asset)
            log('Complete cached Omni snapshot verified locally; zero network requests.')
            return
        state = read_json(STATE, {})
        if state and (state.get('repository'), state.get('revision')) != (REPO, REVISION):
            raise RuntimeError('Acquisition state belongs to another snapshot.')
        state.update(repository=REPO, revision=REVISION, total_bytes=TOTAL, target=str(TARGET),
                     status='downloading', inference_started=False, defaults_changed=False,
                     http_workers=args.workers, process_id=os.getpid())
        state.pop('error', None)
        state.pop('error_type', None)
        state.setdefault('files', {})
        state.setdefault('started_epoch', time.time())
        budget = StorageBudget(SHARED_DATA, metadata_path=SHARED_DATA / 'omni-acquisition-budget.json')
        inventory = budget.scan_now()
        before_bytes = tree_bytes(TARGET)
        maximum = max(1, TOTAL - before_bytes + 16 * 1024**2)
        if shutil.disk_usage(SHARED_DATA).free < maximum:
            raise RuntimeError('Insufficient physical space for the approved snapshot.')
        reservation = budget.reserve(maximum)
        state['storage_before'] = {k: inventory[k] for k in ('quota_bytes', 'used_bytes', 'remaining_bytes')}
        atomic_json(STATE, state)
        try:
            # Small pinned files first, then weight shards. No repository code.
            for asset in sorted(assets, key=lambda a: (bool(a.get('sha256')), a['path'])):
                name = asset['path']
                destination = TARGET / name
                previous = state['files'].get(name)
                if destination.exists():
                    verified = unchanged_verified_file(destination, asset, previous) or digest(destination, asset)
                    log('Verified existing local ' + name)
                elif previous and previous.get('status') == 'complete':
                    raise RuntimeError('Previously cached file missing; no online fallback: ' + name)
                elif asset.get('sha256'):
                    folder = TARGET / '.acquiring' / name
                    spec = ModelSpec(MODEL, name, REPO, (name,), '', revision=REVISION,
                                     file_bytes=asset['bytes'], sha256=asset['sha256'])
                    state['active_file'] = name
                    def progress(message):
                        match = re.search(r'(\d+)/(\d+) ranges', message)
                        if match:
                            state['active_file_bytes'] = min(asset['bytes'], int(match[1]) * BLOCK)
                        state['verified_bytes'] = sum(r['bytes'] for r in state['files'].values() if r.get('status') == 'complete')
                        state['updated_epoch'] = time.time()
                        atomic_json(STATE, state)
                        log(message)
                    staged = fetch_omni(spec, folder, progress, args.workers)
                    log('Hashing ' + name)
                    verified = digest(staged, asset)
                    if destination.exists():
                        raise RuntimeError('Destination appeared during acquisition; nothing replaced: ' + name)
                    staged.rename(destination)
                else:
                    request = Request(f'https://huggingface.co/{REPO}/resolve/{REVISION}/{quote(name)}?download=true',
                                      headers={'User-Agent': 'Pandora-Approved-Cache-Acquisition/1.0', 'Accept-Encoding': 'identity'})
                    with urlopen(request, timeout=45) as response:
                        if not response.geturl().startswith('https://'):
                            raise RuntimeError('Acquisition redirected away from HTTPS.')
                        raw = response.read(asset['bytes'] + 1)
                    if len(raw) != asset['bytes']:
                        raise RuntimeError('Pinned metadata file size mismatch: ' + name)
                    partial = destination.with_suffix(destination.suffix + '.part')
                    partial.write_bytes(raw)
                    verified = digest(partial, asset)
                    partial.rename(destination)
                state['files'][name] = dict(verified, status='complete')
                state.update(active_file=None, active_file_bytes=0, updated_epoch=time.time(),
                             verified_bytes=sum(r['bytes'] for r in state['files'].values() if r.get('status') == 'complete'))
                atomic_json(STATE, state)
                log(f"Verified {name}; {state['verified_bytes']:,}/{TOTAL:,} bytes cached.")
            index = read_json(TARGET / 'model.safetensors.index.json', {})
            shard_names = {a['path'] for a in assets if a['path'].endswith('.safetensors')}
            if set(index.get('weight_map', {}).values()) != shard_names:
                raise RuntimeError('Downloaded model index does not match the approved shard set.')
            for row in state['files'].values():
                info = (TARGET / row['path']).stat()
                if (info.st_size, info.st_mtime_ns) != (row['bytes'], row['mtime_ns']):
                    raise RuntimeError('Verified file changed before cache publication.')
            marker = {'version': 1, 'model_id': MODEL, 'repository': REPO, 'revision': REVISION,
                      'total_bytes': TOTAL, 'files': list(state['files'].values()),
                      'verified_epoch': time.time(), 'local_only': True}
            atomic_json(MARKER, marker)
            state.update(status='complete', completed_epoch=time.time(), marker=str(MARKER))
            atomic_json(STATE, state)
            log('Complete approved Omni cache published. No inference or default model change.')
        except BaseException as exc:
            state.update(status='incomplete', error_type=type(exc).__name__, error=str(exc), updated_epoch=time.time())
            atomic_json(STATE, state)
            raise
        finally:
            budget.commit(reservation, max(0, tree_bytes(TARGET) - before_bytes))
            budget.scan_now()


if __name__ == '__main__':
    main()
