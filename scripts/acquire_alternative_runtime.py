"""Explicit optional-program acquisition only. Never acquire or launch a model.

Inspect: python scripts/acquire_alternative_runtime.py --engine llama_cpp_qwen4
Install: python scripts/acquire_alternative_runtime.py --engine llama_cpp_qwen4 --install
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path, PurePosixPath
import stat
import sys
import tempfile
import time
from urllib.request import Request, urlopen
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from filelock import FileLock
from pandora.alternative_runtime import (RUNTIMES, RuntimeUnsupported, runtime_spec,
    runtime_directory, runtime_files, _sha)
from pandora.config import SHARED_DATA, DATA, atomic_json
from pandora.storage_budget import StorageBudget

MAX_EXTRACT_BYTES = 4 * 1024**3


def fetch_asset(asset, destination):
    """Resume a pinned program archive; exact size and SHA256 gate publication."""
    destination = Path(destination)
    if destination.is_file():
        if destination.stat().st_size == asset.size and _sha(destination) == asset.sha256:
            return destination
        raise RuntimeError('Existing cached program asset failed its pinned checksum.')
    partial = destination.with_name(destination.name + '.part')
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > asset.size:
        raise RuntimeError('Partial program asset is larger than its pinned size.')
    if offset < asset.size:
        headers = {'User-Agent': 'Pandora-explicit-runtime-acquisition'}
        if offset:
            headers['Range'] = f'bytes={offset}-'
        with urlopen(Request(asset.url, headers=headers), timeout=60) as response:
            if offset and response.status == 200:
                offset = 0  # This server does not resume; restart only our .part file.
            elif offset and (response.status != 206 or response.headers.get('Content-Range') !=
                             f'bytes {offset}-{asset.size-1}/{asset.size}'):
                raise RuntimeError('Program server did not honor the pinned byte range.')
            elif not offset and response.status != 200:
                raise RuntimeError('Unexpected program download response.')
            with partial.open('ab' if offset else 'wb') as output:
                total = offset
                next_report = total + 64 * 1024**2
                while True:
                    chunk = response.read(min(1024**2, asset.size - total + 1))
                    if not chunk:
                        break
                    if total + len(chunk) > asset.size:
                        raise RuntimeError('Program download exceeds the pinned size.')
                    output.write(chunk)
                    total += len(chunk)
                    if total >= next_report:
                        print(f'{asset.filename}: {total}/{asset.size} bytes', flush=True)
                        next_report = total + 64 * 1024**2
    if partial.stat().st_size != asset.size or _sha(partial) != asset.sha256:
        raise RuntimeError('Program checksum mismatch; partial retained and nothing installed.')
    os.replace(partial, destination)
    return destination


def safe_member(name):
    """Reject traversal, Windows ADS/drives/devices, aliases and archive links."""
    path = PurePosixPath(name)
    if (not name or '\\' in name or ':' in name or path.is_absolute()
            or any(part in ('', '.', '..') or part.rstrip(' .') != part for part in name.rstrip('/').split('/'))):
        raise RuntimeError('Unsafe program archive member.')
    for part in path.parts:
        stem = part.split('.')[0].upper()
        if stem in {'CON', 'PRN', 'AUX', 'NUL'} or stem in {f'{p}{n}' for p in ('COM', 'LPT') for n in range(1, 10)}:
            raise RuntimeError('Reserved Windows archive member.')
    if path.suffix.lower() in {'.gguf', '.safetensors'}:
        raise RuntimeError('Runtime acquisition may not install model weights.')
    return path


def unpack_assets(archives, staging):
    staging = Path(staging).resolve()
    written = 0
    seen = set()
    for archive in archives:
        if archive.suffix.lower() != '.zip':
            members = [(archive.name, archive.stat().st_size, None)]
            package = None
        else:
            package = zipfile.ZipFile(archive)
            members = [(item.filename, item.file_size, item) for item in package.infolist() if not item.is_dir()]
        try:
            for name, size, info in members:
                relative = safe_member(name)
                if info is not None and stat.S_ISLNK(info.external_attr >> 16):
                    raise RuntimeError('Archive links are not allowed.')
                written += size
                if written > MAX_EXTRACT_BYTES or len(seen) >= 2048:
                    raise RuntimeError('Program extraction exceeds its reservation.')
                key = str(relative).casefold()
                if key in seen:
                    raise RuntimeError('Duplicate program archive member.')
                seen.add(key)
                target = (staging / str(relative)).resolve()
                if not target.is_relative_to(staging):
                    raise RuntimeError('Program extraction escaped its staging directory.')
                target.parent.mkdir(parents=True, exist_ok=True)
                source = package.open(info) if package is not None else archive.open('rb')
                with source, target.open('xb') as output:
                    remaining = size
                    while remaining:
                        chunk = source.read(min(1024**2, remaining))
                        if not chunk:
                            raise RuntimeError('Incomplete program archive member.')
                        output.write(chunk)
                        remaining -= len(chunk)
                    if source.read(1):
                        raise RuntimeError('Program archive member exceeds its declared size.')
        finally:
            if package is not None:
                package.close()


def publish_staging(staging, target):
    """Allow a bounded Windows scanner lock; retain unpublished bytes on failure."""
    for attempt in range(31):
        if target.exists():
            raise FileExistsError('Refusing to replace an existing optional runtime.')
        try:
            os.rename(staging, target)
            return
        except PermissionError as exc:
            if attempt == 30:
                raise RuntimeError(f'Windows still locks optional runtime staging; nothing published. '
                                   f'Retained for inspection: {staging}') from exc
            if attempt % 10 == 0:
                print('Windows temporarily locked runtime staging; retrying publication.', flush=True)
            time.sleep(1)


def install_runtime(engine, *, runtime_root=None, download_root=None):
    spec = runtime_spec(engine)
    if not spec.assets:
        raise RuntimeUnsupported('; '.join(spec.notes))
    target = runtime_directory(engine, runtime_root).resolve()
    downloads = Path(download_root or SHARED_DATA / 'runtime' / 'downloads') / spec.id / spec.version
    target.parent.mkdir(parents=True, exist_ok=True)
    downloads.mkdir(parents=True, exist_ok=True)
    with FileLock(str(target) + '.install.lock'):
        if target.exists():
            return runtime_files(engine, root=runtime_root)
        archives = [fetch_asset(asset, downloads / asset.filename) for asset in spec.assets]
        # Retain a failed private staging directory for inspection. Automatic
        # recursive cleanup can itself fail on an antivirus-locked DLL and mask
        # the original install error. No failed staging directory is loadable.
        staging = Path(tempfile.mkdtemp(prefix=spec.version + '.staging-', dir=target.parent)).resolve()
        try:
            if not staging.is_relative_to(target.parent):
                raise RuntimeError('Unexpected program staging directory.')
            unpack_assets(archives, staging)
            executables = list(staging.rglob(spec.executable))
            if len(executables) != 1:
                raise RuntimeError('Expected exactly one pinned runtime executable.')
            executable = executables[0]
            # Windows resolves adjacent CUDA DLLs. Do not publish a split layout
            # that would silently depend on a different runtime from PATH.
            if engine == 'llama_cpp_qwen4':
                required = ('ggml-cuda.dll', 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll')
                if not all((executable.parent / name).is_file() for name in required):
                    raise RuntimeError('Pinned CUDA DLLs are not adjacent to the optional server.')
            files = {p.relative_to(staging).as_posix(): {'size': p.stat().st_size, 'sha256': _sha(p)}
                     for p in staging.rglob('*') if p.is_file()}
            atomic_json(staging / 'verified.json', {'engine': engine, 'version': spec.version,
                'source': spec.source, 'assets': {a.filename: {'size': a.size, 'sha256': a.sha256} for a in spec.assets},
                'executable': executable.relative_to(staging).as_posix(), 'files': files})
            # Destination is a new, versioned directory; never replace an install.
            publish_staging(staging, target)
        except Exception:
            print(f'Unpublished optional runtime staging retained: {staging}', flush=True)
            raise
        return runtime_files(engine, root=runtime_root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', choices=tuple(RUNTIMES), required=True)
    parser.add_argument('--install', action='store_true', help='Explicitly download pinned program files only.')
    args = parser.parse_args()
    spec = runtime_spec(args.engine)
    print(json.dumps({'engine': spec.id, 'version': spec.version, 'download_bytes': sum(a.size for a in spec.assets),
        'files': [a.filename for a in spec.assets], 'notes': spec.notes}, indent=2), flush=True)
    if not args.install:
        return
    budget = StorageBudget(ROOT if SHARED_DATA.is_relative_to(ROOT) else SHARED_DATA)
    budget.scan_now()
    reservation = budget.reserve(sum(a.size for a in spec.assets) + MAX_EXTRACT_BYTES)
    try:
        executable = install_runtime(args.engine)
        print('Verified optional program installed: ' + str(executable), flush=True)
    finally:
        budget.release(reservation)
        budget.scan_now()


if __name__ == '__main__':
    main()
