"""Explicit owner-approved AI3+LSA acquisition, pinned and local-only afterwards."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import sys
from urllib.request import urlopen
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.request import Request
from filelock import FileLock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pandora.cache import ModelCache
from pandora.config import atomic_json
from pandora.llamampere_runtime import (MODEL_ID, SIDECAR_ID, RUNTIME_DIR, VERSION,
    ARCHIVE_NAME, ARCHIVE_BYTES, ARCHIVE_SHA256, ARCHIVE_URL)
from pandora.storage_budget import StorageBudget


def cache_archive(archive):
    """Resume exact ranged bytes; publication requires the pinned full SHA256."""
    temporary = archive.with_suffix('.zip.part')
    journal = archive.with_suffix('.zip.ranges.json')
    block = 16 * 1024**2
    count = (ARCHIVE_BYTES + block - 1) // block
    completed = set(json.loads(journal.read_text())) if journal.exists() and temporary.exists() else set()
    # A preceding sequential transfer is also reusable up to its last full block.
    if temporary.exists() and not journal.exists():
        completed = set(range(min(temporary.stat().st_size, ARCHIVE_BYTES) // block))
    with temporary.open('r+b' if temporary.exists() else 'wb') as stream:
        stream.truncate(ARCHIVE_BYTES)
    atomic_json(journal, sorted(completed))
    def download(index):
        start, end = index * block, min((index+1)*block, ARCHIVE_BYTES)-1
        for attempt in range(4):
            try:
                request = Request(ARCHIVE_URL+f'?part={index}', headers={'Range':f'bytes={start}-{end}'})
                with urlopen(request, timeout=60) as response, temporary.open('r+b') as output:
                    if response.status != 206 or response.headers.get('Content-Range') != f'bytes {start}-{end}/{ARCHIVE_BYTES}':
                        raise RuntimeError('Runtime server did not honor the exact byte range.')
                    output.seek(start);remaining=end-start+1
                    while remaining:
                        chunk=response.read(min(1024**2,remaining))
                        if not chunk:raise OSError('Incomplete runtime range.')
                        output.write(chunk);remaining-=len(chunk)
                return index
            except OSError:
                if attempt==3:raise
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(download,i) for i in range(count) if i not in completed]
        for future in as_completed(futures):
            completed.add(future.result());atomic_json(journal,sorted(completed))
            if len(completed)%8==0:print(f'Runtime: {len(completed)}/{count} ranges cached',flush=True)
    with temporary.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=ARCHIVE_SHA256:
            raise RuntimeError('Runtime checksum mismatch; partial data retained.')
    os.replace(temporary,archive)


def install_runtime():
    folder = ROOT / "user_data/maintenance/llamampere_20261126"
    folder.mkdir(parents=True, exist_ok=True)
    cache = ModelCache()
    marker = RUNTIME_DIR / 'verified.json'
    if marker.exists():
        from pandora.llamampere_runtime import runtime_files
        runtime_files(cache)
        print('Verified runtime already installed; no runtime network request.', flush=True)
        return
    archive = folder / ARCHIVE_NAME
    if not archive.exists():
        with FileLock(str(archive) + '.lock'):
            if not archive.exists():
                cache_archive(archive)
    with archive.open('rb') as stream:
        if archive.stat().st_size != ARCHIVE_BYTES or hashlib.file_digest(stream, 'sha256').hexdigest() != ARCHIVE_SHA256:
            raise RuntimeError('Runtime archive checksum mismatch.')
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as package:
        if sum(item.file_size for item in package.infolist()) > 4 * 1024**3:
            raise RuntimeError('Runtime uncompressed size exceeds reservation.')
        for item in package.infolist():
            target = (RUNTIME_DIR / item.filename).resolve()
            if not target.is_relative_to(RUNTIME_DIR.resolve()) or ((item.external_attr >> 16) & 0o170000) == 0o120000:
                raise RuntimeError('Unsafe runtime archive member.')
            if item.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with package.open(item) as source, target.open('wb') as output:
                    shutil.copyfileobj(source, output)
    servers = list(RUNTIME_DIR.rglob('llama-server.exe'))
    if len(servers) != 1:
        raise RuntimeError('Expected exactly one pinned llama-server executable.')
    server = servers[0]
    atomic_json(marker, {'version': VERSION, 'archive_sha256': ARCHIVE_SHA256,
        'archive_bytes': ARCHIVE_BYTES, 'server': server.relative_to(RUNTIME_DIR).as_posix(),
        'server_bytes': server.stat().st_size,
        'server_sha256': hashlib.file_digest(server.open('rb'), 'sha256').hexdigest()})
    print('AI3, LSA sidecar and Windows runtime cached and verified.', flush=True)


def main():
    folder = ROOT / 'user_data/maintenance/llamampere_20261126'
    folder.mkdir(parents=True, exist_ok=True)
    cache = ModelCache()
    budget = StorageBudget(ROOT)
    budget.scan_now()
    reservation = budget.reserve(11250540544 + ARCHIVE_BYTES + 4 * 1024**3)
    before = budget.snapshot()['used_bytes']
    try:
        for model in (MODEL_ID, SIDECAR_ID):
            print('Acquiring approved ' + model, flush=True)
            cache.download(model, progress=lambda s: print(s, flush=True))
        install_runtime()
    finally:
        budget.release(reservation)
        budget.scan_now()
        atomic_json(folder / 'acquisition_storage.json', {'before_bytes': before, 'after': budget.snapshot()})


if __name__ == '__main__':
    main()
