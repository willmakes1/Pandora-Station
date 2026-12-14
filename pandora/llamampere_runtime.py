"""Pinned optional llamAmpere runtime. Inference never downloads anything."""
from pathlib import Path

from .config import DATA, SHARED_DATA, read_json
from .cache import CacheMissing, ModelCache, SPECS

MODEL_ID = 'qwen38-27b-ai3'
SIDECAR_ID = 'qwen38-ai3-lsa'
VERSION = 'v0.7.5.1'
# This build defaults cudaLimitStackSize to zero to save local-memory backing.
# Its documented 1024-byte opt-out restores the driver default. Keep that default
# after the observed NVIDIA scheduler local-memory-size fault; do not shrink the
# reasoning context or change model quantization as a substitute for this fix.
CUDA_STACK_LIMIT_BYTES = 1024
RUNTIME_DIR = SHARED_DATA / 'runtime' / 'llamampere' / VERSION
ARCHIVE_NAME = 'llamampere-v0.7.5.1-windows-x86_64-cuda12-server.zip'
ARCHIVE_BYTES = 911155408
ARCHIVE_SHA256 = '417c28510e67291cb5c44e794a2e2e95b9411ee12eb223ef91450aeb5f4ef77a'
ARCHIVE_URL = f'https://github.com/JakeATX/llamAmpere/releases/download/{VERSION}/{ARCHIVE_NAME}'


def runtime_files(cache=None):
    cache = cache or ModelCache()
    marker = read_json(RUNTIME_DIR / 'verified.json', {})
    if marker.get('archive_sha256') != ARCHIVE_SHA256:
        raise CacheMissing('llamAmpere runtime is not installed. Run the explicit approved acquisition script.')
    executable = (RUNTIME_DIR / marker.get('server', '')).resolve()
    if not executable.is_relative_to(RUNTIME_DIR.resolve()) or not executable.is_file():
        raise CacheMissing('Cached llamAmpere executable is missing. No download was attempted.')
    if executable.stat().st_size != marker.get('server_bytes'):
        raise CacheMissing('Cached llamAmpere executable has changed; restore the verified runtime.')
    sidecar = cache.resolve(SIDECAR_ID) / SPECS[SIDECAR_ID].required[0]
    return executable, sidecar
