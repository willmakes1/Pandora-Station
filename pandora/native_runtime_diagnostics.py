"""Small local native-worker failure receipts, never a prompt/output journal."""
import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

DIRECTORY = None  # Tests may isolate persistence; production uses user_data.
MAX_RECORDS = 16
MAX_RECORD_BYTES = 8192
MAX_HISTORY_BYTES = 128 * 1024
MAX_LOG_READ_BYTES = 64 * 1024
MAX_TAIL_LINES = 32
MAX_CALLSITES = 12
_LOCK = threading.Lock()
_RECORD_NAME = re.compile(r'^[0-9]{20}-[0-9a-f]{32}\.json$')
_VALUE_FLAGS = {
    '-c', '-np', '-t', '-tb', '-b', '-ub', '-ngl', '--cache-ram', '--timeout',
    '--device', '--split-mode', '--main-gpu', '--fit', '--fit-target',
    '--flash-attn', '--cache-type-k', '--cache-type-v', '--preset',
    '--image-min-tokens', '--checkpoint-min-step', '--cache-ram-checkpoints',
    '--lazy-mode', '--spec-type', '--spec-draft-n-max', '--n-cpu-moe',
    '--moe-cache-mib', '--moe-cache-cpu-share', '--mmproj-device',
}
_BOOL_FLAGS = {
    '--offline', '--metrics', '--no-mmproj', '--no-mmproj-offload',
    '--no-prefill-assistant', '--cpu-moe', '--no-repack',
    '--no-agent', '--no-webui', '--no-webui-mcp-proxy', '--jinja',
}
_ERROR_FACTS = (
    ('an illegal memory access was encountered', 'CUDA illegal memory access'),
    ('device-side assert triggered', 'CUDA device-side assertion'),
    ('out of memory', 'out of memory'),
    ('cuda_error_out_of_memory', 'CUDA_ERROR_OUT_OF_MEMORY'),
    ('cublas_status_alloc_failed', 'CUBLAS_STATUS_ALLOC_FAILED'),
    ('cublas_status_execution_failed', 'CUBLAS_STATUS_EXECUTION_FAILED'),
    ('cuda_error_launch_failed', 'CUDA_ERROR_LAUNCH_FAILED'),
    ('unspecified launch failure', 'CUDA unspecified launch failure'),
    ('too many resources requested for launch', 'CUDA launch resource limit'),
    ('invalid device function', 'CUDA invalid device function'),
    ('no kernel image is available', 'CUDA kernel image unavailable'),
    ('skedcheck05_local_memory_total_size', 'SKEDCHECK05_LOCAL_MEMORY_TOTAL_SIZE'),
    ('ggml_assert', 'GGML_ASSERT'),
    ('assertion failed', 'assertion failed'),
    ('failed to allocate', 'allocation failed'),
    ('std::bad_alloc', 'std::bad_alloc'),
    ('segmentation fault', 'segmentation fault'),
    ('access violation', 'access violation'),
    ('context size exceeded', 'context size exceeded'),
    ('exceeds the available context', 'context size exceeded'),
    ('failed to load model', 'model load failed'),
    ('failed to load a model', 'model load failed'),
    ('failed to create context', 'context creation failed'),
    ('moe cache is too small', 'MoE expert cache too small'),
)
_SOURCE_FILES = {
    'ggml.c', 'ggml.cpp', 'ggml.h', 'ggml-alloc.c', 'ggml-alloc.cpp',
    'ggml-backend.cpp', 'ggml-backend.c', 'ggml-cuda.cu', 'ggml-cuda.cuh',
    'ggml-cpu.c', 'ggml-cpu.cpp', 'ggml-quants.c', 'ggml-common.h',
    'llama.cpp', 'llama-context.cpp', 'llama-model.cpp', 'llama-model-loader.cpp',
    'llama-graph.cpp', 'llama-kv-cache.cpp', 'llama-memory.cpp',
    'server.cpp', 'server-context.cpp', 'common.cuh', 'common.h',
} | {f'{stem}.{suffix}' for stem in (
    'acc', 'argmax', 'add-id', 'allreduce', 'arange', 'conv2d', 'conv3d', 'concat',
    'clamp', 'cumsum', 'cpy', 'dequantize', 'diag', 'diagmask', 'convert',
    'fattn', 'fattn-common', 'fattn-vec', 'fattn-tile', 'mmq', 'mmv',
    'quantize', 'getrows', 'rope', 'softmax', 'norm', 'vecdotq', 'wkv',
) for suffix in ('cu', 'cuh')}
_SOURCE_LOCATION = re.compile(r'(?<![\w.-])(' + '|'.join(re.escape(name) for name in sorted(_SOURCE_FILES))
                              + r')(?::|\()([0-9]{1,7})(?![0-9])')
_FUNCTION = r'(?:(?:ggml_|llama_)[A-Za-z0-9_]{1,90}|(?:cuda|cu|cublas)[A-Z][A-Za-z0-9_]{0,80})'
_FUNCTION_SITE = re.compile(r'\bin function\s+(' + _FUNCTION + r')\b')
_FUNCTION_CALL = re.compile(r'^\s*(' + _FUNCTION + r')\s*\(')
_STACK_FRAME = re.compile(r'^\s*#?[0-9]+\s+(?:0x[0-9a-fA-F]+\s+)?(?:in\s+)?(' + _FUNCTION + r')\b')
_STACK_LIMIT = re.compile(r'^\s*ggml_cuda_apply_stack_limit\b[^\r\n]*?->\s*([0-9]{1,9})\s*B\b')
# common/log.cpp prefixes messages with an optional M.ss.mmm.uuu timestamp
# and I/W/E/D level. Accept the numeric bracket form too, never arbitrary text.
_LOG_TIMESTAMP = r'[0-9]{1,7}(?:\.[0-9]{1,6}){1,3}'
_LOG_PREFIX = re.compile(r'^\s*(?:(?:' + _LOG_TIMESTAMP + r'|\[' + _LOG_TIMESTAMP
                         + r'\])\s+)?[IWED]\s+')


def _label(value, limit=160):
    return value if isinstance(value, str) and re.fullmatch(r'[A-Za-z0-9_.+\-]{1,%d}' % limit, value) else None


def file_identity(path):
    """Identify installed files without reading multi-GB weights or retaining paths."""
    if path is None:
        return None
    path = Path(path)
    result = {'name': _label(path.name), 'identity_kind': 'file_stat',
              'path_sha256': hashlib.sha256(str(path.absolute()).encode('utf8')).hexdigest()}
    try:
        info = path.stat()
        result.update(size_bytes=info.st_size, mtime_ns=info.st_mtime_ns)
    except OSError:
        result['unavailable'] = True
    return result


def launch_metadata(identity, executable, model_path, command, env, *, projector=None, sidecar=None):
    """Explicit launch allowlist excludes API keys, keyfiles, prompts and full env."""
    controls = {flag: True for flag in _BOOL_FLAGS if flag in command}
    for index, flag in enumerate(command[:-1]):
        if flag in _VALUE_FLAGS and _label(command[index + 1], 40) is not None:
            controls[flag] = command[index + 1]
    controls['headless'] = '--preset' in command and 'headless' in command
    stack_limit = env.get('GGML_CUDA_STACK_LIMIT')
    if isinstance(stack_limit, str) and re.fullmatch(r'[0-9]{1,9}', stack_limit):
        controls['GGML_CUDA_STACK_LIMIT'] = int(stack_limit)
    return {'model': _label(identity[0]), 'gpu': bool(identity[2]),
            'gpu_device': _label(identity[4]) if len(identity) > 4 else 'auto',
            'runtime': file_identity(executable), 'model_file': file_identity(model_path),
            'projector': file_identity(projector), 'sidecar': file_identity(sidecar),
            'launch_controls': controls, 'started_at': time.time()}


def diagnostic_tail(log, *, from_start=False, include_allocations=False):
    """Extract native facts and narrowly approved callsites, never raw log lines.

    Even a malformed request that echoes a secret beside a CUDA error cannot
    copy its free-form text through this allowlist. Source paths, function
    arguments and assertion expressions are omitted. Callsite identifiers are
    accepted only inside native failure/stack output, with a fixed file list.
    """
    if log is None:
        return {'stderr_tail': [], 'stderr_available': False}
    try:
        name = getattr(log, 'name', None)
        if os.name == 'nt' and isinstance(name, (str, bytes, os.PathLike)):
            # Independent cursor, with delete sharing but no DELETE_ON_CLOSE:
            # closing this reader must not make the original temp path unusable.
            import ctypes
            from ctypes import wintypes
            import msvcrt
            api = ctypes.WinDLL('kernel32', use_last_error=True)
            reopen = api.ReOpenFile
            reopen.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD]
            reopen.restype = wintypes.HANDLE
            handle = reopen(msvcrt.get_osfhandle(log.fileno()), 0x80000000, 7, 0)
            if handle == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
            try:
                descriptor = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_BINARY)
            except BaseException:
                api.CloseHandle.argtypes = [wintypes.HANDLE]
                api.CloseHandle(handle)
                raise
            with os.fdopen(descriptor, 'rb') as reader:
                length = reader.seek(0, os.SEEK_END)
                reader.seek(0 if from_start else max(0, length - MAX_LOG_READ_BYTES))
                raw = reader.read(MAX_LOG_READ_BYTES)
        elif hasattr(os, 'pread') and isinstance(name, int):
            length = os.fstat(log.fileno()).st_size
            raw = os.pread(log.fileno(), MAX_LOG_READ_BYTES, 0 if from_start else max(0, length - MAX_LOG_READ_BYTES))
        else:  # In-memory test logs have no concurrent native writer.
            position = log.tell()
            length = log.seek(0, os.SEEK_END)
            log.seek(0 if from_start else max(0, length - MAX_LOG_READ_BYTES))
            raw = log.read(MAX_LOG_READ_BYTES)
            log.seek(position)
    except (OSError, ValueError):
        return {'stderr_tail': [], 'stderr_available': False}
    if isinstance(raw, bytes):
        raw = raw.decode('utf8', 'replace')
    lines = raw.splitlines()
    if length > MAX_LOG_READ_BYTES:
        lines = lines[:-1] if from_start else lines[1:]  # Drop the partial boundary line.
    tail, callsites, stack_limits = [], [], []
    allocations = {}
    native_context = 0
    for line in lines:
        line = _LOG_PREFIX.sub('', line, count=1)
        lowered = line.lower()
        # Avoid treating explicitly logged requests or completions as failures.
        if (re.match(r'^\s*[\[{"]', line) or any(word in lowered for word in (
                '"content"', '"messages"', '"prompt"', 'request body', 'request:',
                'prompt:', 'response:', 'completion:', 'authorization', 'api-key'))):
            native_context = 0
            continue
        facts = [fact for phrase, fact in _ERROR_FACTS if phrase in lowered]
        blas = re.fullmatch(r'\s*(?:prefill gemm:\s*)?cublasGemmEx(?: f16)?:\s*cuBLAS status (\d{1,3})\s*', line)
        if blas:
            facts.append('cuBLAS GEMM failure (status ' + blas.group(1) + ')')
        if include_allocations:
            # b12977 may disable the requested cache during fitting. Capture
            # only a final allocation fact, never any prompts or trace files.
            if 'moe cache' in lowered:
                cache = re.fullmatch(r'\s*\w+:\s+CUDA\d+\s+MoE cache size\s*=\s*(\d{1,7}\.\d{2}) MiB '
                                     r'for \d+\.\d+ MiB of host experts, \d+% of the misses on the CPU\s*', line)
                if cache:
                    allocations['moe_cache_mib'] = float(cache[1])
                elif re.fullmatch(r'\s*\w+: no layer has all of its experts in host memory, MoE cache is disabled\s*', line):
                    allocations['moe_cache_mib'] = 0.0
            layers = re.fullmatch(r'\s*load_tensors:\s*offloaded (\d+)/(\d+) layers to GPU\s*', line)
            if layers:
                allocations.update(gpu_layers=int(layers.group(1)), total_layers=int(layers.group(2)))
            buffer = re.fullmatch(r'\s*(load_tensors|llama_kv_cache|llama_context):\s*'
                                  r'(CPU|CUDA\d+|CUDA_Host)\s+(model|KV|compute|output) buffer size\s*=\s*'
                                  r'([0-9.]+) MiB\s*', line)
            if buffer:
                value = float(buffer.group(4))
                if 0 <= value <= 10**9:
                    allocations.setdefault('buffers_mib', {})[buffer.group(2) + '_' + buffer.group(3)] = value
        stack = _STACK_LIMIT.match(line)
        if stack:
            stack_limits.append(int(stack.group(1)))
            facts.append(f'ggml_cuda_apply_stack_limit -> {stack_limits[-1]} B')
        if not facts and 'cuda error:' in lowered:
            facts = ['CUDA error (free-form details omitted)']
        if facts:
            tail.append('; '.join(dict.fromkeys(facts)))
        if facts and not stack:
            native_context = 6
        if native_context:
            # Never inspect assertion argument strings as function names or sites.
            site_text = re.split(r'GGML_ASSERT|assertion failed', line, maxsplit=1, flags=re.I)[0]
            locations = [{'file': match.group(1), 'line': int(match.group(2))}
                         for match in _SOURCE_LOCATION.finditer(site_text)]
            function = (_FUNCTION_SITE.search(site_text) or _FUNCTION_CALL.match(site_text)
                        or _STACK_FRAME.match(site_text))
            if function:
                site = {'function': function.group(1)}
                if locations:
                    site.update(locations[0])
                callsites.append(site)
            else:
                callsites.extend(locations)
            native_context -= 1
    result = {'stderr_tail': tail[-MAX_TAIL_LINES:], 'stderr_available': True,
            'stderr_bytes_observed': length, 'stderr_read_truncated': length > MAX_LOG_READ_BYTES,
            'stderr_policy': 'native_error_facts_and_approved_callsites',
            'native_callsites': callsites[-MAX_CALLSITES:]}
    if stack_limits and len(set(stack_limits)) == 1:
        result['actual_cuda_stack_limit_bytes'] = stack_limits[-1]
    if include_allocations and allocations:
        result['allocation'] = allocations
    return result


def _linked(path):
    return path.is_symlink() or (hasattr(path, 'is_junction') and path.is_junction())


def persist_failure(metadata, log, *, event, exit_code=None, pid=None, error=None, generation_id=None):
    """Keep 16/128 KiB of receipts, plus at most one 8 KiB staging record.

    Prune only after a successful atomic write, so a failed replacement cannot
    discard previous evidence. Disk trouble never masks inference.
    """
    from .config import DATA, atomic_json
    try:
        if event not in {'generation_failure', 'startup_failure', 'unexpected_exit'}:
            return None
        identifier = uuid.uuid4().hex
        record = dict(metadata, version=1, id=identifier, event=event, captured_at=time.time(),
                      exit_code=exit_code if type(exit_code) is int else None,
                      pid=pid if type(pid) is int else None, **diagnostic_tail(log))
        record['exit_code_hex'] = f'0x{exit_code & 0xffffffff:08X}' if type(exit_code) is int else None
        if error is not None:
            record['exception_type'] = _label(type(error).__name__)
            kind = getattr(error, 'failure_kind', None)
            if isinstance(kind, str) and kind in {'response_format', 'configuration', 'context', 'transport', 'timeout'}:
                record['failure_kind'] = kind
            summary = getattr(error, 'response_validation_summary', None)
            if isinstance(summary, dict):
                from .generation_diagnostics import _validation_receipt
                _validation_receipt({'agent_structured_validation': 'rejected',
                                     'agent_response_validation_summary': summary}, record)
            cause = error
            for _ in range(5):
                for key in ('errno', 'winerror'):
                    if type(getattr(cause, key, None)) is int:
                        record[key] = getattr(cause, key)
                cause = getattr(cause, '__cause__', None)
                if cause is None:
                    break
        if isinstance(generation_id, str) and re.fullmatch(r'[0-9a-f]{32}', generation_id):
            record['generation_id'] = generation_id
        encoded = json.dumps(record, indent=2, ensure_ascii=False).encode('utf8')
        if len(encoded) > MAX_RECORD_BYTES:
            return None
        folder = Path(DIRECTORY) if DIRECTORY is not None else DATA / 'native_runtime_failures'
        folder = folder.absolute()
        with _LOCK:
            if any(_linked(parent) for parent in (folder, *folder.parents)):
                return None
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f'{time.time_ns():020d}-{identifier}.json'
            if _linked(path) or _linked(path.with_suffix('.json.tmp')):
                return None
            prior = sorted((entry for entry in folder.iterdir() if _RECORD_NAME.fullmatch(entry.name)
                            and not _linked(entry) and entry.is_file()), key=lambda entry: entry.name)
            sizes = {entry: entry.stat().st_size for entry in prior}
            remaining = sum(sizes.values())
            # If a previous prune failed, stop writes rather than repeatedly add
            # staging records outside the fixed budget.
            if len(prior) > MAX_RECORDS or remaining > MAX_HISTORY_BYTES:
                return None
            try:
                atomic_json(path, record)
            finally:
                # A failed replace must not accumulate one unique temp file per
                # failure outside the retention budget.
                path.with_suffix('.json.tmp').unlink(missing_ok=True)
            while prior and (len(prior) >= MAX_RECORDS or remaining + len(encoded) > MAX_HISTORY_BYTES):
                oldest = prior.pop(0)
                remaining -= sizes[oldest]
                oldest.unlink()  # Exact owned filename under the checked local folder.
        return {key: record[key] for key in ('id', 'event', 'exit_code', 'exit_code_hex')} | {'path': str(path)}
    except (OSError, ValueError, TypeError, OverflowError, RuntimeError):
        return None
