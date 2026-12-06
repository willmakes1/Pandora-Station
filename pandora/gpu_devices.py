"""Stable NVIDIA device selection without initializing CUDA in the GUI process."""
from __future__ import annotations

import csv
import ctypes
import io
import os
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time


class GPUSelectionError(RuntimeError):
    pass


_UUID = re.compile(r'GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}')
_lock = threading.RLock()
_cached = None
_cached_at = 0.0


def validate_selector(selector):
    if not isinstance(selector, str) or not (selector in {'auto', 'cpu'} or _UUID.fullmatch(selector)):
        raise ValueError('Choose Auto, CPU, or an installed GPU UUID.')
    return selector


def nvidia_smi_path():
    candidates = [shutil.which('nvidia-smi'),
        str(Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32/nvidia-smi.exe'),
        'C:/Program Files/NVIDIA Corporation/NVSMI/nvidia-smi.exe']
    return next((str(path) for path in candidates if path and Path(path).is_file()), None)


def gpu_inventory(refresh=False):
    """Return physical driver indices and stable UUIDs. Cache topology for 5s.

    Memory values here are a display snapshot. Use memory_snapshot for live
    allocation checks. Missing driver tools yield an empty inventory.
    """
    global _cached, _cached_at
    with _lock:
        if not refresh and _cached is not None and time.monotonic() - _cached_at < 5:
            return [dict(row) for row in _cached]
        executable = nvidia_smi_path()
        if executable is None:
            return []
        try:
            result = subprocess.run([executable,
                '--query-gpu=index,uuid,name,memory.total,memory.free,memory.used,compute_cap',
                '--format=csv,noheader,nounits'], capture_output=True, text=True, encoding='utf-8',
                timeout=5, check=True, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
            rows = []
            for fields in csv.reader(io.StringIO(result.stdout), skipinitialspace=True):
                if len(fields) != 7:
                    raise ValueError('Invalid NVIDIA inventory row.')
                index, uuid, name, total, free, used, capability = [value.strip() for value in fields]
                if not _UUID.fullmatch(uuid):
                    raise ValueError('Invalid NVIDIA UUID.')
                row = dict(index=int(index), uuid=uuid, name=name, total_mib=int(total),
                           free_mib=int(free), used_mib=int(used), compute_capability=capability)
                if row['index'] < 0 or min(row['total_mib'], row['free_mib'], row['used_mib']) < 0:
                    raise ValueError('Invalid NVIDIA memory figures.')
                rows.append(row)
            if len({row['uuid'] for row in rows}) != len(rows):
                raise ValueError('Duplicate NVIDIA UUID.')
        except (OSError, subprocess.SubprocessError, ValueError):
            return []
        _cached, _cached_at = rows, time.monotonic()
        return [dict(row) for row in rows]


def resolve_gpu(selector='auto', *, role='reasoning', devices=None):
    validate_selector(selector)
    if selector == 'cpu':
        return None
    devices = gpu_inventory() if devices is None else devices
    if not devices:
        raise GPUSelectionError('No NVIDIA GPU is available. Choose CPU or check the local driver.')
    if selector != 'auto':
        match = next((row for row in devices if row['uuid'].lower() == selector.lower()), None)
        if match is None:
            raise GPUSelectionError('The selected GPU is unavailable; choose an installed device. No other GPU was substituted.')
        return dict(match)
    ordered = sorted(devices, key=lambda row: (row['total_mib'], row['uuid']), reverse=True)
    return dict(ordered[-1] if role == 'speech' and len(ordered) > 1 else ordered[0])


def worker_gpu_environment(selector='auto', *, role='reasoning', env=None):
    """Expose exactly one physical GPU as child-local CUDA0, or none for CPU."""
    result = dict(os.environ if env is None else env)
    device = resolve_gpu(selector, role=role)
    result['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    result['CUDA_VISIBLE_DEVICES'] = device['uuid'] if device else ''
    if device:
        result['PANDORA_GPU_UUID'] = device['uuid']
    else:
        result.pop('PANDORA_GPU_UUID', None)
    return result


def memory_snapshot(selector='auto', *, role='reasoning'):
    """Read live dedicated VRAM for the selected physical UUID using NVML."""
    validate_selector(selector)
    # Workers already pin a validated UUID before launch. NVML resolves that
    # UUID directly, avoiding another nvidia-smi subprocess during decoding.
    selected = {'uuid': selector} if _UUID.fullmatch(selector) else resolve_gpu(selector, role=role)
    if selected is None:
        raise GPUSelectionError('CPU selection has no dedicated GPU memory.')
    library = Path(os.environ.get('SystemRoot', 'C:/Windows')) / 'System32/nvml.dll'
    if os.name != 'nt' or not library.is_file():
        # Non-Windows monitoring is not an inference fallback. Inventory is
        # refreshed so this path never reports a stale allocation snapshot.
        selected = resolve_gpu(selected['uuid'], devices=gpu_inventory(refresh=True))
        return {key: selected[key + '_mib'] * 1024**2 for key in ('total', 'free', 'used')} | {'uuid': selected['uuid']}
    class Memory(ctypes.Structure):
        _fields_ = [('total', ctypes.c_ulonglong), ('free', ctypes.c_ulonglong), ('used', ctypes.c_ulonglong)]
    try:
        nvml = ctypes.WinDLL(str(library))
        nvml.nvmlInit_v2.argtypes, nvml.nvmlInit_v2.restype = [], ctypes.c_int
        nvml.nvmlShutdown.argtypes, nvml.nvmlShutdown.restype = [], ctypes.c_int
        nvml.nvmlDeviceGetHandleByUUID.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        nvml.nvmlDeviceGetHandleByUUID.restype = ctypes.c_int
        nvml.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Memory)]
        nvml.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        if nvml.nvmlInit_v2() != 0:
            raise GPUSelectionError('NVIDIA memory monitoring could not initialize.')
        try:
            handle, memory = ctypes.c_void_p(), Memory()
            if (nvml.nvmlDeviceGetHandleByUUID(selected['uuid'].encode('ascii'), ctypes.byref(handle)) != 0
                    or nvml.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(memory)) != 0):
                raise GPUSelectionError('Dedicated memory for the selected GPU is unavailable.')
            if not memory.total or memory.free > memory.total:
                raise GPUSelectionError('NVIDIA returned invalid dedicated memory figures.')
            return dict(total=int(memory.total), free=int(memory.free), used=int(memory.used), uuid=selected['uuid'])
        finally:
            nvml.nvmlShutdown()
    except (OSError, AttributeError) as exc:
        raise GPUSelectionError('NVIDIA memory monitoring is unavailable.') from exc
