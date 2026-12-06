"""Process-local reuse of an explicitly configured, installed CUDA 12 runtime."""
from __future__ import annotations

import os
from pathlib import Path


def load_cuda12(directory):
    """Return retained DLL handles; never install libraries or edit global PATH."""
    if os.name != "nt":
        return ()
    import ctypes
    path = Path(directory).expanduser().resolve(strict=True)
    if not path.is_dir():
        raise ValueError("Choose an existing CUDA 12 library directory for GPU ASR.")
    files = [path / name for name in ("cublas64_12.dll", "cublasLt64_12.dll", "cudart64_12.dll")]
    if not all(item.is_file() for item in files):
        raise ValueError("GPU ASR requires complete installed CUDA 12 libraries; select CPU or configure their directory.")
    lookup = os.add_dll_directory(str(path))
    try:
        runtime = ctypes.WinDLL(str(files[2]))
        runtime.cudaRuntimeGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
        version = ctypes.c_int()
        if runtime.cudaRuntimeGetVersion(ctypes.byref(version)) != 0 or version.value // 1000 != 12:
            raise RuntimeError("GPU ASR requires a usable CUDA 12 runtime. Select CPU or update the configured library directory.")
        cublas = ctypes.WinDLL(str(files[0]))
        cublas.cublasGetProperty.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
        major = ctypes.c_int()
        if cublas.cublasGetProperty(0, ctypes.byref(major)) != 0 or major.value != 12:
            raise RuntimeError("GPU ASR requires cuBLAS 12 in the configured directory.")
        return lookup, runtime, cublas
    except BaseException:
        lookup.close()
        raise
