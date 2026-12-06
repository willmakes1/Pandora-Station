"""Process-RAM SHA256 memoization for unchanged local model files.

Every request opens/stats the actual file. Only the digest is cached, never model
weights. Cache entries expire when file identity, size or write/change timestamps
change. This avoids repeatedly scanning multi-GB weights for status displays.
"""
from collections import OrderedDict
import hashlib
import os
from pathlib import Path
import threading

_LOCK = threading.RLock()
_CACHE = OrderedDict()
_MAX_ENTRIES = 64
_STATS = {'hash_reads': 0, 'hash_bytes': 0, 'cache_hits': 0}


def _stat_identity(value):
    # Windows fstat/path.stat disagree about ctime on some Python versions;
    # use the handle's explicit ChangeTime there instead of comparing creation
    # time with last-change time. POSIX ctime is the actual metadata-change time.
    return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, (value.st_ctime_ns if os.name != 'nt' else 0)


def _change_stamp(stream):
    if os.name != 'nt':
        return os.fstat(stream.fileno()).st_ctime_ns
    # Windows st_ctime can be creation time. NTFS ChangeTime also notices
    # same-length edits whose LastWriteTime is subsequently restored.
    import ctypes
    import msvcrt
    class BasicInfo(ctypes.Structure):
        _fields_ = [('creation', ctypes.c_longlong), ('access', ctypes.c_longlong),
                    ('write', ctypes.c_longlong), ('change', ctypes.c_longlong),
                    ('attributes', ctypes.c_uint32)]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    query = kernel.GetFileInformationByHandleEx
    query.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
    query.restype = ctypes.c_int
    info = BasicInfo()
    if not query(msvcrt.get_osfhandle(stream.fileno()), 0, ctypes.byref(info), ctypes.sizeof(info)):
        return None  # Unsupported metadata: hash normally, but never memoize.
    return info.change


def model_file_identity(path, *, force=False):
    """Return actual SHA256; force=True explicitly bypasses RAM memoization.

    This cache is not a defense against a privileged process forging filesystem
    metadata. Registered model files remain outside Harley's writable sandbox.
    No persistent cache, disk lock, model loading or model-file write occurs.
    """
    path = Path(path).expanduser().resolve(strict=True)
    with path.open('rb') as stream:
        before = _stat_identity(os.fstat(stream.fileno()))
        change = _change_stamp(stream)
        key = (str(path), before, change)
        with _LOCK:
            digest = None if force or change is None else _CACHE.get(key)
            cached = digest is not None
            if not cached:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                _STATS['hash_reads'] += 1
                _STATS['hash_bytes'] += before[2]
            # Bind the digest both to this open file and the current pathname.
            if (_stat_identity(os.fstat(stream.fileno())) != before or _change_stamp(stream) != change
                    or _stat_identity(path.stat()) != before):
                _CACHE.pop(key, None)
                raise ValueError('Model file changed during its SHA256 identity check; retry with the stable file.')
            if cached:
                _CACHE.move_to_end(key)
                _STATS['cache_hits'] += 1
            elif change is not None:
                _CACHE[key] = digest
                _CACHE.move_to_end(key)
                while len(_CACHE) > _MAX_ENTRIES:
                    _CACHE.popitem(last=False)
    return {'path': str(path), 'sha256': digest, 'size_bytes': before[2],
            'sha256_cached': cached, 'sha256_source': 'actual_file_sha256_stat_bound_ram_cache'}


def identity_cache_stats():
    """Small in-RAM diagnostics; hash_bytes are logical reads, not physical I/O."""
    with _LOCK:
        return dict(_STATS, entries=len(_CACHE))
