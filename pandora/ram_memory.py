"""RAM-resident Kuzu with atomic, versioned logical checkpoints.

No application graph source is imported as Python. The old disk database is
opened read-only once and retained unchanged as a migration backup. Checkpoints
use Kuzu's public Parquet EXPORT/IMPORT DATABASE interface, not private pages.
Committed RAM transactions after the last successful checkpoint can be lost on
process/power failure. Call checkpoint before external effects and on shutdown.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import threading
import time
import uuid


class RamCheckpointError(RuntimeError):
    pass


_maintenance = threading.local()


class _WriterLease:
    """OS-held writer exclusion survives crashes without stale PID guessing."""
    def __init__(self, root):
        self.stream = None
        for ancestor in (root, *root.parents):
            if _linked(ancestor):
                raise RamCheckpointError('RAM writer lease paths cannot use links/junctions.')
        root.mkdir(parents=True, exist_ok=True)
        target = root / 'writer.lock'
        if _linked(target):
            raise RamCheckpointError('RAM writer lock cannot be a link.')
        stream = target.open('a+b')
        try:
            if stream.seek(0, os.SEEK_END) == 0:
                stream.write(b'\0'); stream.flush()
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.stream = stream
        except OSError as exc:
            stream.close()
            raise RamCheckpointError('Another RAM graph writer is open; close it before opening or recovering this graph.') from exc

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None


@contextmanager
def checkpoint_maintenance(path):
    """Hold the same writer lease throughout a user-only reset/rollback.

    Recovery may temporarily open a MemoryStore on this thread; that store
    borrows this lease instead of reacquiring it. Other processes cannot race
    a reset by opening the old generation or publishing a new one midway.
    """
    root = checkpoint_root_for(path)
    key = str(root.resolve())
    current = getattr(_maintenance, 'leases', {})
    if key in current:
        yield
        return
    lease = _WriterLease(root)
    previous = current
    _maintenance.leases = {**current, key: lease}
    try:
        yield
    finally:
        _maintenance.leases = previous
        lease.close()


def checkpoint_root_for(path):
    path = Path(path).absolute()
    return path.parent / 'ram_checkpoints' / path.name


def _identity(path):
    try:
        if os.name == 'nt':
            return _windows_file_identity(path)
        value = path.stat()
    except FileNotFoundError:
        return None
    return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns]


def _windows_file_identity(path):
    """Keep checkpoint identity stable across Python 3.11/3.12+ on Windows.

    Python 3.12 expanded stat's volume serial and file ID to 64/128 bits.
    Read that full native identity in every interpreter, rather than dropping
    high bits or accepting a changed backup. No file contents are read.
    """
    import ctypes
    from ctypes import wintypes
    import msvcrt

    class FileIdInfo(ctypes.Structure):
        _fields_ = [('volume', ctypes.c_uint64), ('file_id', ctypes.c_ubyte * 16)]

    query = ctypes.WinDLL('kernel32', use_last_error=True).GetFileInformationByHandleEx
    query.argtypes = (wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD)
    query.restype = wintypes.BOOL
    with Path(path).open('rb') as source:
        info = FileIdInfo()
        handle = msvcrt.get_osfhandle(source.fileno())
        if not query(handle, 18, ctypes.byref(info), ctypes.sizeof(info)):  # FileIdInfo
            raise ctypes.WinError(ctypes.get_last_error())
        value = os.fstat(source.fileno())
        return [info.volume, int.from_bytes(bytes(info.file_id), 'little'),
                value.st_size, value.st_mtime_ns]


def _linked(path):
    return path.is_symlink() or getattr(path, 'is_junction', lambda: False)()


def rebind_backup_identity_after_restore(path):
    """User-only recovery calls this after verifying/restoring every backup byte.

    A copied legacy database has a new filesystem identity even when its bytes
    match the verified archive. Do not call this to accept arbitrary live edits.
    """
    path = Path(path).absolute()
    root = checkpoint_root_for(path)
    pointer = root / 'current.json'
    if not pointer.exists():
        return
    if _linked(root) or _linked(pointer) or pointer.stat().st_size > 4*1024*1024:
        raise RamCheckpointError('Invalid restored checkpoint manifest path.')
    document = json.loads(pointer.read_text(encoding='utf8'))
    if document.get('schema_version') != 1 or document.get('database') != path.name:
        raise RamCheckpointError('Restored checkpoint manifest identity differs.')
    document['source_backup_identity'] = _identity(path)
    temporary = root / 'current.json.tmp'
    with temporary.open('w', encoding='utf8', newline='\n') as stream:
        json.dump(document, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, pointer)


class RamCheckpointStore:
    """Own one in-memory database and its checkpoints; share ``lock`` with callers."""
    def __init__(self, path, *, buffer_pool_mib=16384, interval_seconds=60,
                 status_callback=None, storage=None, startup_progress=None):
        progress = startup_progress or (lambda text: None)
        import kuzu
        if type(buffer_pool_mib) is not int or not 64 <= buffer_pool_mib <= 65536:
            raise ValueError('RAM graph pool must be 64–65536 MiB.')
        if type(interval_seconds) not in (int, float) or not .05 <= interval_seconds <= 86400:
            raise ValueError('Invalid RAM checkpoint interval.')
        self.path = Path(path).absolute()
        self.root = checkpoint_root_for(self.path)
        for ancestor in (self.root, *self.root.parents):
            if _linked(ancestor):
                raise RamCheckpointError('Checkpoint paths cannot use links/junctions.')
        self.root.mkdir(parents=True, exist_ok=True)
        borrowed = getattr(_maintenance, 'leases', {}).get(str(self.root.resolve()))
        self._writer = borrowed or _WriterLease(self.root)
        self._owns_writer = borrowed is None
        self.lock = threading.RLock()
        self.buffer_pool_mib = buffer_pool_mib
        self.interval_seconds = float(interval_seconds)
        self.status_callback, self.storage = status_callback, storage
        self._stop, self._thread = threading.Event(), None
        self._closed = False
        self._revision = self._saved_revision = 0
        self._document = None
        self._loaded = None
        self._backup_identity = _identity(self.path)
        self.last_error = ''
        self.used_fallback = False
        self.db = self.connection = None
        self._status_cache = self._status_snapshot()
        try:
            progress('Allocating the RAM knowledge graph')
            self._open_empty()
            pointer = self.root / 'current.json'
            if pointer.exists():
                if pointer.stat().st_size > 4*1024*1024:
                    raise RamCheckpointError('Checkpoint manifest is oversized.')
                document = json.loads(pointer.read_text(encoding='utf8'))
                if (document.get('schema_version') != 1 or document.get('database') != self.path.name
                        or document.get('source_backup_identity') != self._backup_identity):
                    raise RamCheckpointError('The RAM checkpoint identity or migration backup changed; explicit recovery is required.')
                failures = []
                for index, generation in enumerate((document.get('active'), document.get('previous'))):
                    if not generation:
                        continue
                    try:
                        progress('Verifying saved memory checkpoint' if index == 0 else 'Verifying the previous memory checkpoint')
                        folder = self._validate_generation(generation)
                        progress('Loading saved knowledge and memories into RAM')
                        self._import(folder)
                        self._loaded = generation
                        self._document = document
                        self._revision = self._saved_revision = generation['revision']
                        self.used_fallback = index > 0
                        if failures:
                            self.last_error = 'Recovered previous checkpoint: ' + '; '.join(failures)
                        break
                    except Exception as exc:
                        failures.append(str(exc)[:400])
                        self._close_database()
                        self._open_empty()
                if self._loaded is None:
                    raise RamCheckpointError('No valid RAM checkpoint: ' + '; '.join(failures))
            elif self.path.exists():
                progress('Migrating disk memory to a protected RAM checkpoint')
                # One read-only migration; preserve the original file exactly.
                # Large restored graphs need enough working space to export.
                # Bound this temporary reader separately from the resident RAM graph.
                disk = kuzu.Database(str(self.path), buffer_pool_size=min(self.buffer_pool_mib, 4096)*1024*1024,
                                     max_num_threads=2, read_only=True)
                source = kuzu.Connection(disk)
                try:
                    self._document = self._publish(source, revision=0)
                finally:
                    source.close(); disk.close()
                self._loaded = self._document['active']
                self._import(self._validate_generation(self._loaded))
        except BaseException:
            self._close_database()
            if self._owns_writer:
                self._writer.close()
            raise

    def _open_empty(self):
        import kuzu
        # Kuzu 0.11.3 IMPORT's parallel COPY stalls with one execution thread;
        # Pandora already uses two. Never silently fall back to disk inference.
        self.db = kuzu.Database(':memory:', buffer_pool_size=self.buffer_pool_mib*1024*1024,
                                max_num_threads=2)
        self.connection = kuzu.Connection(self.db)

    def _close_database(self):
        if self.connection is not None:
            self.connection.close(); self.connection = None
        if self.db is not None:
            self.db.close(); self.db = None

    @staticmethod
    def _execute(connection, statement):
        result = connection.execute(statement)
        result.close()

    def _import(self, folder):
        self._execute(self.connection, "IMPORT DATABASE '" + folder.as_posix().replace("'", "''") + "'")

    def _export(self, connection, folder):
        self._execute(connection, "EXPORT DATABASE '" + folder.as_posix().replace("'", "''") + "' (FORMAT='PARQUET')")

    def _generation_path(self, identifier):
        if not isinstance(identifier, str) or not re.fullmatch(r'[0-9a-f]{32}', identifier):
            raise RamCheckpointError('Invalid checkpoint generation.')
        folder = self.root / identifier
        if _linked(folder) or folder.resolve().parent != self.root.resolve():
            raise RamCheckpointError('Checkpoint generation escapes its directory.')
        return folder

    def _validate_generation(self, generation):
        import kuzu
        if (not isinstance(generation, dict) or generation.get('kuzu_version') != kuzu.__version__
                or type(generation.get('revision')) is not int or generation['revision'] < 0
                or not isinstance(generation.get('files'), dict) or not 3 <= len(generation['files']) <= 10000):
            raise RamCheckpointError('Unsupported checkpoint metadata.')
        folder = self._generation_path(generation['id'])
        if not {'schema.cypher', 'copy.cypher', 'index.cypher'} <= set(generation['files']):
            raise RamCheckpointError('Checkpoint metadata lacks Kuzu schema/copy/index files.')
        for name, expected in generation['files'].items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or '..' in relative.parts or '\\' in name or len(relative.parts) != 1:
                raise RamCheckpointError('Invalid checkpoint file path.')
            path = folder / name
            if (_linked(path) or not path.is_file() or path.stat().st_size != expected.get('bytes')
                    or not re.fullmatch(r'[0-9a-f]{64}', str(expected.get('sha256', '')))):
                raise RamCheckpointError('Checkpoint file size/path differs: ' + name)
            with path.open('rb') as stream:
                if hashlib.file_digest(stream, 'sha256').hexdigest() != expected['sha256']:
                    raise RamCheckpointError('Checkpoint checksum differs: ' + name)
        actual = {path.name for path in folder.iterdir()}
        if actual != set(generation['files']):
            raise RamCheckpointError('Checkpoint contains unrecorded files.')
        return folder

    def _publish(self, connection, revision):
        import kuzu
        identifier = uuid.uuid4().hex
        folder = self._generation_path(identifier)
        ticket = None
        # Existing activity accounting remains authoritative; when the host
        # supplies its shared budget, reserve conservatively before exporting.
        if self.storage is not None:
            previous_bytes = (self._loaded or {}).get('total_bytes', 0)
            ticket = self.storage.reserve(max(128*1024*1024, previous_bytes*3))
        try:
            self._export(connection, folder)
            files = {}
            for path in folder.iterdir():
                if _linked(path) or not path.is_file():
                    raise RamCheckpointError('Unexpected exported checkpoint entry.')
                # Windows _commit/fsync requires a writable descriptor. These
                # are newly exported owned files; no data is changed here.
                with path.open('r+b') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').hexdigest()
                    os.fsync(stream.fileno())
                files[path.name] = {'bytes': path.stat().st_size, 'sha256': digest}
            generation = {'id': identifier, 'revision': revision, 'created_at': time.time(),
                          'kuzu_version': kuzu.__version__, 'files': files,
                          'total_bytes': sum(item['bytes'] for item in files.values())}
            self._validate_generation(generation)
            document = {'schema_version': 1, 'database': self.path.name,
                        'source_backup_identity': self._backup_identity,
                        'active': generation, 'previous': self._loaded}
            temporary = self.root / 'current.json.tmp'
            with temporary.open('w', encoding='utf8', newline='\n') as stream:
                json.dump(document, stream, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
                stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, self.root / 'current.json')
            return document
        finally:
            if ticket is not None:
                growth = sum(path.stat().st_size for path in folder.iterdir() if path.is_file()) if folder.exists() else 0
                self.storage.commit(ticket, growth)

    def _prune(self):
        keep = {row['id'] for row in (self._document.get('active'), self._document.get('previous')) if row}
        for folder in self.root.iterdir():
            if not re.fullmatch(r'[0-9a-f]{32}', folder.name) or folder.name in keep:
                continue
            checked = self._generation_path(folder.name)
            # Windows-safe: resolve and validate the entire owned tree before
            # recursively deleting only obsolete generated checkpoint folders.
            if any(_linked(path) for path in checked.rglob('*')):
                raise RamCheckpointError('Obsolete checkpoint contains a link; cleanup stopped.')
            shutil.rmtree(checked)

    def mark_dirty(self):
        with self.lock:
            if self._closed:
                raise RamCheckpointError('RAM graph is closed.')
            self._revision += 1

    def status(self):
        # A GUI status poll must not wait for EXPORT/fsync under the graph lock.
        if not self.lock.acquire(blocking=False):
            return dict(self._status_cache, busy=True)
        try:
            self._status_cache = self._status_snapshot()
            return dict(self._status_cache)
        finally:
            self.lock.release()

    def _status_snapshot(self):
        return {'mode': 'ram', 'dirty': self._revision != self._saved_revision,
                    'open': not self._closed,
                    'revision': self._revision, 'checkpoint_revision': self._saved_revision,
                    'checkpoint_seconds': self.interval_seconds, 'buffer_pool_mib': self.buffer_pool_mib,
                    'checkpoint_bytes': (self._loaded or {}).get('total_bytes', 0),
                    'checkpoint_at': (self._loaded or {}).get('created_at'),
                    'used_previous_checkpoint': self.used_fallback, 'error': self.last_error,
                    'source_backup': str(self.path), 'checkpoint_directory': str(self.root), 'busy': False}

    def checkpoint(self, *, force=False):
        with self.lock:
            if self._closed:
                raise RamCheckpointError('RAM graph is closed.')
            if not force and self._document is not None and self._revision == self._saved_revision:
                return self.status()
            try:
                document = self._publish(self.connection, self._revision)
                self._document = document
                self._loaded = document['active']
                self._saved_revision = self._revision
                self.last_error = ''
                self._prune()
            except Exception as exc:
                self.last_error = str(exc)[:1000]
                raise RamCheckpointError('RAM checkpoint failed; memory remains open: ' + self.last_error) from exc
            return self.status()

    def start(self):
        with self.lock:
            if self._closed:
                raise RamCheckpointError('RAM graph is closed.')
            if self._thread is not None and self._thread.is_alive():
                return
            def work():
                while not self._stop.wait(self.interval_seconds):
                    try:
                        if self.status()['dirty']:
                            self.checkpoint()
                    except Exception:
                        pass  # Status retains the failure; do not discard RAM.
                    if self.status_callback is not None:
                        try: self.status_callback(self.status())
                        except Exception: pass
            self._thread = threading.Thread(target=work, name='Pandora RAM graph checkpoint', daemon=True)
            self._thread.start()

    def close(self):
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=30)
            if self._thread.is_alive():
                raise RamCheckpointError('Checkpoint is still running; graph remains open.')
        with self.lock:
            if self._closed:
                return
            try:
                self.checkpoint()
            except Exception:
                # Closing failed, so the caller must keep the application/RAM
                # alive. Resume periodic retries instead of abandoning them.
                self._stop.clear()
                self.start()
                raise
            self._close_database()
            if self._owns_writer:
                self._writer.close()
            self._closed = True

    def _discard_failed_recovery(self):
        """Discard only a user-recovery temporary graph before backup rollback.

        Normal application graphs own their lease and cannot use this path.
        The recovery service has already archived/verified durable originals.
        """
        lease = getattr(_maintenance, 'leases', {}).get(str(self.root.resolve()))
        if self._owns_writer or lease is not self._writer:
            raise RamCheckpointError('Only the current exclusive recovery may discard its temporary RAM graph.')
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=30)
            if self._thread.is_alive():
                raise RamCheckpointError('Recovery checkpoint is still running; backup rollback must wait.')
        with self.lock:
            self._close_database()
            self._closed = True
