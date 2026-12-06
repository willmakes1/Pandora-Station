"""A conservative application budget, not an operating-system disk quota.

Only a background filesystem inventory observes external writers. Cached models
are counted when within the configured root, never changed or deleted. Multiple
hardlinks to one file count once; independent copies still count separately. Callers
reserve an upper bound BEFORE an autonomous write and commit its actual added
bytes afterwards; they must stop writes at that bound. Metadata is a bounded,
fixed local file and is exempt from reservations and inventory.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import stat
import threading
import time
import uuid

from .config import DATA

DEFAULT_QUOTA_BYTES = 400_000_000_000
MAX_METADATA_BYTES = 65_536
MAX_RESERVATIONS = 256


class StorageBudgetError(RuntimeError):
    pass


def _bytes(value, name, *, zero=True):
    if type(value) is not int or value < (0 if zero else 1):
        raise ValueError(f"{name} must be a {'nonnegative' if zero else 'positive'} integer.")
    return value


def _reparse(info):
    return stat.S_ISLNK(info.st_mode) or bool(getattr(info, "st_file_attributes", 0) & 0x400)


def _network_path(path):
    text = str(path)
    if text.startswith(("\\\\", "//")):
        return True
    if os.name == "nt":
        import ctypes
        drive = path.anchor
        if drive:
            get_type = ctypes.windll.kernel32.GetDriveTypeW
            get_type.argtypes = [ctypes.c_wchar_p]
            get_type.restype = ctypes.c_uint
            return get_type(drive) == 4  # DRIVE_REMOTE, including mapped drives.
    return False


@dataclass(frozen=True)
class _Reservation:
    maximum: int
    created: float
    restored: bool = False


class StorageBudget:
    def __init__(self, root, *, quota_bytes=DEFAULT_QUOTA_BYTES,
                 metadata_path=None, scan_interval_seconds=900, clock=time.time):
        self.root = Path(root).expanduser().absolute()
        self.quota_bytes = _bytes(quota_bytes, "quota_bytes", zero=False)
        if type(scan_interval_seconds) not in (int, float) or not 1 <= scan_interval_seconds <= 86400:
            raise ValueError("scan_interval_seconds must be between 1 and 86400.")
        self.scan_interval_seconds = float(scan_interval_seconds)
        self.stale_after_seconds = 2*self.scan_interval_seconds+30
        self.metadata_path = Path(metadata_path or DATA/"storage_budget.json").expanduser().absolute()
        self._temporary_path = self.metadata_path.with_name(self.metadata_path.name+".tmp")
        self._excluded = {os.path.normcase(str(p)) for p in (self.metadata_path, self._temporary_path)}
        self._clock = clock
        self._lock = threading.RLock()
        self._scan_lock = threading.Lock()
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread = None
        self._used = 0
        self._known = False
        self._last_scan = None
        self._scan_started = None
        self._scanning = False
        self._scan_commits = 0
        self._reservations = {}
        self._error = "Inventory pending."
        self._skipped = 0
        self._overrun = 0
        self._load()

    def _load(self):
        try:
            with self.metadata_path.open("r", encoding="utf-8") as stream:
                data = json.loads(stream.read(MAX_METADATA_BYTES+1))
                if stream.tell() > MAX_METADATA_BYTES:
                    raise ValueError("Oversized budget metadata.")
            if data.get("version") != 1 or os.path.normcase(data.get("root", "")) != os.path.normcase(str(self.root)):
                return
            saved = data.get("reservations", {})
            if not isinstance(saved, dict) or len(saved) > MAX_RESERVATIONS:
                raise ValueError("Invalid saved reservations.")
            for token, row in saved.items():
                if not isinstance(token, str) or len(token) != 32 or any(c not in "0123456789abcdef" for c in token):
                    raise ValueError("Invalid reservation identifier.")
                maximum = _bytes(row["maximum"], "saved reservation", zero=False)
                self._reservations[token] = _Reservation(maximum, float(row["created"]), True)
            # Saved counts are advisory until the startup inventory finishes.
            self._used = _bytes(data.get("used_bytes", 0), "saved used bytes")
            self._last_scan = data.get("last_scan")
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, OverflowError, AttributeError):
            self._reservations.clear()
            self._used = 0
            self._last_scan = None
            self._error = "Budget metadata unavailable; fresh inventory required."

    def _persist_locked(self):
        payload = {"version": 1, "root": str(self.root), "quota_bytes": self.quota_bytes,
                   "used_bytes": self._used, "last_scan": self._last_scan,
                   "reservations": {token: {"maximum": row.maximum, "created": row.created}
                                    for token, row in self._reservations.items()}}
        encoded = json.dumps(payload, separators=(",", ":"), allow_nan=False)
        if len(encoded.encode("utf-8")) > MAX_METADATA_BYTES:
            raise StorageBudgetError("Storage budget metadata is full.")
        try:
            self.metadata_path.parent.mkdir(parents=True, exist_ok=True)
            self._temporary_path.write_text(encoded, encoding="utf-8")
            self._temporary_path.replace(self.metadata_path)
        except OSError as exc:
            self._known = False
            self._error = "Storage budget metadata could not be saved."
            raise StorageBudgetError(self._error) from exc

    def _stale_locked(self):
        return (not self._known or self._last_scan is None or
                self._clock()-self._last_scan > self.stale_after_seconds or self._clock() < self._last_scan)

    def snapshot(self):
        with self._lock:
            reserved = sum(row.maximum for row in self._reservations.values())
            stale = self._stale_locked()
            return {"root": str(self.root), "quota_bytes": self.quota_bytes,
                    "used_bytes": self._used if self._known else None,
                    "remaining_bytes": max(0, self.quota_bytes-self._used-reserved) if not stale else 0,
                    "reserved_bytes": reserved, "reservation_count": len(self._reservations),
                    "restored_reservation_count": sum(row.restored for row in self._reservations.values()),
                    "last_scan": self._last_scan, "scanning": self._scanning, "stale": stale,
                    "known": self._known, "error": self._error, "skipped_links": self._skipped,
                    "overrun_bytes": self._overrun, "enforcement": "application_budget_not_os_quota"}

    def reserve(self, max_bytes):
        maximum = _bytes(max_bytes, "max_bytes", zero=False)
        with self._lock:
            if self._stale_locked():
                raise StorageBudgetError("Storage inventory is unknown or stale; autonomous writes are paused.")
            if len(self._reservations) >= MAX_RESERVATIONS:
                raise StorageBudgetError("Too many outstanding storage reservations.")
            if self._used+sum(row.maximum for row in self._reservations.values())+maximum > self.quota_bytes:
                raise StorageBudgetError("The storage budget cannot fit this write.")
            token = uuid.uuid4().hex
            self._reservations[token] = _Reservation(maximum, self._clock())
            try:
                self._persist_locked()
            except BaseException:
                self._reservations.pop(token, None)
                raise
            return token

    def commit(self, token, actual_bytes):
        """Account actual growth even on a caller overrun; never hide written bytes."""
        actual = _bytes(actual_bytes, "actual_bytes")
        with self._lock:
            reservation = self._reservations.pop(token, None)
            if reservation is None:
                raise StorageBudgetError("Unknown or already completed storage reservation.")
            self._used += actual
            if self._scanning:
                # A non-atomic directory scan might have missed this write. Count
                # it again conservatively; the next stable scan reconciles it.
                self._scan_commits += actual
            overrun = max(0, actual-reservation.maximum)
            self._overrun += overrun
            try:
                self._persist_locked()
            except BaseException:
                # Keep a retryable reservation covering all written bytes. The
                # failed metadata write must not lose the caller's allocation.
                self._used -= actual
                if self._scanning:
                    self._scan_commits -= actual
                self._overrun -= overrun
                self._reservations[token] = _Reservation(max(reservation.maximum, actual), reservation.created, reservation.restored)
                raise
            return self.snapshot()

    def release(self, token):
        """Cancel an unwritten allocation. Partial writes must be committed first."""
        with self._lock:
            reservation = self._reservations.pop(token, None)
            if reservation is None:
                return False
            try:
                self._persist_locked()
            except BaseException:
                self._reservations[token] = reservation
                raise
            return True

    def _inventory(self):
        if _network_path(self.root):
            raise StorageBudgetError("Network roots are outside the local storage budget.")
        for ancestor in (self.root, *self.root.parents):
            if _reparse(ancestor.lstat()):
                raise StorageBudgetError("Linked or junction roots are outside the storage budget.")
        if not self.root.is_dir():
            raise StorageBudgetError("The storage root is not a directory.")
        total, skipped = 0, 0
        # Identity is scoped to a volume, not a pathname. Keep the largest
        # observed size if an external writer changes a shared file mid-scan.
        file_sizes = {}
        pending = [self.root]
        while pending:
            if self._stop.is_set():
                raise InterruptedError("Inventory stopped.")
            folder = pending.pop()
            try:
                if _reparse(folder.lstat()):
                    skipped += 1
                    continue
                with os.scandir(folder) as entries:
                    for entry in entries:
                        if self._stop.is_set():
                            raise InterruptedError("Inventory stopped.")
                        if os.path.normcase(str(Path(entry.path).absolute())) in self._excluded:
                            continue
                        try:
                            info = entry.stat(follow_symlinks=False)
                            # Windows DirEntry.stat() can report zero identity
                            # fields. A real stat supplies its volume/file ID;
                            # never deduplicate unrelated files under (0, 0).
                            if (stat.S_ISREG(info.st_mode) and
                                    not (getattr(info, "st_ino", 0) and getattr(info, "st_dev", 0))):
                                info = os.stat(entry.path, follow_symlinks=False)
                        except FileNotFoundError:
                            continue  # Concurrent temporary-file cleanup.
                        if _reparse(info):
                            skipped += 1
                        elif stat.S_ISDIR(info.st_mode):
                            pending.append(Path(entry.path))
                        elif stat.S_ISREG(info.st_mode):
                            inode, device = getattr(info, "st_ino", 0), getattr(info, "st_dev", 0)
                            if inode and device:
                                identity = (device, inode)
                                previous = file_sizes.get(identity, 0)
                                total += max(0, info.st_size - previous)
                                file_sizes[identity] = max(previous, info.st_size)
                            else:
                                # Unknown identity: overcounting aliases is safer
                                # than accidentally granting space for other files.
                                total += info.st_size
            except FileNotFoundError:
                continue
        return total, skipped

    def scan_now(self):
        """Blocking inventory for a worker/test, never a UI or inference thread."""
        with self._scan_lock:
            with self._lock:
                self._scanning = True
                self._scan_started = self._clock()
                self._scan_commits = 0
            try:
                observed, skipped = self._inventory()
                with self._lock:
                    self._used = observed+self._scan_commits
                    self._skipped = skipped
                    # Old-process allocations cannot still produce writes here;
                    # their actual files were counted above. Resume gets a new token.
                    self._reservations = {t:r for t,r in self._reservations.items() if not r.restored}
                    self._known = True
                    self._last_scan = self._clock()
                    self._error = ""
                    self._persist_locked()
            except (OSError, StorageBudgetError) as exc:
                with self._lock:
                    if not self._stop.is_set():
                        self._known = False
                        self._error = str(exc)[:400]
            finally:
                with self._lock:
                    self._scanning = False
                    self._scan_started = None
                    self._scan_commits = 0
            return self.snapshot()

    def start(self):
        with self._lock:
            if self._thread and self._thread.is_alive():
                return
            self._stop.clear()
            self._wake.clear()
            self._thread = threading.Thread(target=self._run, name="PandoraStorageInventory", daemon=True)
            self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            self.scan_now()
            self._wake.wait(self.scan_interval_seconds)
            self._wake.clear()

    def request_scan(self):
        """Wake the same background inventory worker; no additional scanners."""
        self.start()
        self._wake.set()

    def stop(self, timeout=2):
        self._stop.set()
        self._wake.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)
