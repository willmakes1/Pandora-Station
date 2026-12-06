"""User-only, fixed-path recovery with verified backups and explicit lifecycle gates.

The controller pauses/drains all writers and closes every MemoryStore before
calling a mutation. This service never handles model-generated action parameters,
downloads models, touches media/assets, or chooses paths from saved settings.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from functools import wraps
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import uuid

from .config import DATA, DEFAULTS
from .owned_trash import _clean
from .ram_memory import checkpoint_root_for, rebind_backup_identity_after_restore, checkpoint_maintenance
from .storage_budget import DEFAULT_QUOTA_BYTES

BEHAVIOR_KEYS = frozenset({
    "user_title", "persona_name", "traits", "voice_description", "portrayal",
    "system_prompt_override_enabled", "system_prompt_override", "voice_prompt_override_enabled", "voice_prompt_override",
    "cosyvoice_prompt_prefix", "persona_sliders", "voice_sliders",
    "image_use_agent_prompt", "image_prompt_instruction", "memory_context_enabled", "memory_history_enabled",
    "memory_instruction", "reflection_instruction", "reflection_idle_seconds", "reflection_interval_seconds",
    "reflection_max_cycles_per_hour", "reflection_max_images_per_hour", "avatar_instruction",
})
GRAPH_FILES = tuple("memory/pandora.kuzu" + suffix for suffix in ("", ".wal", ".shadow", ".lock", ".tmp", ".wal.tmp", ".shadow.tmp"))
FIXED_FILES = ("settings.json", "self_style.json", "memory/character_state.json", *GRAPH_FILES)
MAX_SNAPSHOT_BYTES = DEFAULT_QUOTA_BYTES
RAM_PREFIX = 'memory/ram_checkpoints/pandora.kuzu/'
EXTRA_RESERVE_BYTES = 64 * 1024**2
_BACKUP_ID = re.compile(r"[0-9]{8}T[0-9]{12}-[a-f0-9]{8}\Z")
_SHA = re.compile(r"[a-f0-9]{64}\Z")


class RecoveryError(RuntimeError):
    def __init__(self, message, *, backup_id=None, backup_path=None, added_bytes=0):
        super().__init__(message)
        self.backup_id = backup_id
        self.backup_path = backup_path
        self.added_bytes = added_bytes


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _encoded(value):
    try: data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    except (TypeError, ValueError, OverflowError, UnicodeError, RecursionError) as exc:
        raise RecoveryError("Recovery settings must be bounded finite JSON.") from exc
    if len(data) > 512 * 1024: raise RecoveryError("Recovery metadata exceeds 512 KiB.")
    return data


def _hash(path):
    path = _clean(path, directory=False)
    size = path.stat().st_size
    if size > MAX_SNAPSHOT_BYTES: raise RecoveryError("Recovery file exceeds the project storage allowance.")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""): digest.update(chunk)
    return {"size": size, "sha256": digest.hexdigest()}


def _write_json(path, value):
    path = _clean(path, directory=False); data = _encoded(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _clean(path.with_name(path.name + ".recovery-" + uuid.uuid4().hex), directory=False)
    with temporary.open("xb") as stream:
        stream.write(data); stream.flush(); os.fsync(stream.fileno())
    _clean(path, directory=False)
    os.replace(temporary, path)


def _read_json(path):
    path = _clean(path, directory=False)
    if path.stat().st_size > 512 * 1024: raise RecoveryError("Recovery metadata exceeds 512 KiB.")
    try: return json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeError, RecursionError) as exc: raise RecoveryError("Invalid recovery metadata.") from exc


def _user(source):
    if source != "user": raise RecoveryError("Recovery requires an explicit user action.")


def _recovery_path(relative):
    if relative in FIXED_FILES:
        return True
    if not isinstance(relative, str) or not relative.startswith(RAM_PREFIX) or '\\' in relative:
        return False
    suffix = relative[len(RAM_PREFIX):]
    parts = PurePosixPath(suffix).parts
    if suffix != PurePosixPath(suffix).as_posix() or '..' in parts:
        return False
    if parts in {('current.json',), ('current.json.tmp',)}:
        return True
    return (len(parts) == 2 and re.fullmatch(r'[0-9a-f]{32}', parts[0]) is not None
            and (parts[1] in {'schema.cypher','copy.cypher','index.cypher'} or parts[1].endswith('.parquet')))


def _exclusive_checkpoint_recovery(method):
    @wraps(method)
    def exclusive(self, *args, **kwargs):
        # Check user/lifecycle authorization before creating even a lock file.
        self._guard(kwargs.get('source','user'), kwargs.get('idle_paused',False), kwargs.get('workers_stopped',False))
        with checkpoint_maintenance(self.graph_path):
            return method(self, *args, **kwargs)
    return exclusive


def _close_recovery_store(store):
    try:
        store.close()
    except Exception:
        # This graph contains only the attempted recovery changes. Its verified
        # original is archived, and normal writers were drained before entry.
        # Release temporary RAM before rollback, never leave it in the registry
        # over restored files. Normal shutdown deliberately retains dirty RAM.
        store._discard_failed_recovery()
        raise


def _behavior(settings):
    if not isinstance(settings, dict): raise RecoveryError("Settings must be an object.")
    _encoded(settings)
    values = {key: deepcopy(settings.get(key, DEFAULTS[key])) for key in BEHAVIOR_KEYS}
    for key, value in values.items():
        expected = DEFAULTS[key]
        if isinstance(expected, bool): valid = type(value) is bool
        elif isinstance(expected, str): valid = isinstance(value, str) and len(value) <= 50_000
        elif isinstance(expected, dict):
            valid = (isinstance(value, dict) and set(value) == set(expected) and
                     all(type(number) is int and 0 <= number <= 100 for number in value.values()))
        else: valid = type(value) in (int, float) and 0 <= value <= 1_000_000
        if not valid: raise RecoveryError("Invalid baseline behavior field: " + key)
    return values


class RecoveryService:
    def __init__(self, data_root=None):
        self.data = _clean(data_root if data_root is not None else DATA, directory=True)
        self.folder = _clean(self.data / "recovery", directory=True)
        self.backups = _clean(self.folder / "backups", directory=True)
        self.baseline_path = _clean(self.folder / "baseline.json", directory=False)
        self.graph_path = self.data / "memory/pandora.kuzu"

    def _path(self, relative):
        if not _recovery_path(relative): raise RecoveryError("Unexpected recovery file.")
        return _clean(self.data / relative, directory=False)

    def _ram_mode(self):
        return (checkpoint_root_for(self.graph_path) / 'current.json').is_file()

    def _guard(self, source, idle_paused, workers_stopped):
        from .memory import _REGISTRY, _REGISTRY_LOCK
        _user(source)
        if idle_paused is not True or workers_stopped is not True:
            raise RecoveryError("Pause idle activity and drain all workers before recovery.")
        _clean(self.data, directory=True)
        with _REGISTRY_LOCK:
            key = os.path.normcase(str(self.graph_path.resolve()))
            graph = _REGISTRY.get(key)
            if graph is not None and graph.references:
                raise RecoveryError("Close every MemoryStore for this graph before recovery.")

    def _files(self):
        memory = _clean(self.data / "memory", directory=True)
        if memory.exists():
            for path in memory.glob("pandora.kuzu*"):
                if "memory/" + path.name not in GRAPH_FILES:
                    raise RecoveryError("Unrecognized graph companion must be reviewed before recovery: " + path.name)
        result = {}
        for relative in FIXED_FILES:
            path = self._path(relative)
            result[relative] = path.stat().st_size if path.exists() else None
        checkpoints = _clean(checkpoint_root_for(self.graph_path), directory=True)
        if checkpoints.exists():
            for path in checkpoints.rglob('*'):
                path = _clean(path)
                if path.is_file():
                    relative = path.relative_to(self.data).as_posix()
                    if relative == RAM_PREFIX + 'writer.lock':
                        continue  # OS lease is not persistent graph data.
                    if not _recovery_path(relative):
                        raise RecoveryError('Unrecognized RAM checkpoint companion: ' + relative)
                    result[relative] = path.stat().st_size
        if sum(size or 0 for size in result.values()) > MAX_SNAPSHOT_BYTES:
            raise RecoveryError("Recovery snapshot exceeds the project storage allowance.")
        return result

    def estimate_bytes(self):
        """Conservative added-byte reservation; reads fixed paths only."""
        return 2 * sum(size or 0 for size in self._files().values()) + EXTRA_RESERVE_BYTES

    def ensure_baseline(self, settings, *, source="user"):
        """Capture once, explicitly, before autonomous changes are enabled."""
        _user(source)
        if self.baseline_path.exists(): return self._baseline()
        payload = {"schema_version": 1, "created_at": _now(), "behavior": _behavior(settings)}
        record = payload | {"sha256": hashlib.sha256(_encoded(payload)).hexdigest()}
        _write_json(self.baseline_path, record)
        return self._baseline()

    def _baseline(self):
        if not self.baseline_path.exists(): raise RecoveryError("A known-good baseline has not been captured yet.")
        record = _read_json(self.baseline_path)
        if not isinstance(record, dict) or set(record) != {"schema_version", "created_at", "behavior", "sha256"} or record["schema_version"] != 1:
            raise RecoveryError("Invalid behavior baseline.")
        if not isinstance(record["behavior"], dict) or set(record["behavior"]) != BEHAVIOR_KEYS:
            raise RecoveryError("Baseline behavior fields do not match this recovery schema.")
        if _behavior(record["behavior"]) != record["behavior"]:
            raise RecoveryError("Invalid baseline behavior values.")
        payload = {key: value for key, value in record.items() if key != "sha256"}
        if hashlib.sha256(_encoded(payload)).hexdigest() != record["sha256"]:
            raise RecoveryError("Behavior baseline failed its integrity check.")
        return record

    def _copy(self, source, destination):
        before = _hash(source); destination = _clean(destination, directory=False)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists(): raise RecoveryError("Recovery refuses to overwrite an archive file.")
        shutil.copyfile(source, destination)
        if _hash(destination) != before or _hash(source) != before:
            raise RecoveryError("Recovery copy failed verification or its source changed.")
        return before

    def _snapshot(self, mode, settings):
        files = self._files(); size = sum(number or 0 for number in files.values())
        self.data.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.data).free < size * 2 + EXTRA_RESERVE_BYTES:
            raise RecoveryError("Not enough free disk space for a verified backup and rollback.")
        identifier = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + "-" + uuid.uuid4().hex[:8]
        folder = _clean(self.backups / identifier, directory=True); folder.mkdir(parents=True, exist_ok=False)
        try:
            records = {}
            for relative, file_size in files.items():
                records[relative] = {"exists": False} if file_size is None else {"exists": True, **self._copy(self._path(relative), folder / "snapshot" / relative)}
            _write_json(folder / "requested_settings.json", settings)
            manifest = {"schema_version": 1, "mode": mode, "created_at": _now(), "files": records,
                        "requested_settings": _hash(folder / "requested_settings.json")}
            _write_json(folder / "manifest.json", manifest)
            self.verify_backup(identifier)
        except Exception as exc:
            raise RecoveryError("Backup failed before changing live data: " + str(exc), backup_id=identifier,
                                backup_path=str(folder), added_bytes=self._archive_size(folder)) from exc
        return identifier, folder, size

    def verify_backup(self, backup_id):
        if not isinstance(backup_id, str) or not _BACKUP_ID.fullmatch(backup_id): raise RecoveryError("Invalid recovery backup identifier.")
        folder = _clean(self.backups / backup_id, directory=True)
        manifest = _read_json(folder / "manifest.json")
        if not isinstance(manifest, dict) or set(manifest) != {"schema_version", "mode", "created_at", "files", "requested_settings"} or manifest["schema_version"] != 1 or manifest["mode"] not in {"behavior", "memory"}:
            raise RecoveryError("Invalid backup manifest.")
        if (not isinstance(manifest['files'], dict) or not set(FIXED_FILES) <= set(manifest['files'])
                or any(not _recovery_path(relative) for relative in manifest['files'])):
            raise RecoveryError('Backup contains unexpected paths.')
        for relative, record in manifest["files"].items():
            if record == {"exists": False}: continue
            if not isinstance(record, dict) or set(record) != {"exists", "size", "sha256"} or record["exists"] is not True or type(record["size"]) is not int or not 0 <= record["size"] <= MAX_SNAPSHOT_BYTES or not isinstance(record["sha256"], str) or not _SHA.fullmatch(record["sha256"]):
                raise RecoveryError("Invalid backup file metadata.")
            if _hash(folder / "snapshot" / relative) != {"size": record["size"], "sha256": record["sha256"]}:
                raise RecoveryError("Backup file failed its integrity check: " + relative)
        if _hash(folder / "requested_settings.json") != manifest["requested_settings"]:
            raise RecoveryError("Backup settings failed their integrity check.")
        return manifest

    def _archive_size(self, folder):
        total = 0
        for path in folder.rglob("*"):
            path = _clean(path)
            if path.is_file(): total += path.stat().st_size
        return total

    def _restore_graph_behavior(self):
        from .memory import MemoryStore, _rows
        store = MemoryStore(self.graph_path, owned_data_root=self.data, ram_mode=self._ram_mode())
        disabled = cancelled = 0
        try:
            with store._operation() as conn:
                rows = _rows(conn, "MATCH (s:LocalSkill) WHERE s.enabled=true AND NOT EXISTS { MATCH (t:TrashEntry) WHERE t.kind='skill' AND t.item_id=s.id AND t.state<>'restored' } RETURN s.id AS id,s.current_revision AS revision LIMIT 1001")
            if len(rows) > 1000: raise RecoveryError("Too many active skills for one bounded behavior restoration.")
            for row in rows:
                store.set_skill_enabled(row["id"], False, expected_revision=row["revision"], source="user"); disabled += 1
            with store._operation() as conn:
                pending = _rows(conn, "MATCH (a:Activity) WHERE a.status='running' OR a.status='paused' RETURN a.id AS id LIMIT 1001")
            if len(pending) > 1000: raise RecoveryError("Too many queued activities for one bounded behavior restoration.")
            import time
            for row in pending:
                store.transition_activity(row["id"], now=time.time(), status="cancelled", reason="User restored behavior; prior queued work is retained as cancelled history.")
                cancelled += 1
            store.reset_agenda(source="user")
        finally: _close_recovery_store(store)
        return disabled, cancelled

    def _clear_style(self):
        from .self_controls import _empty_record
        value = _empty_record(); value.update(source="user", updated_at=_now())
        _write_json(self._path("self_style.json"), value)

    def _reset_state(self):
        from .character_state import DEFAULT_STATE
        _write_json(self._path("memory/character_state.json"), dict(DEFAULT_STATE, last_event="reset", updated_at=_now()))

    @_exclusive_checkpoint_recovery
    def _operate(self, mode, current_settings, *, source, idle_paused, workers_stopped):
        self._guard(source, idle_paused, workers_stopped)
        from .relationship_migration import retire_saved_preferences, sanitize_value
        retire_saved_preferences(self.data)
        current_settings = sanitize_value(current_settings)
        if not isinstance(current_settings, dict): raise RecoveryError("Current settings must be an object.")
        _encoded(current_settings)
        baseline = self._baseline()["behavior"] if mode == "behavior" else None
        # Initialization is application configuration, not learned memory. Keep
        # its exact original/current records when replacing the learned graph.
        preserved_config = []
        ram_mode = self._ram_mode()
        if mode == 'memory':
            from .config_mirror import load_preserved_config_artifacts
            preserved_config = load_preserved_config_artifacts(self.data)
        identifier, folder, before_size = self._snapshot(mode, current_settings)
        settings = deepcopy(current_settings); settings["reflection_enabled"] = False
        disabled = cancelled = 0
        try:
            if mode == "behavior":
                settings.update(deepcopy(baseline)); settings["reflection_enabled"] = False
                disabled, cancelled = self._restore_graph_behavior()
                self._clear_style()
            else:
                ram_files = tuple(relative for relative in self._files() if relative.startswith(RAM_PREFIX))
                for relative in (*GRAPH_FILES, 'memory/character_state.json', *ram_files):
                    path = self._path(relative)
                    if path.exists():
                        target = _clean(folder / "retired" / relative, directory=False); target.parent.mkdir(parents=True, exist_ok=True)
                        os.rename(path, target)
                for key in ("primary_speaker_id", "active_speaker_id", "active_speaker_source"): settings.pop(key, None)
                if preserved_config:
                    from .memory import MemoryStore
                    fresh = MemoryStore(self._path('memory/pandora.kuzu'), owned_data_root=self.data, ram_mode=ram_mode)
                    try:
                        fresh.import_config_artifacts(preserved_config)
                    finally:
                        _close_recovery_store(fresh)
            self._reset_state()
            _write_json(self._path("settings.json"), settings)
        except BaseException as exc:
            try: self.rollback(identifier, source="user", idle_paused=True, workers_stopped=True)
            except Exception as rollback_error:
                raise RecoveryError(f"Recovery failed and automatic rollback needs attention. Verified backup: {folder}. Rollback: {rollback_error}", backup_id=identifier, backup_path=str(folder), added_bytes=self._archive_size(folder)) from exc
            raise RecoveryError(f"Recovery failed; original files were restored. Backup: {folder}", backup_id=identifier, backup_path=str(folder), added_bytes=self._archive_size(folder)) from exc
        after_size = sum(size or 0 for size in self._files().values())
        return {"settings": settings, "backup_id": identifier, "backup_path": str(folder), "mode": mode,
                "added_bytes": max(0, self._archive_size(folder) + after_size - before_size),
                "preserved_config_records": len(preserved_config),
                "disabled_skills": disabled, "cancelled_activities": cancelled}

    def restore_behavior(self, current_settings, *, source="user", idle_paused=False, workers_stopped=False):
        return self._operate("behavior", current_settings, source=source, idle_paused=idle_paused, workers_stopped=workers_stopped)

    def reset_memories(self, current_settings, *, source="user", idle_paused=False, workers_stopped=False):
        return self._operate("memory", current_settings, source=source, idle_paused=idle_paused, workers_stopped=workers_stopped)

    @_exclusive_checkpoint_recovery
    def rollback(self, backup_id, *, source="user", idle_paused=False, workers_stopped=False):
        self._guard(source, idle_paused, workers_stopped)
        manifest = self.verify_backup(backup_id); folder = self.backups / backup_id
        failed = _clean(folder / "failed" / uuid.uuid4().hex, directory=True)
        # Retire new RAM generations too, even if they did not exist in the
        # selected backup; leaving their pointer could resurrect reset memory.
        for relative in sorted(set(self._files()) | set(manifest['files'])):
            record = manifest['files'].get(relative, {'exists': False})
            live = self._path(relative)
            if live.exists():
                saved = _clean(failed / relative, directory=False); saved.parent.mkdir(parents=True, exist_ok=True)
                os.rename(live, saved)
            if record["exists"]:
                self._copy(folder / "snapshot" / relative, live)
        rebind_backup_identity_after_restore(self.graph_path)
        from .relationship_migration import retire_saved_preferences, sanitize_value
        retire_saved_preferences(self.data)
        return {"settings": sanitize_value(_read_json(folder / "requested_settings.json")), "backup_id": backup_id,
                "backup_path": str(folder), "mode": "rollback", "added_bytes": self._archive_size(folder)}
