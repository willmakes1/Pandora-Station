"""Bounded text workspace and Python execution inside Linux OS namespaces.

No model-provided command lines. Python sees only read-only system libraries,
an input snapshot, a fixed runner, and size-limited tmpfs mounts. Durable request
receipts, configuration, models, and credentials are outside that namespace.
"""
from __future__ import annotations

from contextlib import closing
import hashlib
import json
import math
import os
import re
from pathlib import Path, PurePosixPath
import selectors
import signal
import sqlite3
import stat
import struct
import subprocess
import sys
import sysconfig
import tempfile
import time
import uuid

try:
    from .mini_task_contract import WORKSPACE_OPERATIONS as OPERATIONS, RUN_OPERATIONS, COMBINED_RUN_OPERATIONS, relative_path, validate_mini_task, workspace_file_location, installed_helper_documentation
    from .workspace_source import script_runtime_plan, syntax_check, runtime_failure_context
    from .workspace_edits import read_lines, replace_lines, exact_edit, require_changed, source_sha256, SourceEditError, guard_source_edit
    from .cad_api_probe import error_lookup as cad_error_lookup, valid_contract, PREFIX as CAD_API_PREFIX, CONTRACT_PREFIX
    from .blender_api_probe import error_lookup as blender_error_lookup, valid_contract as valid_blender_contract, PREFIX as BLENDER_API_PREFIX, CONTRACT_PREFIX as BLENDER_CONTRACT_PREFIX
except ImportError:
    from mini_task_contract import WORKSPACE_OPERATIONS as OPERATIONS, RUN_OPERATIONS, COMBINED_RUN_OPERATIONS, relative_path, validate_mini_task, workspace_file_location, installed_helper_documentation
    from workspace_source import script_runtime_plan, syntax_check, runtime_failure_context
    from workspace_edits import read_lines, replace_lines, exact_edit, require_changed, source_sha256, SourceEditError, guard_source_edit
    from cad_api_probe import error_lookup as cad_error_lookup, valid_contract, PREFIX as CAD_API_PREFIX, CONTRACT_PREFIX
    from blender_api_probe import error_lookup as blender_error_lookup, valid_contract as valid_blender_contract, PREFIX as BLENDER_API_PREFIX, CONTRACT_PREFIX as BLENDER_CONTRACT_PREFIX

DATA_MOUNT = Path("/srv/mini-harley-data")
MAX_DATA_FILE_BYTES = 4 * 1024**3
MAX_WORKSPACE_BYTES = 16 * 1024**2
MAX_FILE_BYTES = MAX_WORKSPACE_BYTES
MAX_RECEIPT_DB_BYTES = 512 * 1024**2
MAX_OUTPUT = 16384
MAX_STRUCTURED_RECEIPT = 512 * 1024
# Diagnostic reads must not turn a failed tool into a multi-gigabyte hash pass.
# This limits only optional recovery evidence, not supported artifact sizes.
MAX_RUNTIME_RECOVERY_BYTES = 64 * 1024**2
# JSON can escape each input byte into six bytes; filenames need space too.
MAX_EXPORT = 7 * MAX_WORKSPACE_BYTES
DOCUMENT_OPERATIONS = frozenset({'document_build', 'document_edit', 'document_inspect', 'document_render', 'document_calculate'})
DOCUMENT_HELPERS = ('harley_documents.py', 'document_publications.py', 'document_spreadsheets.py', 'document_edits.py')
DOCUMENT_FIXED_HELPERS = (*DOCUMENT_HELPERS, 'document_runner.py', 'document_office.py')


class _ReceiptCapture:
    """Capture fixed-helper records independently of the rolling console tail."""
    def __init__(self, prefix):
        self.prefix = prefix.encode('ascii')
        self.pending = bytearray()
        self.overflow = False
        self.records = []
        self.error = None

    def feed(self, chunk):
        pieces = chunk.split(b'\n')
        for index, piece in enumerate(pieces):
            available = MAX_STRUCTURED_RECEIPT + len(self.prefix) - len(self.pending)
            self.pending.extend(piece[:max(0, available)])
            self.overflow |= len(piece) > available
            if index < len(pieces) - 1:
                self.finish_line()

    def finish_line(self):
        if self.pending.startswith(self.prefix):
            if self.overflow:
                self.error = 'Fixed Blender scene receipt exceeds 512 KiB; request a smaller inspection page.'
            elif len(self.records) < 2:
                try:
                    self.records.append(bytes(self.pending[len(self.prefix):]).decode('utf8'))
                except UnicodeDecodeError:
                    self.error = 'Fixed Blender scene receipt is not valid UTF-8.'
        self.pending.clear()
        self.overflow = False

# Separate fixed process: no model source imports, no scripts from the .blend.
# The parent verifies the actual file hash before/after this read-only reopen.
SCENE_READBACK_SOURCE = '''import bpy, json, sys
from collections import Counter
from pathlib import Path
path = sys.argv[1]
target = Path('/data') / path
bpy.ops.wm.open_mainfile(filepath=str(target), load_ui=False, use_scripts=False)
objects = list(bpy.context.scene.objects)
meshes = sorted((obj for obj in objects if obj.type == 'MESH'), key=lambda obj: -len(obj.data.vertices))
print('PANDORA_SAVED_SCENE=' + json.dumps({
    'path': path, 'reopened': True, 'blender': bpy.app.version_string,
    'total_objects': len(objects), 'object_types': dict(Counter(obj.type for obj in objects)),
    'meshes': [{'name': obj.name[:60], 'vertices': len(obj.data.vertices), 'faces': len(obj.data.polygons),
                'dimensions': [round(float(v), 2) for v in obj.dimensions]} for obj in meshes[:12]],
    'empty_meshes': [obj.name[:60] for obj in meshes if len(obj.data.vertices) == 0][:12],
    'scene': bpy.context.scene.name, 'unit_scale_meters': bpy.context.scene.unit_settings.scale_length,
    'external_dependencies_verified': False, 'correctness_verified': False}), flush=True)
'''


def _json_report_summary(body, source_sha256):
    """Small file-authored outcomes are observations, never trusted checks."""
    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError('Duplicate JSON key')
            result[key] = value
        return result
    def finite(value):
        number = float(value)
        if not math.isfinite(number):
            raise ValueError('Nonfinite JSON number')
        return number
    try:
        value = json.loads(body.decode('utf8'), object_pairs_hook=unique, parse_float=finite,
                           parse_constant=lambda value: (_ for _ in ()).throw(ValueError('Nonfinite JSON')))
    except (UnicodeError, ValueError, RecursionError):
        return None
    if not isinstance(value, dict):
        return None
    fields = ('ok', 'passed', 'success', 'status', 'findings', 'errors', 'check_count',
              'total_checks', 'checks_passed', 'checks_failed', 'passed_checks', 'failed_checks',
              'baseline_all_ok', 'candidate_all_ok', 'original_baseline_ok', 'original_candidate_ok',
              'improvement_supported')
    scalar_outcomes = frozenset(fields) - {'findings', 'errors'}
    selected = {key: value[key] for key in fields if key in value}
    if 'summary' in value:
        selected['summary'] = value['summary']
    # A file may claim ok:true while a nested stage says failed/unknown. Keep
    # explicit problem indicators with their original JSON pointers; do not
    # infer success from a whitelist that silently discards contrary evidence.
    issues, references, statuses, scanned, scan_truncated = [], [], [], 0, False
    successful_statuses = {'ok', 'pass', 'passed', 'success', 'succeeded', 'applied', 'complete', 'completed'}

    def declared_reference(item, key):
        """Recognize a declaration without looking up or trusting its target."""
        if key in {'sha256', 'hash'} or key.endswith(('_sha256', '_hash')):
            return isinstance(item, str) and re.fullmatch(r'[0-9a-fA-F]{64}', item) is not None
        if key == 'generated_at':
            return isinstance(item, str) and len(item) <= 64 and re.fullmatch(r'\d{4}-\d{2}-\d{2}[T ][^\x00-\x1f]+', item) is not None
        if key == 'path' or key.endswith('_path') or key in {'source', 'backup', 'input', 'output'}:
            if not isinstance(item, str) or len(item) > 240:
                return False
            if key in {'source', 'backup', 'input', 'output'} and '/' not in item:
                return False  # An authority/type label is not a path declaration.
            candidate = item[len('/data/'):] if item.startswith('/data/') else item[len('/work/'):] if item.startswith('/work/') else item
            try:
                relative_path(candidate)
            except (ValueError, UnicodeError):
                return False
            return True
        return False

    def inspect(item, parts=(), error_context=False):
        nonlocal scanned, scan_truncated
        scanned += 1
        if scanned > 768 or len(parts) > 6:
            scan_truncated = True
            return
        key = str(parts[-1]).casefold() if parts else ''
        error_context = error_context or key in {'error', 'errors', 'exception', 'exceptions', 'failure', 'failures'}
        if isinstance(item, dict):
            for name, child in item.items():
                if scanned >= 768:
                    scan_truncated = True
                    break
                inspect(child, (*parts, name), error_context)
        elif isinstance(item, list):
            for index, child in enumerate(item):
                if scanned >= 768:
                    scan_truncated = True
                    break
                inspect(child, (*parts, index), error_context)
        else:
            defect_count = (key in {'errors', 'failures', 'checks_failed', 'failed_checks'}
                            or key.endswith(('_error_count', '_failure_count', '_failed_count'))
                            or 'nonmanifold' in key or 'non_manifold' in key)
            negative = (
                isinstance(item, str) and bool(item.strip()) and (
                    error_context or re.match(r'^(?:fail(?:ed|ure)?|error|exception|unknown|unverified|incomplete|blocked|not[_ ]run)\b', item.strip(), re.I))
                or item is False and (key in {'ok', 'passed', 'success'} or key.endswith(('_ok', '_passed', '_verified')))
                or type(item) in (int, float) and item > 0 and defect_count)
            reference = declared_reference(item, key)
            positive = (
                isinstance(item, str) and item.casefold() in successful_statuses
                or item is True and (key in {'ok', 'passed', 'success'} or key.endswith(('_ok', '_passed')))
                or type(item) in (int, float) and item >= 0 and (
                    item == 0 and defect_count or key.endswith(('_count', '_triangles', '_vertices', '_faces'))
                    or key in {'triangles', 'vertices', 'faces'}))
            if negative or reference or positive:
                # Deduplicate only exact scalar names retained by run history.
                # Other summary fields and errors may be filtered downstream;
                # their problem pointers must survive that projection.
                if len(parts) == 1 and parts[-1] in scalar_outcomes and not isinstance(item, str):
                    return
                if (len(parts) == 2 and parts[0] == 'summary'
                        and parts[-1] in scalar_outcomes and item is False):
                    return
                pointer = '/' + '/'.join(str(part).replace('~', '~0').replace('/', '~1') for part in parts)
                if len(pointer) <= 240:
                    (references if reference else issues if negative else statuses).append((pointer, item))
                else:
                    scan_truncated = True
            elif (key in {'sha256', 'hash', 'path', 'generated_at'} or key.endswith(('_sha256', '_hash', '_path'))):
                scan_truncated = True  # Unsupported/oversized declaration stays in the raw page.
    inspect(value)
    if not selected and not issues and not references and not statuses:
        return None
    report = {'source': 'pandora.artifact_report_readback', 'source_sha256': source_sha256,
              'scope': 'untrusted_file_reported_outcomes', 'correctness_verified': False,
              'values': {}, 'truncated': scan_truncated}
    def priority(item):
        return 0 if item[1] is None or isinstance(item[1], (bool, int, float)) else 1
    def bounded(item, depth=0):
        if isinstance(item, str):
            return item[:240]
        if isinstance(item, list):
            return [bounded(child, depth+1) for child in item[:6]] if depth < 3 else []
        if isinstance(item, dict):
            return {key: bounded(child, depth+1) for key, child in sorted(item.items(), key=priority)[:8]} if depth < 3 else {}
        return item
    def add(key, item, *, container=None):
        # Declared identities must remain exact or be omitted, never shortened
        # into a misleading path/digest. Their scope is still file-authored data.
        clipped = item if container == 'reported_references' else bounded(item)
        target = report['values'].setdefault(container, {}) if container else report['values']
        target[key] = clipped
        if len(json.dumps(report, ensure_ascii=False, separators=(',', ':'), allow_nan=False)) > 1500:
            del target[key]
            if container and not target:
                del report['values'][container]
            report['truncated'] = True
        elif clipped != item:
            report['truncated'] = True
    entries = []
    for key, item in selected.items():
        if key == 'summary' and isinstance(item, dict):
            entries.extend((name, child, 'summary') for name, child in item.items())
        else:
            entries.append((key, item, None))
    evidence = []
    # Interleave negative evidence and identity declarations so neither a long
    # manifest nor many repeated failures can hide the other category entirely.
    for index in range(max(len(issues), len(references))):
        if index < len(issues):
            evidence.append((*issues[index], 'reported_issues'))
        if index < len(references):
            evidence.append((*references[index], 'reported_references'))
    entries.extend(evidence)
    entries.extend((pointer, item, 'reported_status') for pointer, item in statuses)
    def evidence_priority(entry):
        if entry[1] is False:
            return 0
        if entry[2] in {'reported_issues', 'reported_references'}:
            return 1
        if entry[2] == 'reported_status':
            return 2
        return 3 + priority(entry)
    for key, item, container in sorted(entries, key=evidence_priority):
        add(key, item, container=container)
    return report


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def identifier(value):
    if not isinstance(value, str) or str(uuid.UUID(value)) != value:
        raise ValueError("Expected a canonical UUID")
    return value


def validate_files(files):
    if not isinstance(files, dict):
        raise ValueError("Workspace must map relative paths to text")
    size = 0
    for path, content in files.items():
        relative_path(path)
        if not isinstance(content, str) or len(content.encode()) > MAX_FILE_BYTES:
            raise ValueError("Workspace supports bounded UTF-8 text files only")
        size += len(content.encode())
    if size > MAX_WORKSPACE_BYTES:
        raise ValueError("Workspace size exceeded")
    for path in files:
        if any(parent.as_posix() in files for parent in PurePosixPath(path).parents if parent.as_posix() != "."):
            raise ValueError("A file cannot also be a directory")
    return files


def manifest(files):
    return {path: hashlib.sha256(content.encode()).hexdigest() for path, content in sorted(files.items())}


def text_page(content, request, *, read_chars=None, legacy_read_defaults=False):
    try:
        from .workspace_registry import DEFAULT_FILE_READ_CHARS
        from .limits_policy import request_limit, limit_mode
    except ImportError:
        from workspace_registry import DEFAULT_FILE_READ_CHARS
        from limits_policy import request_limit, limit_mode
    file_read = request['operation'] == 'read'
    read_chars = DEFAULT_FILE_READ_CHARS if read_chars is None else read_chars
    offset = request.get('offset', 0)
    if file_read:
        chosen = request.get('limit', 3000 if legacy_read_defaults else read_chars)
        limit = min(chosen, read_chars) if read_chars else (chosen or max(1, len(content)))
    else:
        limit = request_limit('guide_read_chars', request.get('limit'), maximum=24000)
        limit = max(1, len(content)) if limit is None else limit
    end = min(offset + limit, len(content))
    next_offset = end if end < len(content) else None
    parameters = {'operation': request['operation'], **({'path': request['path']} if 'path' in request else {}),
                  **({'id': request['id']} if request['operation'] == 'tool_help' else {}),
                  **({'topic': request['topic']} if request['operation'] == 'document_help' and 'topic' in request else {}),
                  'offset': next_offset, 'limit': 5000 if file_read and legacy_read_defaults else limit}
    return {'content': content[offset:end], 'offset': offset, 'offset_unit': 'characters',
            'total_characters': len(content), 'next_offset': end if end < len(content) else None,
            'content_sha256': hashlib.sha256(content.encode('utf8')).hexdigest(),
            'page_parameter_units': {'offset': 'characters', 'limit': 'characters'},
            'source_kind': 'installed_guide_not_workspace_file' if request['operation'] in {'tool_help', 'blender_help', 'cad_help', 'document_help'} else 'workspace_text_file',
            'page_limit': limit,
            'next_call': {'action': 'mini_task', 'parameters': parameters} if next_offset is not None else None}


def _process_limit():
    """Linux accounts NPROC by real UID, including threads in other previews.

    Keep 64 slots per new sandbox and the project runtime's aggregate ceiling.
    Sample before fork. Never change limits for the controller or other jobs.
    """
    if not sys.platform.startswith('linux'):
        return 64
    existing = 0
    try:
        uid = os.getuid()
        for proc in Path('/proc').iterdir():
            if not proc.name.isdecimal() or int(proc.name) == os.getpid():
                continue
            try:
                if proc.stat().st_uid == uid:
                    existing += sum(1 for _ in (proc / 'task').iterdir())
            except OSError:
                continue
            if existing >= 192:
                return 256
    except OSError:
        return 64
    return 64 + existing


def _math_libraries():
    # /etc/alternatives targets are outside the namespace. Only expose system
    # search directories already present on the read-only /usr mount.
    arch = sysconfig.get_config_var('MULTIARCH') or 'x86_64-linux-gnu'
    return ':'.join('/usr/lib/' + arch + '/' + d for d in ('openblas-pthread', 'blas', 'lapack'))


class MiniTaskExecutor:
    def __init__(self, state_root, *, enabled=False, data_mount=None, read_chars=None, legacy_read_defaults=False):
        try:
            from .workspace_registry import DEFAULT_FILE_READ_CHARS, MIN_FILE_READ_CHARS, MAX_FILE_READ_CHARS
        except ImportError:
            from workspace_registry import DEFAULT_FILE_READ_CHARS, MIN_FILE_READ_CHARS, MAX_FILE_READ_CHARS
        # An older worker may import this module during a rolling upgrade.
        # Explicit operator metadata opts into the new page contract.
        self.read_chars = 5000 if read_chars is None else read_chars
        self.legacy_read_defaults = legacy_read_defaults or read_chars is None
        if type(self.read_chars) is not int or self.read_chars < 0:
            raise ValueError('File read size is outside the supported range.')
        if type(enabled) is not bool:
            raise ValueError("Executor capability must be an exact boolean")
        self.root = Path(state_root).resolve()
        self.enabled = enabled
        self.data_mount = Path(data_mount) if data_mount is not None else None
        self.runner = Path(__file__).with_name("mini_task_runner.py")
        self.blender_skills = self.runner.with_name("harley_blender.py")
        self.blender_scene_tools = self.runner.with_name("blender_scene_tools.py")
        self.blender_preview = self.runner.with_name("blender_preview.py")
        self.blender_geometry = self.runner.with_name('harley_geometry.py')
        self.blender_guide = self.runner.with_name("blender_guide.md")
        self.cad_runtime = Path('/opt/mini-harley-cad')
        self.cad_skills = self.runner.with_name('harley_cad.py')
        self.cad_guide = self.runner.with_name('cad_guide.md')
        self.assembly_guide = self.runner.with_name('assembly_guide.md')
        self.assembly_skills = self.runner.with_name('harley_assembly.py')
        self.assembly_contract = self.runner.with_name('assembly_design.py')
        self.cad_api_probe = self.runner.with_name('cad_api_probe.py')
        self.blender_api_probe = self.runner.with_name('blender_api_probe.py')
        self.fabrication_skills = self.runner.with_name('print_workshop.py')
        self.slicer_runtime = Path('/opt/pandora-slicer')
        self.document_runtime = Path('/opt/pandora-documents')
        self.root.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.database = self.root/"receipts.sqlite"
        with closing(self._db()) as db:
            db.executescript("""CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY);
              CREATE TABLE IF NOT EXISTS requests(id TEXT PRIMARY KEY,session TEXT,actor TEXT,digest TEXT,
                state TEXT,pid INTEGER,start_tick TEXT,cancelled INTEGER DEFAULT 0,result TEXT,created REAL);
              CREATE TABLE IF NOT EXISTS documentation_pages(session TEXT,id TEXT,content TEXT,
                PRIMARY KEY(session,id));
            """)
            db.commit()

    def _db(self):
        db = sqlite3.connect(self.database, timeout=5)
        db.row_factory = sqlite3.Row
        return db

    def register_workspace(self, session):
        """Make an admitted empty workspace browsable without executing a task."""
        session = identifier(session)
        if not self.enabled:
            raise PermissionError('Workspace execution is not enabled')
        with closing(self._db()) as db:
            db.execute('INSERT OR IGNORE INTO sessions(id) VALUES(?)', (session,))
            db.commit()

    def _data_directory(self, session):
        if self.data_mount is None:
            return None
        if not os.path.ismount(self.data_mount):
            raise RuntimeError("Mini data volume is offline")
        sessions = self.data_mount / "sessions"
        path = sessions / identifier(session)
        if sessions.is_symlink() or not sessions.is_dir() or path.is_symlink():
            raise RuntimeError("Invalid Mini data directory")
        path.mkdir(exist_ok=True, mode=0o700)
        return path

    @staticmethod
    def _data_revision(directory):
        """Linux inode change times fence verification without hashing gigabytes."""
        if directory is None:
            return "no_volume"
        rows = MiniTaskExecutor._data_state(directory)
        return digest(sorted(rows)) if rows is not None else None

    @staticmethod
    def _data_state(directory):
        rows = []
        pending = [directory]
        try:
            while pending:
                current = pending.pop()
                with os.scandir(current) as entries:
                    for entry in entries:
                        info = entry.stat(follow_symlinks=False)
                        rows.append((os.path.relpath(entry.path, directory), info.st_ino, info.st_mode,
                                     info.st_size, info.st_ctime_ns))
                        if stat.S_ISDIR(info.st_mode):
                            pending.append(entry.path)
            return rows
        except OSError:
            # A script can create an unreadable directory. Permit a repair run
            # but exclude the unverifiable revision from completion evidence.
            return None

    def _available(self):
        return (sys.platform == "linux" and Path("/usr/bin/bwrap").is_file() and self.runner.is_file()
                and any(Path('/usr/lib', arch, 'libseccomp.so.2').exists()
                        for arch in ('x86_64-linux-gnu', 'aarch64-linux-gnu')))

    def _cad_available(self):
        return ((self.cad_runtime / 'bin/python').is_file()
                and not (self.cad_runtime / '.install-incomplete').exists()
                and self.cad_skills.is_file() and self.fabrication_skills.is_file()
                and self.cad_guide.is_file() and self.data_mount is not None and os.path.ismount(self.data_mount))

    def _documents_available(self):
        return (self.data_mount is not None and os.path.ismount(self.data_mount)
                and all(self.runner.with_name(name).is_file() for name in DOCUMENT_FIXED_HELPERS)
                and (self.document_runtime / 'bin/python').is_file()
                and (self.document_runtime / 'ready.json').is_file()
                and Path('/usr/bin/libreoffice').is_file())

    def status(self, session_id=None):
        available = self.enabled and self._available()
        blender = available and Path("/usr/bin/blender").is_file() and self.blender_skills.is_file() and self.blender_geometry.is_file() and self.fabrication_skills.is_file() and self.blender_guide.is_file() and self.data_mount is not None and os.path.ismount(self.data_mount)
        cad = available and self._cad_available()
        documents = available and self._documents_available()
        slicer = (available and self.data_mount is not None and os.path.ismount(self.data_mount)
                  and not (self.slicer_runtime / '.install-incomplete').exists()
                  and (self.slicer_runtime / 'manifest.json').is_file()
                  and (self.slicer_runtime / 'squashfs-root/bin/orca-slicer').is_file()
                  and (self.slicer_runtime / 'profiles').is_dir()
                  and all(self.runner.with_name(name).is_file() for name in
                          ('slicer_runner.py', 'slicer_backend.py', 'slicer_profiles.py', 'slicer_gcode.py')))
        result = {"available": available, "execution_available": available, "enabled": self.enabled,
                  "blender_available": blender,
                  'cad_available': cad,
                  'slicer_available': bool(slicer),
                  'documents_available': bool(documents),
                  "sandbox_scope": "isolated_text_workspace" if available else None,
                  "sandbox": "bubblewrap_namespaces_seccomp_tmpfs",
                  "operations": sorted(OPERATIONS - (set() if blender else {'run_blender', 'blender_help', 'blender_api', 'blender_inspect', 'blender_edit', 'blender_preview'}) - (set() if cad else {'cad_help', 'cad_api'}) - (set() if slicer else {'slicer_profiles', 'slice_model', 'validate_gcode'}) - (set() if documents else DOCUMENT_OPERATIONS)),
                  "limits": {"files": None, "file_bytes": MAX_FILE_BYTES,
                             "workspace_bytes": MAX_WORKSPACE_BYTES, "seconds": None,
                             "data_file_bytes": MAX_DATA_FILE_BYTES if self.data_mount is not None else None,
                             "output_bytes_per_stream": MAX_OUTPUT, "sessions": None}}
        if session_id is not None:
            session_id = identifier(session_id)
            result.update(session_id=session_id, manifest=manifest(self._files(session_id)))
            with closing(self._db()) as db:
                result["running"] = db.execute("SELECT count(*) FROM requests WHERE session=? AND state='running'", (session_id,)).fetchone()[0]
        return result

    def _files(self, session):
        path = self.root/"workspaces"/(session+".json")
        if not path.exists():
            return {}
        if path.stat().st_size > MAX_EXPORT:
            raise ValueError("Stored workspace exceeds its limit")
        return validate_files(json.loads(path.read_text("utf8")))

    def _save_files(self, session, files):
        validate_files(files)
        folder = self.root/"workspaces"
        folder.mkdir(exist_ok=True, mode=0o700)
        path = folder/(session+".json")
        temporary = folder/(session+".tmp")
        encoded=json.dumps(files, ensure_ascii=False, separators=(",", ":"))
        if len(encoded.encode()) > MAX_EXPORT:
            raise ValueError("Serialized workspace size exceeded")
        self._preserve_source_recovery(session, path, encoded)
        temporary.write_text(encoded, "utf8")
        os.replace(temporary, path)

    @staticmethod
    def _recovery_file(path):
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        if (not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024
                or info.st_nlink != 1 or info.st_size > MAX_EXPORT):
            raise ValueError('Source recovery requires bounded regular files, without links.')
        raw = path.read_bytes()
        validate_files(json.loads(raw.decode('utf8')))
        return raw

    @staticmethod
    def _write_source_recovery(path, raw):
        temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            with temporary.open('xb') as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    def _preserve_source_recovery(self, session, source, encoded):
        """Keep two owner recovery copies outside every generated-code mount.

        The first nonempty source bundle stays immutable. The latest distinct
        nonempty bundle is retained before replacement, including delete and
        generated exports. This is source rollback, not artifact versioning.
        """
        session = identifier(session)
        current = encoded.encode('utf8')
        previous = self._recovery_file(source)
        if previous == current:
            return
        folder = self.root / 'source-recovery'
        for directory in (folder, folder / session):
            directory.mkdir(exist_ok=True, mode=0o700)
            info = directory.lstat()
            if not stat.S_ISDIR(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 1024:
                raise ValueError('Source recovery directories cannot be links.')
        folder /= session
        baseline, last = folder / 'baseline.json', folder / 'previous.json'
        baseline_raw = self._recovery_file(baseline)
        self._recovery_file(last)
        nonempty_previous = previous is not None and bool(json.loads(previous))
        seed = previous if nonempty_previous else current
        if baseline_raw is None and json.loads(seed):
            self._write_source_recovery(baseline, seed)
        if nonempty_previous:
            self._write_source_recovery(last, previous)

    @staticmethod
    def _artifact_target(directory, path=None):
        if directory is None:
            raise RuntimeError('The persistent /data volume is unavailable')
        target = directory
        for part in (() if path is None else relative_path(path).split('/')):
            target = target / part
            if target.is_symlink():
                raise ValueError('Artifact inspection cannot follow symlinks')
        if not target.resolve().is_relative_to(directory.resolve()):
            raise ValueError('Artifact path escapes /data')
        return target

    def _list_artifacts(self, directory, request):
        target = self._artifact_target(directory, request.get('path'))
        if not target.is_dir():
            raise NotADirectoryError(request.get('path', '/data'))
        rows = []
        # Listing one directory keeps large artifact trees pageable and cheap.
        for entry in target.iterdir():
            info = entry.lstat()
            kind = ('symlink' if stat.S_ISLNK(info.st_mode) else 'directory' if stat.S_ISDIR(info.st_mode)
                    else 'file' if stat.S_ISREG(info.st_mode) else 'special')
            name = entry.relative_to(directory).as_posix()
            try:
                location = workspace_file_location('data', name)
            except ValueError:
                # Runtime outputs can have names the tool path contract cannot
                # address. Keep them visible without offering an invalid call.
                rows.append({'area': '/data', 'path': name, 'canonical_path': '/data/' + name,
                             'read_operation': None, 'kind': kind, 'bytes': info.st_size})
                continue
            # Links and special files are visible inventory, never readable targets.
            location['read_operation'] = ('inspect_artifact' if kind == 'file' else
                                          'list_artifacts' if kind == 'directory' else None)
            rows.append(dict(location, kind=kind, bytes=info.st_size))
        rows.sort(key=lambda row: row['path'])
        offset, limit = request.get('offset', 0), request.get('limit', 20)
        end = min(offset + limit, len(rows))
        return {'area': '/data', 'artifacts': rows[offset:end], 'total_entries': len(rows),
                'offset': offset, 'offset_unit': 'entries', 'next_offset': end if end < len(rows) else None}

    def _inspect_artifact(self, directory, request):
        target = self._artifact_target(directory, request['path'])
        # Nothing can execute concurrently in this session. O_NOFOLLOW also
        # rejects a replaced leaf; every parent was checked above.
        flags = os.O_RDONLY | getattr(os, 'O_NOFOLLOW', 0) | getattr(os, 'O_BINARY', 0) | getattr(os, 'O_NONBLOCK', 0)
        if os.open in os.supports_dir_fd:
            parent_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                components = request['path'].split('/')
                for part in components[:-1]:
                    child_fd = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=parent_fd)
                    os.close(parent_fd)
                    parent_fd = child_fd
                descriptor = os.open(components[-1], flags, dir_fd=parent_fd)
            finally:
                os.close(parent_fd)
        else:
            descriptor = os.open(target, flags)
        with os.fdopen(descriptor, 'rb') as stream:
            info = os.fstat(stream.fileno())
            if not stat.S_ISREG(info.st_mode):
                raise ValueError('Only regular artifacts can be inspected')
            if info.st_size > MAX_DATA_FILE_BYTES:
                raise ValueError('Artifact exceeds the data file limit')
            hasher = hashlib.sha256()
            header = stream.read(64)
            hasher.update(header)
            report_bytes = bytearray(header) if target.suffix.lower() == '.json' and info.st_size <= 64 * 1024 else None
            while chunk := stream.read(1024 * 1024):
                hasher.update(chunk)
                if report_bytes is not None:
                    if len(report_bytes) + len(chunk) <= 64 * 1024:
                        report_bytes.extend(chunk)
                    else:
                        report_bytes = None
            offset = request.get('offset', 0)
            chosen = request.get('limit', 3000 if self.legacy_read_defaults else self.read_chars)
            limit = min(chosen, self.read_chars) if self.read_chars else (chosen or MAX_WORKSPACE_BYTES)
            # Resource/transport bound, independent of optional context caps.
            limit = min(limit, MAX_WORKSPACE_BYTES)
            stream.seek(offset)
            preview = stream.read(limit)
            final = os.fstat(stream.fileno())
        if (info.st_size, info.st_mtime_ns, info.st_ctime_ns) != (final.st_size, final.st_mtime_ns, final.st_ctime_ns):
            raise RuntimeError('Artifact changed during inspection; inspect it again')
        result = {**workspace_file_location('data', request['path']), 'bytes': info.st_size,
                  'sha256': hasher.hexdigest(), 'artifact_origin': 'persisted_data_readback',
                  'correctness_verified': False}
        if report_bytes is not None:
            summary = _json_report_summary(report_bytes, result['sha256'])
            if summary is not None:
                result['file_report'] = summary
        if header.startswith(b'\x89PNG\r\n\x1a\n') and len(header) >= 24:
            result.update(format='PNG', width=struct.unpack('>I', header[16:20])[0], height=struct.unpack('>I', header[20:24])[0])
        elif header.startswith(b'glTF') and len(header) >= 12:
            version, declared_bytes = struct.unpack('<II', header[4:12])
            result.update(format='GLB', version=version, declared_bytes=declared_bytes,
                          length_matches=declared_bytes == info.st_size)
        elif header.startswith(b'BLENDER'):
            result.update(format='BLEND')
        elif b'\0' not in header and b'\0' not in preview:
            # Byte cursors avoid loading multi-gigabyte text into executor RAM.
            # A boundary split is explicitly represented by the decoder.
            end = offset + len(preview)
            result.update(format='text', content=preview.decode('utf8', errors='replace'),
                          encoding='utf8_replace', offset=offset, offset_unit='bytes',
                          next_offset=end if end < info.st_size else None)
        else:
            result.update(format='binary')
        return result

    def _missing_read(self, files, directory, request):
        """Offer only an exact, already allowed alternative; never read or reroute it."""
        operation, path = request['operation'], request['path']
        area = 'data' if operation == 'inspect_artifact' else 'work'
        requested = dict(workspace_file_location(area, path), operation=operation,
                         offset=request.get('start_line', 1) if operation == 'read_lines' else request.get('offset', 0),
                         offset_unit='lines' if operation == 'read_lines' else 'bytes' if area == 'data' else 'characters')
        alternate = None
        if area == 'data':
            if path in files:
                alternate = workspace_file_location('work', path)
        elif directory is not None:
            try:
                info = self._artifact_target(directory, path).lstat()
                if stat.S_ISREG(info.st_mode) and info.st_size <= MAX_DATA_FILE_BYTES:
                    alternate = workspace_file_location('data', path)
            except (OSError, ValueError):
                pass  # An inaccessible or unsafe alternate is not a recovery target.
        # Cursor units differ by operation. An alternate inspection starts at zero.
        parameters = ({'operation': alternate['read_operation'], 'path': alternate['canonical_path'], 'offset': 0}
                      if alternate else {'operation': 'list_artifacts' if area == 'data' else 'list'})
        listing_parent = None
        if alternate is None and area == 'data' and '/' in path and directory is not None:
            parent = path.rsplit('/', 1)[0]
            try:
                if self._artifact_target(directory, parent).is_dir():
                    listing_parent = parent
                    parameters.update(path=parent, limit=100)
            except (OSError, ValueError):
                pass
        recovery = {'source': 'pandora.workspace_read', 'status': 'not_found_in_requested_area',
                    'requested': requested, 'alternate': alternate,
                    'next_read': {'action': 'mini_task', 'parameters': parameters},
                    'code_executed': False, 'artifact_created': False}
        if listing_parent is not None:
            recovery['listing_parent'] = listing_parent
        documentation = installed_helper_documentation(path) if area == 'work' and alternate is None else None
        if documentation:
            recovery['documentation_lookup'] = documentation
            recovery['next_read'] = documentation['next_read']
        return recovery

    def _runtime_scene_path_recovery(self, directory, stderr):
        """Observe an exact /data counterpart of a reported missing /work scene.

        Blender's Python file APIs interpret relative paths from /work. Tool
        arguments instead name the /data artifact namespace. Never rewrite the
        source, choose a different filename, execute it or infer design intent.
        """
        if directory is None or not isinstance(stderr, str):
            return None
        paths = set(re.findall(r'Cannot read file "(/work/[^"\r\n]{1,4096}\.blend)": '
                               r'No such file or directory(?:\r?\n|$)', stderr[-MAX_OUTPUT:], re.I))
        if len(paths) != 1:
            return None
        reported = paths.pop()
        path = reported[len('/work/'):]
        try:
            relative_path(path)
            target = self._artifact_target(directory, path)
            info = target.lstat()
            if not stat.S_ISREG(info.st_mode) or not 12 <= info.st_size <= MAX_RUNTIME_RECOVERY_BYTES:
                return None
            observed = self._inspect_artifact(directory, {'path': path, 'limit': 0})
            if observed.get('format') != 'BLEND':
                return None
        except (OSError, ValueError, RuntimeError):
            return None
        return {'source': 'pandora.workspace_runtime_path', 'status': 'same_relative_data_scene_observed',
            'requested': workspace_file_location('work', path),
            'candidate': {key: observed[key] for key in ('area', 'path', 'canonical_path', 'sha256', 'bytes', 'format')},
            'build_on': {'scene_input': path, 'expected_scene_sha256': observed['sha256']},
            'path_origin': 'untrusted_process_stderr', 'design_intent_verified': False,
            'correctness_verified': False,
            'note': 'The same relative filename was observed under /data; this does not prove it is the intended scene. '
                    'Raw bpy file APIs need the absolute /data path. Alternatively use scene_input + '
                    'expected_scene_sha256 to load it before the script, and omit the redundant relative open. '
                    'Use a new scene_output for final saving; raw relative save paths also resolve under /work. '
                    'No source was changed and no scene was opened by this recovery check.'}

    @staticmethod
    def _missing_artifact_directory(files, request):
        """Describe the failed /data lookup, without searching or creating roots."""
        path = request.get('path', '')
        requested = {'area': '/data', 'path': path,
            'canonical_path': '/data' + ('/' + path if path else ''),
            'list_operation': 'list_artifacts'}
        matches, length = [], 0
        for name in sorted(files):
            if path and name != path and not name.startswith(path + '/'):
                continue
            if len(name) > 400:
                continue
            location = workspace_file_location('work', name)
            size = len(json.dumps(location, separators=(',', ':')))
            if len(matches) >= 8 or length + size > 2000:
                break
            matches.append(location)
            length += size
        return {'source': 'pandora.workspace_listing', 'status': 'not_a_saved_output_directory',
            'requested': requested, 'source_matches': matches,
            'source_inventory_complete': False,
            'next_source_lookup': {'action': 'mini_task', 'parameters': {'operation': 'list'}},
            'code_executed': False, 'artifact_created': False,
            'note': 'write saves text/source in /work, not generated outputs in /data. '
                'Source matches come from the existing source inventory only. '
                'Use list/read for source; generated outputs require actual execution/export. '
                'The failed directory lookup did not inspect, create or verify an artifact.'}

    def receipt(self, session_id, request_id):
        session_id, request_id = identifier(session_id), identifier(request_id)
        with closing(self._db()) as db:
            row = db.execute("SELECT * FROM requests WHERE id=? AND session=?", (request_id, session_id)).fetchone()
        if row is None:
            return {"found": False, "session_id": session_id, "request_id": request_id}
        if row["result"]:
            return dict(json.loads(row["result"]), found=True)
        return {"found": True, "ok": False, "status": row["state"], "session_id": session_id,
                "request_id": request_id, "retryable": False}

    def _tool_documentation(self, session, target, guide, offset):
        """Compact complete schemas; pin their bytes while a reader pages them.

        A pre-upgrade reader can already be partway through the indented schema.
        Finish that legacy document unchanged when no page snapshot exists.
        A fresh offset=0 explicitly starts the current compact document. Keeping
        this outside /work prevents generated code from changing its own help.
        """
        with closing(self._db()) as db:
            row = db.execute('SELECT content FROM documentation_pages WHERE session=? AND id=?',
                             (session, target)).fetchone()
            if offset and row is not None:
                return row['content']
            content = (json.dumps(guide, ensure_ascii=False, indent=2) if offset else
                       json.dumps(guide, ensure_ascii=False, separators=(',', ':')))
            db.execute('INSERT OR REPLACE INTO documentation_pages(session,id,content) VALUES(?,?,?)',
                       (session, target, content))
            db.commit()
            return content

    def execute(self, request, *, actor):
        if not self.enabled or not self._available():
            raise PermissionError("The configured OS sandbox is unavailable")
        if actor not in {"harley-pc", "mini-harley"}:
            raise ValueError("A trusted peer identity is required")
        if not isinstance(request, dict):
            raise ValueError("Expected a task request")
        params = validate_mini_task({key: value for key, value in request.items() if key not in {'session_id', 'request_id'}})
        request = {key: request[key] for key in ('session_id', 'request_id')} | params
        operation = params['operation']
        if operation not in OPERATIONS:
            raise ValueError('This operation belongs to the PC visual-review service, not the guest executor')
        session, request_id = identifier(request["session_id"]), identifier(request["request_id"])
        path = params.get('path')
        if operation in {'blender_help', 'blender_api', 'blender_inspect', 'blender_edit', 'blender_preview'} and not self.status()["blender_available"]:
            raise RuntimeError("The guest Blender runtime or its persistent data volume is unavailable")
        if operation in {'cad_help', 'cad_api'} and not self._cad_available():
            raise RuntimeError('The isolated CAD runtime is unavailable')
        timeout = None  # Legacy timeout_seconds never limits execution duration.
        request_digest = digest({"actor":actor,"request":request})
        with closing(self._db()) as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM requests WHERE id=?", (request_id,)).fetchone()
            if existing:
                if existing["digest"] != request_digest:
                    raise ValueError("Request UUID already belongs to different input")
                return dict(self.receipt(session, request_id), replayed=True)
            if db.execute("SELECT count(*) FROM requests WHERE session=? AND state='running'", (session,)).fetchone()[0]:
                raise RuntimeError("Workspace already has an unfinished operation; inspect its receipt")
            if not db.execute("SELECT 1 FROM sessions WHERE id=?", (session,)).fetchone():
                db.execute("INSERT INTO sessions VALUES(?)", (session,))
            if self.database.stat().st_size > MAX_RECEIPT_DB_BYTES:
                raise ValueError("Executor receipt storage budget reached")
            data_directory = self._data_directory(session)
            db.execute("INSERT INTO requests(id,session,actor,digest,state,created) VALUES(?,?,?,?,?,?)",
                       (request_id,session,actor,request_digest,"running",time.time()))
            db.commit()
        started = time.monotonic()
        result = {"ok":False,"operation":operation,"session_id":session,"request_id":request_id,
                  "actor":actor,"request_digest":request_digest,"status":"complete"}
        if operation in COMBINED_RUN_OPERATIONS:
            result['execution_started'] = False
        if path: result["path"] = path
        files = self._files(session)
        result["before_manifest"] = manifest(files)
        result["data_before"] = self._data_revision(data_directory)
        try:
            if operation == "list":
                offset, limit = request.get('offset', 0), request.get('limit', 20)
                end = min(offset + limit, len(files))
                listed = sorted(files)[offset:end]
                result.update(area='/work', files=listed,
                              file_locations=[workspace_file_location('work', name) for name in listed],
                              offset=offset, offset_unit='entries',
                              total_entries=len(files), next_offset=end if end < len(files) else None)
            elif operation == 'tool_help':
                try:
                    from .workspace_registry import WORKSPACE_REGISTRY, operation_schema
                except ImportError:
                    from workspace_registry import WORKSPACE_REGISTRY, operation_schema
                target = params['id']
                guide = {'id': target, 'purpose': WORKSPACE_REGISTRY[target]['purpose'],
                         'parameters': operation_schema(target),
                         'note': 'Documentation only. This schema grants no permission to execute the operation.'}
                if self.legacy_read_defaults and target in {'read', 'inspect_artifact'}:
                    guide['parameters']['properties']['limit'].update(maximum=5000,
                        description='Page size for the connected host; maximum 5000. Follow next_offset.')
                documentation = self._tool_documentation(session, target, guide, params.get('offset', 0))
                result.update(text_page(documentation, request),
                              documentation_only=True, documentation_id=target)
            elif operation == "blender_help":
                result.update(text_page(self.blender_guide.read_text("utf8"), request))
                if params.get('offset', 0) == 0:
                    self._attach_blender_contract(result, request_id, origin='host_blender_help_contract')
            elif operation == 'document_help':
                try:
                    from .document_guides import document_help
                except ImportError:
                    from document_guides import document_help
                result.update(text_page(document_help(params.get('topic', 'overview')), request),
                              documentation_only=True)
            elif operation == 'document_template':
                template = self._document_preflight(params, data_directory, files, result)
                files[path] = json.dumps(template, ensure_ascii=False, allow_nan=False, indent=2) + '\n'
                self._save_files(session, files)
                result.update(workspace_file_location('work', path), template=params['name'],
                              source_sha256=source_sha256(files[path]), code_executed=False,
                              artifact_created=False)
            elif operation == 'blender_api':
                try:
                    from .limits_policy import request_limit
                except ImportError:
                    from limits_policy import request_limit
                page_limit = request_limit('guide_read_chars', params.get('limit'), maximum=24000)
                page = self._blender_probe(request_id,
                    [params['symbol'], str(params.get('offset', 0)), json.dumps(page_limit)], BLENDER_API_PREFIX)
                if (page.get('source') != 'pandora.installed_blender_api' or page.get('symbol') != params['symbol']
                        or page.get('offset') != params.get('offset', 0)
                        or page.get('user_code_executed') is not False or page.get('artifact_created') is not False
                        or page.get('scene_modified') is not False):
                    raise RuntimeError('The fixed Blender API probe returned mismatched metadata.')
                result.update(page, documentation_only=True, agent_selected=True, origin='agent_selected_blender_api')
                result['next_call'] = ({'action': 'mini_task', 'parameters': {'operation': 'blender_api',
                    'symbol': params['symbol'], 'offset': page['next_offset'],
                    **({'limit': page_limit} if page_limit is not None else {})}}
                    if page.get('next_offset') is not None else None)
            elif operation == 'cad_help':
                guide = self.cad_guide.read_text('utf8')
                if self.assembly_guide.is_file():
                    guide += '\n\n' + self.assembly_guide.read_text('utf8')
                result.update(text_page(guide, request))
                if params.get('offset', 0) == 0:
                    self._attach_cad_contract(result, request_id, origin='host_cad_help_contract')
            elif operation == 'cad_api':
                try:
                    from .limits_policy import request_limit
                except ImportError:
                    from limits_policy import request_limit
                page_limit = request_limit('guide_read_chars', params.get('limit'), maximum=24000)
                page = self._cad_probe(request_id,
                    [params['symbol'], str(params.get('offset', 0)), json.dumps(page_limit)], CAD_API_PREFIX)
                if (page.get('source') != 'pandora.installed_cad_api' or page.get('symbol') != params['symbol']
                        or page.get('offset') != params.get('offset', 0)
                        or page.get('user_code_executed') is not False or page.get('artifact_created') is not False):
                    raise RuntimeError('The fixed CAD API probe returned mismatched metadata.')
                result.update(page, documentation_only=True, agent_selected=True, origin='agent_selected_cad_api')
                result['next_call'] = ({'action': 'mini_task', 'parameters': {'operation': 'cad_api',
                    'symbol': params['symbol'], 'offset': page['next_offset'],
                    **({'limit': page_limit} if page_limit is not None else {})}}
                    if page.get('next_offset') is not None else None)
            elif operation in {'read', 'read_lines'}:
                result.update(workspace_file_location('work', path))
                if path not in files:
                    raise FileNotFoundError('No saved file at /work/' + path)
                result.update(text_page(files[path], request, read_chars=self.read_chars,
                                       legacy_read_defaults=self.legacy_read_defaults) if operation == 'read'
                              else read_lines(files[path], request, read_chars=self.read_chars))
            elif operation == 'list_artifacts': result.update(self._list_artifacts(data_directory, request))
            elif operation == 'inspect_artifact': result.update(self._inspect_artifact(data_directory, request))
            elif operation in DOCUMENT_OPERATIONS:
                result.update(self._document_operation(params, request_id, data_directory, files, receipt=result))
            elif operation in {'blender_inspect', 'blender_edit', 'blender_preview'}:
                result.update(self._scene_operation(params, request_id, data_directory))
            elif operation in {'slicer_profiles', 'slice_model', 'validate_gcode'}:
                if not (self.slicer_runtime / 'manifest.json').is_file():
                    raise RuntimeError('Pinned local slicer is not installed')
                run = self._run({}, '__fixed_slicer__', timeout or 900, request_id, data_directory,
                    slicer=True, args=[json.dumps(params)], data_read_only=operation != 'slice_model',
                    receipt_prefix='PANDORA_SLICER ')
                if run.get('exit_code') != 0 or run.get('failure'):
                    raise RuntimeError('Slicer operation failed: ' + str(run.get('stderr') or run.get('failure'))[-1500:])
                rows = run.get('structured_receipts', [])
                if len(rows) != 1:
                    raise RuntimeError('No unique fixed slicer receipt')
                checked = json.loads(rows[0])
                result.update(checked, execution_scope='offline_sandbox_slicer')
                evidence = []
                for artifact in checked.get('artifacts', [])[:30]:
                    observed = self._inspect_artifact(data_directory, {'path': artifact['path']})
                    if observed['sha256'] != artifact['sha256']:
                        raise RuntimeError('Slicer output changed during readback')
                    evidence.append({'area': 'data', 'path': artifact['path'], 'sha256': observed['sha256'], 'bytes': observed['bytes']})
                result['evidence'] = evidence
            elif operation == 'geometry_check':
                before=self._inspect_artifact(data_directory,request)
                name='__pandora_fixed_geometry_probe__.py'
                source=self.runner.with_name('geometry_probe.py').read_text('utf8')
                run=self._run({name:source},name,None,request_id,data_directory,
                    blender=path.lower().endswith('.stl'),args=[json.dumps(params)],data_read_only=True)
                if run.get('exit_code')!=0 or run.get('failure'):
                    raise RuntimeError('Geometry inspection failed: '+str(run.get('stderr') or run.get('failure'))[-1200:])
                lines=[line[len('PANDORA_GEOMETRY '):] for line in run.get('stdout','').splitlines() if line.startswith('PANDORA_GEOMETRY ')]
                if len(lines)!=1: raise RuntimeError('No unique fixed geometry receipt.')
                checked=json.loads(lines[0]);after=self._inspect_artifact(data_directory,request)
                if checked.get('sha256')!=before['sha256'] or after['sha256']!=before['sha256']:
                    raise RuntimeError('Geometry changed during inspection.')
                result.update(checked)
                result['evidence']=[{'area':'data','path':path,'sha256':before['sha256'],'bytes':before['bytes']}]
            elif operation in COMBINED_RUN_OPERATIONS:
                data_input = self._data_state(data_directory) if data_directory is not None else None
                candidate, preparation = self._prepare_code_run(files, request)
                result['source_execution'] = preparation
                candidate_files = {**files, path: candidate}
                preflight = self._runtime_plan(candidate_files, path, 'run_script', request, candidate_path=path)
                preflight.update(requested_operation=operation)
                if preflight['status'] != 'ready':
                    self._record_runtime_plan(result, preflight)
                else:
                    # The explicit combined operation commits only after a
                    # side-effect-free candidate/runtime check. Failure during
                    # execution keeps this exact saved source for inspection.
                    self._save_files(session, candidate_files)
                    files = candidate_files
                    preparation.update(status='saved_for_execution', source_saved=True,
                                       workspace_changed=preparation['before_sha256'] != preparation['source_sha256'])
                    preflight['source_origin'] = 'execution_input_snapshot'
                    files = self._execute_saved_source(files, path, timeout, request_id, data_directory,
                                                      result, session, request, preflight)
                    self._readback_changed_outputs(data_directory, data_input, result)
                    try:
                        result['output_listing'] = dict(self._list_artifacts(data_directory, {'offset': 0, 'limit': 20}),
                            artifact_origin='persisted_directory_listing', correctness_verified=False)
                    except (OSError, ValueError) as exc:
                        result['output_listing_error'] = str(exc)[:300]
            elif operation in {'write', 'append', 'edit', 'replace_lines'}:
                before = files.get(path)
                if operation == 'write': candidate = request['content']
                elif operation == 'append': candidate = (before or '') + request['content']
                elif operation == 'edit': candidate = exact_edit(files[path], request['old'], request['new'], path=path)
                else: candidate = replace_lines(files[path], request)
                if before is not None and operation in {'edit', 'replace_lines'}:
                    require_changed(before, candidate, line=request.get('start_line'))
                if path.lower().endswith('.py'):
                    checked = syntax_check(path, candidate, origin='candidate_source')
                    result['syntax_check'] = checked
                    # Staged writes and multi-error repairs may remain invalid.
                    # A focused edit must never regress a valid saved program.
                    if operation in {'edit', 'replace_lines'} and not checked['ok']:
                        previous = syntax_check(path, before)
                        result['syntax_before'] = previous
                        if previous['ok']:
                            raise SourceEditError('The proposed edit introduces a Python syntax error; the saved source was preserved.',
                                'syntax_regression', before, line=checked.get('line'))
                files[path] = candidate
                self._save_files(session, files)
                result['source_edit'] = {'source': 'pandora.workspace_edits', 'status': 'committed',
                    'workspace_changed': before != candidate, 'operation': operation,
                    'before_sha256': source_sha256(before) if before is not None else None,
                    'content_sha256': source_sha256(candidate),
                    **({key: request[key] for key in ('start_line', 'end_line')} if operation == 'replace_lines' else {})}
                result.update(workspace_file_location('work', path), code_executed=False, artifact_created=False)
                result['next_read'] = {'action': 'mini_task', 'parameters': {
                    'operation': 'read', 'path': '/work/' + path, 'offset': 0}}
            elif operation == "delete":
                del files[path]
                self._save_files(session, files)
            else:
                if path not in files: raise FileNotFoundError(path)
                data_input = self._data_state(data_directory) if data_directory is not None else None
                preflight = self._runtime_plan(files, path, operation, request)
                files = self._execute_saved_source(files, path, timeout, request_id, data_directory,
                                                  result, session, request, preflight)
                self._readback_changed_outputs(data_directory, data_input, result)
            if operation not in {'slicer_profiles', 'slice_model', 'validate_gcode'}:
                result["ok"] = operation not in RUN_OPERATIONS or result.get("exit_code") == 0
        except Exception as exc:
            result["error_type"] = type(exc).__name__
            result['error'] = str(exc)[:1000]
            if operation == 'list_artifacts' and isinstance(exc, (NotADirectoryError, FileNotFoundError)):
                failure = self._missing_artifact_directory(files, request)
                result.update(failure['requested'], listing_failure=failure)
                result['error'] = 'No saved output directory at ' + failure['requested']['canonical_path']
            if operation in {'read', 'read_lines', 'inspect_artifact'} and isinstance(exc, FileNotFoundError):
                result.update(workspace_file_location('data' if operation == 'inspect_artifact' else 'work', path))
                result['error'] = 'No saved file at ' + result['canonical_path']
                result['read_failure'] = self._missing_read(files, data_directory, request)
            if isinstance(exc, SourceEditError):
                result['source_edit'] = exc.details
                if operation in {'edit', 'replace_lines'} | COMBINED_RUN_OPERATIONS:
                    result['failure_stage'] = 'source_edit_preflight'
                    result['execution_started'] = False
            if result.get('execution_attempted') and not result.get('execution_started'):
                # The runner records its child PID immediately after spawning.
                # Preflight/commit/setup failures must not count as execution.
                with closing(self._db()) as db:
                    child = db.execute('SELECT pid FROM requests WHERE id=?', (request_id,)).fetchone()
                result['execution_started'] = bool(child and child['pid'] is not None)
        result["data_after"] = self._data_revision(data_directory)
        result["after_manifest"] = manifest(self._files(session))
        result["duration_seconds"] = round(time.monotonic()-started,6)
        with closing(self._db()) as db:
            db.execute("UPDATE requests SET state='complete',result=?,pid=NULL WHERE id=?",
                       (json.dumps(result,ensure_ascii=False),request_id));db.commit()
        return result

    @staticmethod
    def _prepare_code_run(files, request):
        path, operation, expected = request['path'], request['operation'], request['expected_sha256']
        previous = files.get(path)
        before = source_sha256(previous) if previous is not None else None
        if expected == 'new' and previous is not None:
            raise SourceEditError(f'{path} already exists, so expected_sha256 "new" does not apply. Run the saved file '
                                  'with run_python, save new code under a new file name, or pass its current sha256 '
                                  '(source_edit.content_sha256) as expected_sha256 to replace it.',
                                  'stale_source', previous, expected_sha256=expected)
        if expected != 'new' and before != expected:
            raise SourceEditError('The execution source precondition is stale; inspect the current file before replacing and running it.',
                                  'stale_source', previous or '', expected_sha256=expected)
        if operation == 'execute_code':
            candidate = request['content']
            if previous is not None:
                guard_source_edit(previous, candidate, path=path)
        else:
            if previous is None:
                raise FileNotFoundError(path)
            params = {key: request[key] for key in ('path', 'expected_sha256', 'start_line', 'end_line', 'replacement')}
            candidate = replace_lines(previous, dict(params, operation='replace_lines'))
        return candidate, {'source': 'pandora.workspace_execution', 'status': 'candidate_only', 'path': path,
            'operation': operation, 'expected_sha256': expected, 'before_sha256': before,
            'source_sha256': source_sha256(candidate), 'source_saved': False, 'workspace_changed': False}

    def _runtime_plan(self, files, path, operation, request, *, candidate_path=None):
        status = self.status()
        return script_runtime_plan(files, path, operation,
            {'python': status['execution_available'], 'cad_python': status['cad_available'],
             'blender': status['blender_available']}, args=request.get('args', []),
            timeout_seconds=request.get('timeout_seconds'), candidate_path=candidate_path)

    def _readback_changed_outputs(self, directory, before, result):
        """Read actual changed output bytes; never infer correctness from filenames."""
        after = self._data_state(directory) if directory is not None else None
        report = {'source': 'pandora.workspace_execution', 'status': 'unavailable',
                  'correctness_verified': False, 'observations_limit': 8}
        result['artifact_readback'] = report
        result['artifact_observations'] = []
        if before is None or after is None:
            report['reason'] = 'The output directory revision could not be read.'
            return
        prior = {row[0]: row for row in before}
        changed = sorted(row[0] for row in after if stat.S_ISREG(row[2]) and prior.get(row[0]) != row)
        version = digest(sorted(after))
        errors = []
        for path in changed[:8]:
            try:
                observed = self._inspect_artifact(directory, {'path': path, 'offset': 0, 'limit': 256})
                result['artifact_observations'].append(dict(observed, operation='inspect_artifact', ok=True,
                                                          data_before=version, data_after=version))
            except (OSError, ValueError, RuntimeError) as exc:
                errors.append({'path': path, 'error': str(exc)[:300]})
        final = self._data_revision(directory)
        report.update(status='observed' if not errors and len(changed) <= 8 and final == version else 'partial',
                      data_version=version, unchanged_during_readback=final == version,
                      changed_files=len(changed), omitted=max(0, len(changed)-8), errors=errors)

    def _cad_probe(self, request_id, args, prefix):
        # Workspace modules and /data are absent, so user source cannot shadow
        # the installed libraries or manufacture a diagnostic contract.
        probe_name = '__pandora_installed_cad_api__.py'
        run = self._run({probe_name: self.cad_api_probe.read_text('utf8')}, probe_name,
                        None, request_id, None, blender=False, args=args)
        if run.get('exit_code') != 0 or run.get('failure'):
            raise RuntimeError('Installed CAD API inspection failed: ' + str(run.get('stderr') or run.get('failure'))[-800:])
        rows = [line[len(prefix):] for line in str(run.get('stdout', '')).splitlines() if line.startswith(prefix)]
        if len(rows) != 1:
            raise RuntimeError('The fixed CAD API probe returned no unique metadata result.')
        result = json.loads(rows[0])
        if not isinstance(result, dict):
            raise RuntimeError('The fixed CAD API probe returned invalid metadata.')
        return result

    def _attach_cad_contract(self, result, request_id, *, origin, symbol=None):
        try:
            evidence = self._cad_probe(request_id, ['--contract'] + ([symbol] if symbol else []), CONTRACT_PREFIX)
            evidence['origin'] = origin
            if not valid_contract(evidence, origin=origin, requested_symbol=symbol):
                raise RuntimeError('The fixed CAD contract probe returned mismatched metadata.')
            result['installed_api_evidence'] = evidence
        except (OSError, ValueError, RuntimeError) as exc:
            # A documentation failure must not replace the original execution
            # failure, alter saved source or pretend that an API was verified.
            result['installed_api_evidence_error'] = str(exc)[-800:]

    @staticmethod
    def _document_record(run, params):
        """Accept only the single bounded record emitted by the fixed entrypoint."""
        if run.get('structured_receipt_error'):
            raise RuntimeError(run['structured_receipt_error'])
        records = run.get('structured_receipts', [])
        if len(records) != 1 or len(records[0]) > MAX_STRUCTURED_RECEIPT:
            raise RuntimeError('No unique bounded document receipt')
        checked = json.loads(records[0])
        if run.get('exit_code') != 0 or run.get('failure') or not isinstance(checked, dict) or checked.get('ok') is not True:
            diagnostic = checked.get('error') if isinstance(checked, dict) else None
            raise RuntimeError('Document operation failed: ' + str(diagnostic or run.get('stderr') or run.get('failure'))[-1200:])
        if (checked.get('source') != 'pandora.documents' or checked.get('operation') != params['operation']
                or checked.get('path') != params['path'] or checked.get('correctness_verified') is not False):
            raise RuntimeError('Fixed document receipt has mismatched metadata')
        return checked

    @staticmethod
    def _document_preflight(params, directory, files, receipt):
        """Validate source and destination names without creating or opening outputs."""
        try:
            from .document_contract import DOCUMENT_RECOVERY
            from .document_templates import get_template
            from .harley_documents import FORMATS, _json_spec, build_paths, relative, safe_path
        except ImportError:
            from document_contract import DOCUMENT_RECOVERY
            from document_templates import get_template
            from harley_documents import FORMATS, _json_spec, build_paths, relative, safe_path

        operation, path = params['operation'], params['path']
        issue = 'invalid_document'
        try:
            if operation == 'document_inspect':
                try:
                    target = safe_path(directory, path, existing=True)
                except FileNotFoundError:
                    parent = (directory / path).parent
                    if not parent.is_dir():
                        issue = 'missing_directory'
                        raise FileNotFoundError('No saved output directory at /data/' + parent.relative_to(directory).as_posix()) from None
                    issue = 'missing_document'
                    raise FileNotFoundError('No saved document at /data/' + path) from None
                if target.suffix.lower().lstrip('.') not in FORMATS:
                    raise ValueError('Supported documents are PDF, DOCX, PPTX and XLSX')
                return

            if operation == 'document_template':
                issue = 'source_conflict'
                relative(path, 'work')
                if (path in files or any(p.as_posix() in files for p in PurePosixPath(path).parents)
                        or any(name.startswith(path + '/') for name in files)):
                    raise FileExistsError('Template path conflicts with saved source at /work/' + path)
                issue = 'invalid_template'
                spec = get_template(params['name'], output=params.get('output'))
            else:
                if path not in files:
                    issue = 'missing_spec'
                    raise FileNotFoundError('No saved document specification at /work/' + path)
                issue = 'invalid_spec'
                relative(path, 'work')
                spec = _json_spec(files[path].encode('utf8'))
            names = build_paths(spec)
            # A template is editable /work text even without a mounted data volume.
            # Only the authorized builder creates missing parents after validation.
            if directory is not None:
                issue = 'invalid_output'
                for name in names:
                    if safe_path(directory, name).exists():
                        issue = 'output_conflict'
                        raise FileExistsError('Document output already exists at /data/' + name)
            return spec
        except (OSError, ValueError, RecursionError) as exc:
            if receipt is not None:
                receipt.update(execution_started=False, artifact_created=False, code_executed=False,
                    failure_stage='document_preflight', correctness_verified=False,
                    document_preflight={'source': 'pandora.documents', 'status': issue,
                                        'operation': operation, 'path': path},
                    recovery=DOCUMENT_RECOVERY[issue])
            if isinstance(exc, OSError) and exc.filename is not None:
                raise ValueError('Document path is inaccessible. Check the selected workspace path.') from None
            raise

    def _document_operation(self, params, request_id, directory, files, *, receipt=None):
        """Rehash and reopen actual documents; never attest a file-authored report."""
        if not self._documents_available():
            raise RuntimeError('The isolated document runtime is unavailable')
        operation, path = params['operation'], params['path']
        inputs, expected, output = {}, [], params.get('output')
        edited_source = None
        if operation in {'document_build', 'document_edit'}:
            if operation == 'document_build':
                specification = self._document_preflight(params, directory, files, receipt)
            else:
                if path not in files:
                    raise FileNotFoundError('No saved document specification at /work/' + path)
                specification = json.loads(files[path])
            if not isinstance(specification, dict):
                raise ValueError('Document specification must be a JSON object')
            output = specification.get('output')
            if isinstance(output, str) and output.startswith('/data/'):
                output = output[6:]
            output = relative_path(output)
            expected = [output, output + '.manifest.json']
            inputs = {path: files[path]}
            before = {'area': 'work', 'path': path, 'sha256': source_sha256(files[path]),
                      'bytes': len(files[path].encode('utf8'))}
            if operation == 'document_edit':
                original = specification.get('source')
                if isinstance(original, str) and original.startswith('/data/'):
                    original = original[6:]
                original = relative_path(original)
                observed = self._inspect_artifact(directory, {'path': original})
                edited_source = {key: observed[key] for key in ('path', 'sha256', 'bytes')}
                if specification.get('source_sha256') != edited_source['sha256']:
                    raise ValueError('Document source revision changed; inspect before editing')
        else:
            if operation == 'document_inspect':
                self._document_preflight(params, directory, files, receipt)
            observed = self._inspect_artifact(directory, {'path': path})
            before = {key: observed[key] for key in ('path', 'sha256', 'bytes')}
            before['area'] = 'data'
            if operation == 'document_calculate':
                expected = [output, output + '.manifest.json']
        for name in expected or ([output] if operation == 'document_render' else []):
            if self._artifact_target(directory, name).exists():
                raise FileExistsError('Document output already exists; choose a new revision: ' + name)
        run = self._run(inputs, '__fixed_document__', 900, request_id, directory,
                        documents=True, args=[json.dumps(params, allow_nan=False)],
                        data_read_only=operation == 'document_inspect', receipt_prefix='PANDORA_DOCUMENT=')
        checked = self._document_record(run, params)
        if checked.get('source_sha256') != before['sha256']:
            raise RuntimeError('Document receipt does not match the saved source bytes')
        source_assets = []
        declared_assets = checked.get('source_assets', [])
        if not isinstance(declared_assets, list) or len(declared_assets) > 4000:
            raise RuntimeError('Document asset declarations exceed the supported bound')
        for asset in declared_assets:
            if not isinstance(asset, dict) or asset.get('provenance') != 'captured_local_image_bytes':
                raise RuntimeError('Document source asset lacks captured-byte provenance')
            observed = self._inspect_artifact(directory, {'path': asset.get('path')})
            if observed['sha256'] != asset.get('sha256') or observed['bytes'] != asset.get('bytes'):
                raise RuntimeError('Document source asset differs from the captured bytes')
            source_assets.append({'area': 'data', 'path': asset['path'], 'sha256': observed['sha256'], 'bytes': observed['bytes']})
        if operation == 'document_edit':
            if checked.get('edited_source') != edited_source:
                raise RuntimeError('Document edit source differs from the inspected revision')
            if self._inspect_artifact(directory, {'path': edited_source['path']})['sha256'] != edited_source['sha256']:
                raise RuntimeError('Original document changed during editing')
        elif operation != 'document_build':
            if self._inspect_artifact(directory, {'path': path})['sha256'] != before['sha256']:
                raise RuntimeError('Source document changed during execution')
        if operation != 'document_inspect' and checked.get('output') != output:
            raise RuntimeError('Document receipt declares a different output')
        if operation == 'document_render':
            total, offset = checked.get('total_pages'), params.get('offset', 0)
            limit = params.get('limit', 10)
            if type(total) is not int or total < 0 or offset > total:
                raise RuntimeError('Document renderer returned an invalid page count')
            end = min(total, offset + limit)
            expected = ([output + '/document.pdf'] if not path.lower().endswith('.pdf') else [])
            expected += [output + '/page-%04d.png' % (index + 1) for index in range(offset, end)]
            expected.append(output + '/manifest.json')
            if (checked.get('offset') != offset or checked.get('limit') != limit
                    or checked.get('next_offset') != (end if end < total else None)
                    or checked.get('more_pages') is not (end < total)):
                raise RuntimeError('Document preview pagination does not match the request')
        declared = checked.get('artifacts')
        if (not isinstance(declared, list) or len(declared) != len(expected)
                or any(not isinstance(row, dict) for row in declared)
                or [row.get('path') for row in declared] != expected):
            raise RuntimeError('Document output declarations are incomplete or unexpected')
        outputs = []
        for name, claim in zip(expected, declared):
            observed = self._inspect_artifact(directory, {'path': name})
            if observed['sha256'] != claim.get('sha256') or observed['bytes'] != claim.get('bytes'):
                raise RuntimeError('Document output does not match its persisted bytes')
            if name.lower().endswith('.png') and (observed.get('format') != 'PNG'
                    or observed.get('width', 0) <= 0 or observed.get('height', 0) <= 0):
                raise RuntimeError('Document preview is not a readable PNG')
            outputs.append({'area': 'data', 'path': name, 'sha256': observed['sha256'], 'bytes': observed['bytes']})
        if expected:
            manifest_path = expected[-1]
            target = self._artifact_target(directory, manifest_path)
            if checked.get('manifest_path') != manifest_path or target.stat().st_size > MAX_STRUCTURED_RECEIPT:
                raise RuntimeError('Document manifest is missing or exceeds the bounded receipt size')
            recorded = json.loads(target.read_text('utf8'))
            if (not isinstance(recorded, dict) or recorded.get('artifacts') != declared[:-1]
                    or any(recorded.get(key) != checked.get(key) for key in
                           ('source', 'operation', 'path', 'source_sha256', 'output', 'source_assets', 'edited_source'))):
                raise RuntimeError('Saved document manifest differs from the fixed runner receipt')
        # A fresh read-only process reads the actual persisted document. This
        # rejects forged/misleading manifest inspection summaries and exercises
        # the document parser independently of the build/conversion process.
        readback_path = (output if operation in {'document_build', 'document_edit', 'document_calculate'} else
                         output + '/document.pdf' if operation == 'document_render' and not path.lower().endswith('.pdf') else path)
        readback_params = {'operation': 'document_inspect', 'path': readback_path,
                           'offset': params.get('offset', 0), 'limit': params.get('limit', 20)}
        if operation == 'document_inspect':
            readback = checked
        else:
            readback_run = self._run({}, '__fixed_document_readback__', 300, request_id, directory,
                documents=True, args=[json.dumps(readback_params)], data_read_only=True,
                receipt_prefix='PANDORA_DOCUMENT=')
            readback = self._document_record(readback_run, readback_params)
        actual = self._inspect_artifact(directory, {'path': readback_path})
        expected_hash = before['sha256'] if readback_path == path and operation not in {'document_build', 'document_edit'} else next(
            row['sha256'] for row in outputs if row['path'] == readback_path)
        if (actual['sha256'] != expected_hash or readback.get('source_sha256') != expected_hash
                or readback.get('reopened') is not True or not isinstance(readback.get('inspection'), dict)
                or readback['inspection'].get('sha256') != expected_hash
                or readback['inspection'].get('bytes') != actual['bytes']):
            raise RuntimeError('Independent document reopen does not match its persisted bytes')
        checked['inspection'] = readback['inspection']
        calculation = {}
        if operation == 'document_calculate':
            inspection = readback['inspection']
            verified = (checked.get('recalculated') is True
                        and inspection.get('missing_cached_formula_count') == 0
                        and inspection.get('formula_error_count') == 0
                        and inspection.get('formula_errors') == []
                        and type(inspection.get('formula_count')) is int
                        and inspection.get('cached_formula_count') == inspection['formula_count'])
            calculation = {'recalculated': checked.get('recalculated') is True,
                           'calculation_verified': verified,
                           'calculation_scope': 'persisted_formula_caches_after_isolated_recalculation'}
            checked.update(calculation)
        return {'document_tool': checked, 'execution_started': True, 'exit_code': 0,
                'execution_scope': 'offline_sandbox_documents', 'source_sha256': before['sha256'],
                'outputs': outputs, 'evidence': [before, *([dict(edited_source, area='data')] if edited_source else []), *source_assets, *outputs], 'reopened': True,
                'inspection': readback['inspection'], 'correctness_verified': False,
                **calculation,
                'visual_review_performed': False, 'next_offset': checked.get('next_offset',
                    readback['inspection'].get('next_offset')),
                **({'more_pages': checked['more_pages']} if 'more_pages' in checked else {})}

    def _scene_operation(self, params, request_id, directory):
        """Run fixed scene tooling and attest persisted bytes outside Blender."""
        operation, path = params['operation'], params['path']
        before = self._inspect_artifact(directory, {'path': path})
        source_before = None
        if operation == 'blender_inspect' and params.get('source_path'):
            source_before = self._inspect_artifact(directory, {'path': params['source_path']})
            if source_before['sha256'] != params.get('source_sha256'):
                raise ValueError('Source STL hash changed; inspect the supplied asset before checking reuse.')
        if params.get('expected_sha256', before['sha256']) != before['sha256']:
            raise ValueError('The scene hash changed; inspect the saved scene before editing or previewing it.')
        helper = self.blender_preview if operation == 'blender_preview' else self.blender_scene_tools
        if not helper.is_file():
            raise RuntimeError('The installed Blender scene helper is unavailable; update the fixed guest runtime.')
        requested_output = params.get('output_path')
        if operation == 'blender_preview':
            # The executor serializes requests with its transaction. Preserve
            # existing PNGs AND camera sidecars; never overwrite a prior review.
            params = dict(params)
            original = PurePosixPath(requested_output)
            candidate, revision = original, 2
            while any(self._artifact_target(directory, str(p)).exists() for p in
                      (candidate, candidate.with_suffix('.camera.json'))):
                candidate = original.with_name(original.stem + '_r' + str(revision) + original.suffix)
                revision += 1
            params['output_path'] = str(candidate)
        output_paths = [params['output_path']] if 'output_path' in params else []
        if operation == 'blender_preview':
            output_paths.append(str(Path(params['output_path']).with_suffix('.camera.json')).replace('\\', '/'))
        for output in output_paths:
            if self._artifact_target(directory, output).exists():
                raise ValueError('Output already exists; choose a new revision path: ' + output)
        name = '__pandora_fixed_blender_scene__.py'
        run = self._run({name: helper.read_text('utf8')}, name, None, request_id, directory,
            blender=True, args=['--', json.dumps(params, allow_nan=False)], data_read_only=operation == 'blender_inspect',
            receipt_prefix='PANDORA_BLENDER_SCENE=')
        if run.get('structured_receipt_error'):
            raise RuntimeError(run['structured_receipt_error'])
        lines = run.get('structured_receipts', [line[len('PANDORA_BLENDER_SCENE='):]
            for line in run.get('stdout', '').splitlines() if line.startswith('PANDORA_BLENDER_SCENE=')])
        if run.get('exit_code') != 0 or run.get('failure'):
            diagnostic = run.get('stderr') or run.get('failure') or ('exit code ' + str(run.get('exit_code')))
            if len(lines) == 1 and len(lines[0]) <= 512 * 1024:
                try:
                    failure = json.loads(lines[0])
                    if isinstance(failure, dict) and failure.get('ok') is False and isinstance(failure.get('error'), str):
                        diagnostic = failure['error']
                except (ValueError, RecursionError):
                    pass
            raise RuntimeError('Blender scene operation failed: ' + str(diagnostic)[-1200:])
        if len(lines) != 1 or len(lines[0]) > 512 * 1024:
            raise RuntimeError('No unique bounded Blender scene receipt.')
        checked = json.loads(lines[0])
        expected_source = 'pandora.blender_preview' if operation == 'blender_preview' else 'pandora.blender_scene'
        if (not isinstance(checked, dict) or checked.get('ok') is not True
                or checked.get('operation') != operation or checked.get('source') != expected_source
                or checked.get('correctness_verified') is not False):
            raise RuntimeError('The fixed Blender scene helper returned mismatched metadata.')
        after = self._inspect_artifact(directory, {'path': path})
        if before['sha256'] != after['sha256']:
            raise RuntimeError('Input scene changed during the scene operation.')
        source_geometry = None
        if source_before is not None:
            source_after = self._inspect_artifact(directory, {'path': params['source_path']})
            source_geometry = checked.get('source_geometry')
            if (source_before['sha256'] != source_after['sha256'] or not isinstance(source_geometry, dict)
                    or source_geometry.get('source') != 'pandora.source_geometry_check'
                    or source_geometry.get('source_path') != params['source_path']
                    or source_geometry.get('source_sha256') != source_before['sha256']
                    or source_geometry.get('scene_path') != path
                    or source_geometry.get('scene_sha256') != before['sha256']
                    or type(source_geometry.get('passed')) is not bool
                    or source_geometry.get('checked_all_mesh_objects') is not True):
                raise RuntimeError('Source geometry receipt does not match the unchanged source and scene bytes.')
        if operation == 'blender_preview':
            scene = checked.get('scene') or {}
            if (scene.get('path') != path or scene.get('sha256_before') != before['sha256']
                    or scene.get('sha256_after') != before['sha256'] or scene.get('unchanged') is not True):
                raise RuntimeError('Preview receipt does not match the saved scene.')
            declared = [(checked.get('image') or {}), (checked.get('camera') or {})]
        else:
            if checked.get('path') != path or checked.get('source_sha256') != before['sha256']:
                raise RuntimeError('Scene inspection/edit receipt has the wrong source identity.')
            declared = ([{'path': checked.get('output_path'), 'sha256': checked.get('output_sha256')}]
                        if operation == 'blender_edit' else [])
        outputs = []
        if len(declared) != len(output_paths):
            raise RuntimeError('Scene output declarations are incomplete.')
        for output, claim in zip(output_paths, declared):
            actual = self._inspect_artifact(directory, {'path': output})
            if claim.get('path') != output or claim.get('sha256') != actual['sha256']:
                raise RuntimeError('Scene output does not match its persisted bytes.')
            outputs.append({'area': 'data', 'path': output, 'sha256': actual['sha256'], 'bytes': actual['bytes']})
        lineage = self._assembly_input_evidence(checked.get('assembly_inputs'), directory)
        return {'scene_tool': checked, 'execution_started': True, 'exit_code': run['exit_code'],
                **({'source_geometry': source_geometry} if source_geometry is not None else {}),
                **({'assembly_inputs': lineage} if lineage is not None else {}),
                **({'requested_output_path': requested_output, 'output_path': params['output_path']}
                   if operation == 'blender_preview' else {}),
                'correctness_verified': False, 'scene_modified': operation == 'blender_edit',
                'source_sha256': before['sha256'], 'area': '/data', 'outputs': outputs,
                'evidence': [{'area': 'data', 'path': path, 'sha256': before['sha256'], 'bytes': before['bytes']},
                    *([{'area': 'data', 'path': params['source_path'], 'sha256': source_before['sha256'],
                        'bytes': source_before['bytes']}] if source_before is not None else []), *outputs],
                'next_offset': checked.get('next_offset'),
                'note': 'Fixed sandbox tooling and persisted-byte readback only; visual quality and geometry require separate checks.'}

    def _assembly_input_evidence(self, value, directory):
        """Check declared mesh inputs without treating authored lineage as proof."""
        if value is None:
            return None
        result = {'source': 'pandora.assembly_input_readback', 'status': 'unknown', 'parts': [],
                  'correctness_verified': False, 'geometry_derivation_verified': False}
        if (not isinstance(value, dict) or value.get('source') != 'pandora.assembly' or value.get('version') != 1
                or not isinstance(value.get('parts'), list) or len(value['parts']) > 64):
            result['status'] = 'invalid'
            return result
        result['status'] = value.get('status') if value.get('status') in {'assembled', 'building'} else 'unknown'
        names = set()
        for part in value['parts']:
            if (not isinstance(part, dict) or not isinstance(part.get('name'), str)
                    or not 1 <= len(part['name']) <= 256 or part['name'] in names
                    or not isinstance(part.get('path'), str) or not isinstance(part.get('sha256'), str)
                    or re.fullmatch('[0-9a-f]{64}', part['sha256']) is None):
                result['status'] = 'invalid'
                continue
            names.add(part['name'])
            row = {k:part[k] for k in ('name', 'path', 'sha256')}
            if part.get('fit_method') in {'auto', 'preserve', 'wrap', 'conform'}:
                row['fit_method'] = part['fit_method']
            try:
                path = relative_path(part['path'].removeprefix('/data/'))
                observed = self._inspect_artifact(directory, {'path': path})
                row.update(path=path, observed_sha256=observed['sha256'],
                           input_bytes_match=observed['sha256'] == part['sha256'])
            except (ValueError, OSError, RuntimeError):
                row['input_bytes_match'] = False
            result['parts'].append(row)
        result['input_files_verified'] = (result['status'] == 'assembled' and bool(result['parts'])
                                          and all(row['input_bytes_match'] for row in result['parts']))
        return result

    def _blender_probe(self, request_id, args, prefix):
        probe_name = '__pandora_installed_blender_api__.py'
        run = self._run({probe_name: self.blender_api_probe.read_text('utf8')}, probe_name,
                        None, request_id, None, blender=True, args=args)
        if run.get('exit_code') != 0 or run.get('failure'):
            raise RuntimeError('Installed Blender API inspection failed: ' + str(run.get('stderr') or run.get('failure'))[-800:])
        rows = [line[len(prefix):] for line in str(run.get('stdout', '')).splitlines() if line.startswith(prefix)]
        if len(rows) != 1:
            raise RuntimeError('The fixed Blender API probe returned no unique metadata result.')
        result = json.loads(rows[0])
        if not isinstance(result, dict):
            raise RuntimeError('The fixed Blender API probe returned invalid metadata.')
        return result

    def _attach_blender_contract(self, result, request_id, *, origin, symbol=None):
        try:
            evidence = self._blender_probe(request_id, ['--contract'] + ([symbol] if symbol else []), BLENDER_CONTRACT_PREFIX)
            evidence['origin'] = origin
            if not valid_blender_contract(evidence, origin=origin, requested_symbol=symbol):
                raise RuntimeError('The fixed Blender contract probe returned mismatched metadata.')
            result['installed_blender_api_evidence'] = evidence
        except (OSError, ValueError, RuntimeError) as exc:
            result['installed_blender_api_evidence_error'] = str(exc)[-800:]

    @staticmethod
    def _record_runtime_plan(result, preflight):
        result['runtime_preflight'] = preflight
        result['execution_started'] = False
        result['resolved_operation'] = preflight.get('resolved_operation')
        if preflight['status'] != 'ready':
            result.update(exit_code=None, error=preflight['diagnostic'], error_type={
                'runtime_mismatch': 'RuntimeMismatch', 'runtime_unavailable': 'RuntimeUnavailable',
                'syntax_error': 'SyntaxError', 'source_missing': 'FileNotFoundError'}[preflight['status']])

    def _execute_saved_source(self, files, path, timeout, request_id, data_directory,
                              result, session, request, preflight):
        self._record_runtime_plan(result, preflight)
        if preflight['status'] != 'ready':
            return files
        is_blender = preflight['resolved_operation'] == 'run_blender'
        scene_input = request.get('scene_input')
        if scene_input:
            if not is_blender:
                raise ValueError('scene_input requires a Blender script; no script was executed.')
            observed_input = self._inspect_artifact(data_directory, {'path': scene_input})
            if observed_input['sha256'] != request['expected_scene_sha256']:
                raise ValueError('Scene input changed since inspection; no script was executed.')
            result['scene_input'] = {'path': scene_input, 'sha256': observed_input['sha256'],
                'bytes': observed_input['bytes'], 'scope': 'explicit_readonly_scene_input',
                'scripts_enabled': False, 'correctness_verified': False}
        scene_output = request.get('scene_output')
        if scene_output:
            result['editable_scene'] = {'status': 'failed', 'path': scene_output,
                'reopened': False, 'correctness_verified': False}
            if not is_blender:
                raise ValueError('scene_output requires a Blender script; no script was executed.')
            target = self._artifact_target(data_directory, scene_output)
            if target.exists():
                raise FileExistsError('scene_output already exists; choose a new .blend revision path. No script was executed.')
        elif is_blender:
            result['editable_scene'] = {'status': 'not_requested', 'reopened': False,
                'correctness_verified': False,
                'note': 'No final editable-scene checkpoint requested. Printing a filename or exporting an STL/render does not save a .blend. For a design build set scene_output to a new /data-relative .blend path.'}
        result['execution_input_manifest'] = manifest(files)
        result['execution_attempted'] = True
        run = self._run(files, path, timeout, request_id, data_directory,
                        blender=is_blender, args=request.get('args', []),
                        **({'system_python': True} if preflight.get('selected_runtime') == 'python'
                           and {'harley_cv','cv2'}.intersection(preflight.get('runtime_imports', ())) else {}),
                        **({'scene_input': scene_input, 'scene_input_sha256': request['expected_scene_sha256']} if scene_input else {}),
                        **({'scene_output': scene_output} if scene_output else {}))
        result['execution_started'] = True
        if run.get('exit_code') != 0 or run.get('failure'):
            failure_source = runtime_failure_context(files, run.get('stderr'))
            if failure_source is not None:
                result['failure_source'] = failure_source
            if preflight.get('required_runtime') == 'cad_python' and run.get('failure') != 'cancelled':
                lookup = cad_error_lookup(run.get('stderr'))
                if lookup is not None:
                    result['api_lookup'] = lookup
                    self._attach_cad_contract(result, request_id, origin='host_runtime_diagnostic', symbol=lookup['symbol'])
            elif preflight.get('required_runtime') == 'blender' and run.get('failure') != 'cancelled':
                recovery = self._runtime_scene_path_recovery(data_directory, run.get('stderr'))
                if recovery is not None:
                    result['runtime_path_recovery'] = recovery
                lookup = blender_error_lookup(run.get('stderr'))
                if lookup is not None:
                    result['blender_api_lookup'] = lookup
                    self._attach_blender_contract(result, request_id, origin='host_blender_runtime_diagnostic', symbol=lookup['symbol'])
        exported = run.pop('exported', None)
        result.update(run)
        if scene_input:
            after_input = self._inspect_artifact(data_directory, {'path': scene_input})
            result['scene_input']['unchanged'] = after_input['sha256'] == request['expected_scene_sha256']
            if not result['scene_input']['unchanged']:
                raise RuntimeError('The original input scene changed during execution.')
        if exported is not None:
            self._save_files(session, exported)
            files = exported
        if scene_output and run.get('exit_code') == 0 and not run.get('failure'):
            try:
                result['editable_scene'] = self._readback_saved_scene(
                    data_directory, scene_output, request_id, preflight.get('source_sha256'))
            except (OSError, ValueError, RuntimeError) as exc:
                result['editable_scene']['error'] = str(exc)[:600]
                raise RuntimeError('Requested editable-scene checkpoint was not verified: ' + str(exc)[:600]) from exc
        if run.get('failure'):
            raise RuntimeError(run['failure'])
        return files

    def _readback_saved_scene(self, directory, path, request_id, source_sha256):
        before = self._inspect_artifact(directory, {'path': path})
        name = '__pandora_saved_scene_readback__.py'
        checked = self._run({name: SCENE_READBACK_SOURCE}, name, None, request_id, directory,
                            blender=True, args=[path], data_read_only=True)
        if checked.get('exit_code') != 0 or checked.get('failure'):
            raise RuntimeError('Saved scene could not reopen: ' + str(checked.get('stderr') or checked.get('failure'))[-800:])
        lines = [line[len('PANDORA_SAVED_SCENE='):] for line in checked.get('stdout', '').splitlines()
                 if line.startswith('PANDORA_SAVED_SCENE=')]
        if len(lines) != 1:
            raise RuntimeError('Missing unique independent scene reopen receipt.')
        summary = json.loads(lines[0])
        if (not isinstance(summary, dict) or summary.get('path') != path or summary.get('reopened') is not True
                or summary.get('correctness_verified') is not False):
            raise RuntimeError('Saved scene reopen receipt did not match the requested path.')
        after = self._inspect_artifact(directory, {'path': path})
        if before['sha256'] != after['sha256']:
            raise RuntimeError('Saved scene changed during readback.')
        return {'source': 'pandora.blender_scene_save', 'status': 'saved_reopened', 'path': path, 'area': 'data',
                'sha256': after['sha256'], 'bytes': after['bytes'], 'source_sha256': source_sha256,
                'reopened': True, 'new_revision': True, 'scene_summary': summary,
                'correctness_verified': False, 'external_dependencies_verified': False,
                'note': 'Final-scene checkpoint from this script execution, independently reopened with scripts disabled. Mesh/render correspondence, external dependencies, visual quality and printability need separate checks.'}

    @staticmethod
    def _start_tick(pid):
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")",1)[1].split()[19]

    def cancel(self, session_id):
        session_id = identifier(session_id)
        killed = []
        with closing(self._db()) as db:
            rows = db.execute("SELECT id,pid,start_tick FROM requests WHERE session=? AND state='running'", (session_id,)).fetchall()
            db.execute("UPDATE requests SET cancelled=1 WHERE session=? AND state='running'", (session_id,));db.commit()
        for row in rows:
            if row["pid"]:
                try:
                    if self._start_tick(row["pid"]) == row["start_tick"] and os.getpgid(row["pid"]) == row["pid"]:
                        os.killpg(row["pid"],signal.SIGKILL);killed.append(row["id"])
                except ProcessLookupError: pass
                except FileNotFoundError: pass
        return {"session_id":session_id,"cancelled_requests":[row["id"] for row in rows],"killed_requests":killed}

    def _run(self, files, path, timeout, request_id, data_directory=None, *, blender=False, slicer=False, documents=False, args=(), data_read_only=False, scene_output=None, scene_input=None, scene_input_sha256=None, receipt_prefix=None, system_python=False):
        import resource
        cad = not system_python and not blender and not slicer and not documents and self._cad_available()
        document_helpers = documents or (not blender and not slicer and self._documents_available())
        processes = _process_limit()
        vision_helper = self.runner.with_name('harley_cv.py')
        def limits():
            address_space = 4 * 1024**3
            resource.setrlimit(resource.RLIMIT_AS,(address_space,address_space))
            # No elapsed-time or CPU-time cutoff. Explicit cancellation and
            # non-time resource limits still apply to every child process.
            resource.setrlimit(resource.RLIMIT_FSIZE,(MAX_DATA_FILE_BYTES,) * 2)
            resource.setrlimit(resource.RLIMIT_NOFILE,(256,256))
            resource.setrlimit(resource.RLIMIT_NPROC,(processes,processes))
        with tempfile.TemporaryDirectory(prefix="input-",dir=self.root) as folder:
            for name,content in files.items():
                target=Path(folder)/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_text(content,"utf8")
            read_fd,write_fd=os.pipe()
            command=["/usr/bin/bwrap","--unshare-all","--die-with-parent","--new-session","--cap-drop","ALL",
                "--ro-bind","/usr","/usr","--symlink","usr/lib","/lib","--symlink","usr/lib64","/lib64",
                "--proc","/proc","--dev","/dev","--size",str(512 * 1024**2 if slicer or documents else 128 * 1024**2 if blender else 8388608),"--tmpfs","/tmp",
                "--size",str(4 * MAX_WORKSPACE_BYTES),"--tmpfs","/work",
                *(["--ro-bind" if data_read_only else "--bind",str(data_directory),"/data"] if data_directory is not None else []),
                *(['--ro-bind', str(self._artifact_target(data_directory, scene_input)), '/data/' + scene_input] if scene_input else []),
                "--ro-bind",folder,"/input",
                *(['--ro-bind',str(vision_helper),'/skills/harley_cv.py']
                  if not (blender or slicer or documents) and vision_helper.is_file() else []),
                *(["--ro-bind",str(self.blender_skills),"/skills/harley_blender.py"] if blender else []),
                *([part for helper in (self.blender_scene_tools, self.blender_preview, self.blender_geometry,
                                      self.runner.with_name('source_geometry_check.py')) if helper.is_file()
                   for part in ('--ro-bind', str(helper), '/skills/' + helper.name)] if blender else []),
                *(['--ro-bind', str(self.slicer_runtime), '/opt/pandora-slicer'] if slicer else []),
                *([part for name in ('slicer_runner.py', 'slicer_backend.py', 'slicer_profiles.py', 'slicer_gcode.py')
                   for part in ('--ro-bind', str(self.runner.with_name(name)), '/skills/' + name)] if slicer else []),
                *(['--ro-bind', str(self.document_runtime), '/opt/pandora-documents'] if document_helpers else []),
                *([part for name in ('/etc/fonts', '/var/cache/fontconfig', '/etc/libreoffice') if Path(name).is_dir()
                   for part in ('--ro-bind', name, name)] if documents else []),
                *([part for name in (DOCUMENT_FIXED_HELPERS if documents else DOCUMENT_HELPERS)
                   for part in ('--ro-bind', str(self.runner.with_name(name)), '/skills/' + name)] if document_helpers else []),
                *(['--ro-bind', str(self.cad_runtime), '/opt/mini-harley-cad',
                   '--ro-bind', str(self.cad_skills), '/skills/harley_cad.py'] if cad else []),
                *(['--ro-bind', str(self.assembly_skills), '/skills/harley_assembly.py',
                   '--ro-bind', str(self.assembly_contract), '/skills/assembly_design.py']
                  if cad and self.assembly_skills.is_file() and self.assembly_contract.is_file() else []),
                *(['--ro-bind', str(self.fabrication_skills), '/skills/print_workshop.py'] if blender or cad else []),
                "--ro-bind",str(self.runner),"/runner.py","--remount-ro","/proc","--remount-ro","/dev",
                "--remount-ro","/","--chdir","/work","--clearenv","--setenv","PATH","/usr/bin",
                "--setenv","HOME","/tmp","--setenv","MALLOC_ARENA_MAX","2",
                *(['--setenv', 'PANDORA_DOCUMENT_OFFICE_SANDBOX', '1'] if documents else []),
                *(['--setenv', 'PANDORA_SCENE_OUTPUT', scene_output] if scene_output else []),
                *(['--setenv', 'PANDORA_SCENE_INPUT', scene_input, '--setenv', 'PANDORA_SCENE_INPUT_SHA256', scene_input_sha256] if scene_input else []),
                *(['--setenv', 'LD_LIBRARY_PATH', _math_libraries()]
                  if blender or not (slicer or documents or cad) else []),
                '--setenv','OPENCV_FOR_THREADS_NUM','1',
                "--setenv","OPENBLAS_NUM_THREADS","1","--setenv","OMP_NUM_THREADS","1",
                '--setenv', 'NUMBA_NUM_THREADS', '1', "--",
                *(["/usr/bin/blender","--background","--factory-startup","--disable-autoexec","-t","2",
                   "--python-exit-code","70","--python","/runner.py","--"]
                  if blender else ['/opt/pandora-documents/bin/python' if documents else '/usr/bin/python3',
                                   '-I', '-B', '/skills/document_runner.py' if documents else '/skills/slicer_runner.py' if slicer else '/runner.py']),
                *([] if slicer or documents else ["/work/"+path]),str(write_fd),*args]
            try:
                process=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                    pass_fds=(write_fd,),start_new_session=True,preexec_fn=limits)
            except BaseException:
                os.close(read_fd);os.close(write_fd);raise
            os.close(write_fd)
            with closing(self._db()) as db:
                db.execute("UPDATE requests SET pid=?,start_tick=? WHERE id=?",(process.pid,self._start_tick(process.pid),request_id));db.commit()
                cancelled=bool(db.execute("SELECT cancelled FROM requests WHERE id=?",(request_id,)).fetchone()[0])
            selector=selectors.DefaultSelector()
            streams={"stdout":process.stdout,"stderr":process.stderr,"export":read_fd}
            buffers={name:bytearray() for name in streams}
            receipt_capture = _ReceiptCapture(receipt_prefix) if receipt_prefix else None
            clipped = set()
            for name,stream in streams.items():
                descriptor=stream if isinstance(stream,int) else stream.fileno()
                os.set_blocking(descriptor,False);selector.register(descriptor,selectors.EVENT_READ,name)
            # Keep the legacy timeout argument for callers; it is not enforced.
            failure="cancelled" if cancelled else None
            try:
                while selector.get_map():
                    if failure and process.poll() is None:
                        try:os.killpg(process.pid,signal.SIGKILL)
                        except ProcessLookupError:pass
                    for key,_ in selector.select(.05):
                        chunk=os.read(key.fd,8192)
                        if not chunk: selector.unregister(key.fd);continue
                        name=key.data;limit=MAX_EXPORT if name=="export" else MAX_OUTPUT
                        if name == 'stdout' and receipt_capture is not None:
                            receipt_capture.feed(chunk)
                        if name != "export":
                            buffers[name].extend(chunk)
                            if len(buffers[name]) > limit:
                                del buffers[name][:-limit]
                                clipped.add(name)
                            continue
                        if len(buffers[name])+len(chunk)>limit:
                            failure="output_limit";chunk=chunk[:max(0,limit-len(buffers[name]))]
                        buffers[name].extend(chunk)
                    if process.poll() is not None and not selector.get_map():break
                return_code=process.wait(timeout=2)
            finally:
                selector.close();os.close(read_fd)
                process.stdout.close();process.stderr.close()
                if process.poll() is None:
                    os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=2)
            with closing(self._db()) as db:
                if db.execute("SELECT cancelled FROM requests WHERE id=?",(request_id,)).fetchone()[0]:failure="cancelled"
            result={"exit_code":return_code,"stdout":buffers["stdout"].decode("utf8",errors="replace"),
                    "stderr":buffers["stderr"].decode("utf8",errors="replace"),"failure":failure,
                    "artifact_origin":"sandbox_export_untrusted","verified_inputs":manifest(files)}
            if clipped:
                result["truncated_logs"] = sorted(clipped)
            if receipt_capture is not None:
                receipt_capture.finish_line()
                result['structured_receipts'] = receipt_capture.records
                if receipt_capture.error:
                    result['structured_receipt_error'] = receipt_capture.error
            if not failure:
                try:
                    payload=json.loads(buffers["export"])
                    if not isinstance(payload,dict) or set(payload)!={"files"}:raise ValueError("Invalid export fields")
                    result["exported"]=validate_files(payload["files"])
                except Exception:result["failure"]="invalid_artifact_export"
            return result
