"""Disk-backed graph staging used only while importing an inactive profile."""
from __future__ import annotations

import json
from contextlib import contextmanager
import hashlib
import os
from pathlib import Path
import tempfile
import time
import uuid

from .ram_memory import (RamCheckpointStore, checkpoint_maintenance,
                         rebind_backup_identity_after_restore, _identity)

_PAGE_SIZE = 64
_FIELDS = {'ResearchWorkspace': ('path',), 'Activity': ('payload',),
           'WorkItem': ('payload',), 'HarnessRun': ('payload',),
           'WorkEligibility': ('payload',)}


class _DiskRestoreStore(RamCheckpointStore):
    """Keep checkpoint integrity/fallback/publication, with evictable disk pages.

    The imported native migration backup stays unchanged. This staging database
    is discarded after publishing the latest portable checkpoint; it never
    becomes an active agent database.
    """
    def __init__(self, path, staging, *, progress):
        self.staging = Path(staging)
        def restore_progress(message):
            labels = {'Allocating the RAM knowledge graph':'Allocating the bounded restore buffer',
                      'Loading saved knowledge and memories into RAM':'Loading saved memory into temporary disk storage'}
            progress(labels.get(message, message))
        super().__init__(path, buffer_pool_mib=256, startup_progress=restore_progress)

    def _open_empty(self):
        import kuzu
        path = self.staging / (uuid.uuid4().hex + '.kuzu')
        self.staged_path = path
        self.db = kuzu.Database(str(path), buffer_pool_size=self.buffer_pool_mib * 1024**2,
                                max_num_threads=2)
        self.connection = kuzu.Connection(self.db)


def _rows(connection, statement, parameters=None):
    result = connection.execute(statement, parameters or {})
    try: return result.get_all()
    finally: result.close()


@contextmanager
def portable_export_overlay(root, temporary_parent):
    """Export a trusted native-only source read-only into archive files.

    Caller holds the profile/graph maintenance locks. The original checkpoint
    and native database are never modified; returned files replace only the
    archive's portable-checkpoint inventory.
    """
    root = Path(root); native = root / 'memory/pandora.kuzu'
    pointer = root / 'memory/ram_checkpoints/pandora.kuzu/current.json'
    # A live checkpoint is authoritative even if the operator just selected
    # disk mode: MemoryStore will refuse that change until explicit migration.
    if not native.exists() or pointer.exists():
        yield None
        return
    import kuzu
    with tempfile.TemporaryDirectory(prefix='.portable-export-', dir=temporary_parent) as temporary:
        base = Path(temporary).resolve(); identifier = uuid.uuid4().hex; folder = base / identifier
        db = kuzu.Database(str(native), buffer_pool_size=256*1024**2, max_num_threads=2, read_only=True)
        connection = None
        try:
            connection = kuzu.Connection(db)
            _rows(connection, "EXPORT DATABASE '" + folder.as_posix().replace("'", "''") + "' (FORMAT='PARQUET')")
        finally:
            if connection is not None: connection.close()
            db.close()
        files = {}
        for path in folder.iterdir():
            if not path.is_file() or path.is_symlink(): raise ValueError('Unexpected portable export entry.')
            with path.open('rb') as stream: digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            files[path.name] = {'bytes':path.stat().st_size, 'sha256':digest}
        generation = {'id':identifier, 'revision':0, 'created_at':time.time(), 'kuzu_version':kuzu.__version__,
                      'files':files, 'total_bytes':sum(row['bytes'] for row in files.values())}
        document = {'schema_version':1, 'database':'pandora.kuzu', 'source_backup_identity':_identity(native),
                    'active':generation, 'previous':None}
        (base / 'current.json').write_text(json.dumps(document, ensure_ascii=False), encoding='utf8')
        prefix = 'memory/ram_checkpoints/pandora.kuzu/'
        overlay = {prefix + 'current.json':base / 'current.json'}
        overlay.update({prefix + identifier + '/' + name:folder / name for name in files})
        yield overlay


def rebase_graph(root, previous_root, rebase, progress):
    """Rebind selected mutable paths without materializing an entire table."""
    root = Path(root)
    graph_path = root / 'memory/pandora.kuzu'
    checkpoint = root / 'memory/ram_checkpoints/pandora.kuzu/current.json'
    if not graph_path.exists() and not checkpoint.exists(): return 0
    progress('Preparing disk-backed memory restore…')
    with checkpoint_maintenance(graph_path), tempfile.TemporaryDirectory(
            prefix='.graph-restore-', dir=root) as temporary:
        graph = _DiskRestoreStore(graph_path, Path(temporary).resolve(), progress=progress)
        try:
            existing = {name for name, kind in _rows(graph.connection, 'CALL show_tables() RETURN name,type')
                        if kind == 'NODE'}
            changed = 0; visited = 0; last_progress = 0.0
            for table, columns in _FIELDS.items():
                if table not in existing: continue
                for column in columns:
                    after = None
                    while True:
                        where = '' if after is None else ' WHERE n.id > $after'
                        ids = [row[0] for row in _rows(graph.connection,
                            f'MATCH (n:`{table}`){where} RETURN n.id ORDER BY n.id LIMIT {_PAGE_SIZE}',
                            {} if after is None else {'after': after})]
                        if not ids: break
                        after = ids[-1]
                        changes = []
                        # Sort only IDs above; large payloads are read for this
                        # small page after selection, not retained in a sort.
                        rows = _rows(graph.connection,
                            f'MATCH (n:`{table}`) WHERE n.id IN $ids RETURN n.id,n.`{column}`', {'ids': ids})
                        for identity, original in rows:
                            visited += 1
                            if not isinstance(original, str): continue
                            updated = rebase(original, previous_root, root)
                            if column == 'payload':
                                try: document = json.loads(original)
                                except ValueError: continue
                                adapted = rebase(document, previous_root, root)
                                if adapted != document:
                                    updated = json.dumps(adapted, ensure_ascii=False, separators=(',', ':'))
                            if original != updated: changes.append((identity, updated))
                        if changes:
                            _rows(graph.connection, 'BEGIN TRANSACTION')
                            try:
                                for identity, value in changes:
                                    _rows(graph.connection,
                                        f'MATCH (n:`{table}`) WHERE n.id=$id SET n.`{column}`=$value',
                                        {'id': identity, 'value': value})
                                _rows(graph.connection, 'COMMIT')
                            except BaseException:
                                _rows(graph.connection, 'ROLLBACK'); raise
                            changed += len(changes)
                        if time.monotonic() - last_progress >= 5:
                            progress(f'Rebinding saved memory: {visited:,} records checked, {changed:,} paths updated…')
                            last_progress = time.monotonic()
            if changed:
                progress('Saving restored memory checkpoint…')
                graph.mark_dirty(); graph.checkpoint()
            staged_path = graph.staged_path
            graph.close()
            settings = root / 'settings.json'
            value = json.loads(settings.read_text('utf8')) if settings.exists() else {}
            if value.get('memory_ram_enabled') is False:
                # Disk-mode agents must reopen the restored latest state, not
                # their archived older RAM-migration baseline.
                os.replace(staged_path, graph_path)
                rebind_backup_identity_after_restore(graph_path)
                # Keep portable provenance, but deactivate its pointer: the
                # normal disk MemoryStore intentionally rejects active RAM
                # checkpoints rather than opening a possibly stale baseline.
                provenance = checkpoint.with_name('restored_disk_' + uuid.uuid4().hex + '.json')
                os.replace(checkpoint, provenance)
            return changed
        except BaseException:
            if not graph._closed: graph._discard_failed_recovery()
            raise
