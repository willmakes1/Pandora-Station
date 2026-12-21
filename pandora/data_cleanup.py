"""User-only permanent cleanup of owned images and learned conversation data.

Callers must stop and drain writers first. These operations create no recovery
archive; existing backups and optional diagnostic logs are deliberately separate.
They remove active files/records, not a forensic secure erase of disk sectors.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .owned_trash import _clean
from .website_lifecycle import after_work_change


def _user(source):
    if source != 'user':
        raise ValueError('Permanent cleanup requires an explicit user action.')


def _tree_plan(root, target):
    """Validate the entire fixed subtree before deleting even its first file."""
    target = _clean(target)
    if not target.is_relative_to(root) or target == root:
        raise ValueError('Cleanup target escaped its owned data directory.')
    if not target.exists():
        return [], []
    if target.is_file():
        return [target], []
    files, directories = [], [target]
    for child in target.iterdir():
        child_files, child_directories = _tree_plan(root, child)
        files.extend(child_files)
        directories.extend(child_directories)
    return files, directories


def purge_images(memory, *, data_root=None, source='user'):
    """Delete owned image files/sidecars/references and their graph receipts.

    Paths selected outside the fixed reference directory are never followed.
    The caller clears the reference selection in settings after this succeeds.
    """
    from .config import DATA
    from .memory import _rows
    _user(source)
    root = _clean(data_root or getattr(memory, '_owned_data_root', None) or DATA, directory=True)
    owned = getattr(memory, '_owned_data_root', None)
    if owned is not None and root != _clean(owned, directory=True):
        raise ValueError('Cleanup root does not match the active memory store.')
    targets = [root / 'generated_images', root / 'image_references', root / 'design_history', root / 'last_generated_image.json']
    with memory._operation(write=True) as conn:
        # Image-prompt text exports belong to the same image cleanup scope.
        activities = _rows(conn, 'MATCH (a:Activity) RETURN a.id AS id,a.payload AS payload')
        for row in activities:
            if (json.loads(row['payload']).get('plan') or {}).get('action') == 'image_draft':
                if not re.fullmatch(r'[a-f0-9]{32}', row['id']):
                    raise ValueError('Invalid draft identifier; cleanup stopped.')
                targets.append(root / 'draft_exports' / (row['id'] + '.txt'))
        trash = _rows(conn, "MATCH (t:TrashEntry {kind:'artifact'}) RETURN t.generation AS generation,t.operation_id AS operation_id")
        for row in trash:
            if not isinstance(row['generation'], str) or not re.fullmatch(r'[a-f0-9]{32}', row['generation']):
                raise ValueError('Invalid image trash generation; cleanup stopped.')
            targets.append(root / 'trash' / row['generation'])
        files, directories = [], []
        for target in targets:
            planned_files, planned_directories = _tree_plan(root, target)
            files.extend(planned_files)
            directories.extend(planned_directories)
        deleted_bytes = 0
        for path in dict.fromkeys(files):
            path = _clean(path, directory=False)
            deleted_bytes += path.stat().st_size
            path.unlink()
        for path in sorted(set(directories), key=lambda p: len(p.parts), reverse=True):
            _clean(path, directory=True).rmdir()
        for row in trash:
            _rows(conn, 'MATCH (o:TrashOperation {id:$id}) DETACH DELETE o', {'id': row['operation_id']})
        _rows(conn, "MATCH (t:TrashEntry {kind:'artifact'}) DETACH DELETE t")
        # Images are stored as files, not graph blobs. Remove image-task
        # receipts as well so the graph cannot offer nonexistent results.
        removed = 0
        for row in activities:
            payload = json.loads(row['payload'])
            plan, result = payload.get('plan') or {}, payload.get('result') or {}
            if plan.get('action') not in {'generate_image', 'image_draft', 'show_image', 'remove_artifact'} and 'image_handoff' not in result:
                continue
            for table in ('ActivityCheckpoint', 'Reflection'):
                _rows(conn, f'MATCH (n:{table} {{activity_id:$id}}) DETACH DELETE n', {'id': row['id']})
            _rows(conn, 'MATCH (a:Activity {id:$id}) DETACH DELETE a', {'id': row['id']})
            removed += 1
    if (root / 'visual_history').exists():
        from .visual_history import History
        History(root).forget_generated(designs=True)
    return {'files': len(set(files)), 'bytes': deleted_bytes, 'image_activities': removed, 'trashed_images': len(trash)}


def purge_image(memory, identifier, *, data_root=None, source='user'):
    """Permanently remove one owned render and references to its exact ID.

    The caller drains producers first. Unrelated chats, other images and all
    initialization/configuration records remain. No recovery copy is created.
    """
    from .config import DATA
    from .memory import _rows
    from .owned_trash import validate_remove_artifact
    _user(source)
    validate_remove_artifact({'id': identifier})
    from .design_history import DesignHistory
    root = _clean(data_root or getattr(memory, '_owned_data_root', None) or DATA, directory=True)
    owned = getattr(memory, '_owned_data_root', None)
    if owned is not None and root != _clean(owned, directory=True):
        raise ValueError('Cleanup root does not match the active memory store.')
    image = root / 'generated_images' / (identifier + '.png')
    DesignHistory(root / 'design_history').forget_generated(identifier)
    targets = [image, image.with_suffix('.json')]
    marker = root / 'last_generated_image.json'
    if marker.exists():
        _clean(marker, directory=False)
        record = json.loads(marker.read_text(encoding='utf-8'))
        if Path(str(record.get('path', ''))).stem == identifier:
            targets.append(marker)
    reference = re.compile(r'(?<![A-Za-z0-9_-])' + re.escape(identifier) + r'(?![A-Za-z0-9_-])')
    def mentions(value):
        return isinstance(value, str) and bool(reference.search(value))
    paths = {str(image), image.as_posix(), str(image.with_suffix('.json')), image.with_suffix('.json').as_posix()}
    def redact(value):
        text = value or ''
        for path in sorted(paths, key=len, reverse=True):
            text = text.replace(path, '[deleted image]')
        return reference.sub('[deleted image]', text)

    with memory._operation(write=True) as conn:
        trash = _rows(conn, "MATCH (t:TrashEntry {kind:'artifact',item_id:$id}) RETURN t.generation AS generation,t.operation_id AS operation_id", {'id': identifier})
        for row in trash:
            if not isinstance(row['generation'], str) or not re.fullmatch(r'[a-f0-9]{32}', row['generation']):
                raise ValueError('Invalid image trash generation; cleanup stopped.')
            targets.append(root / 'trash' / row['generation'])
        files, directories = [], []
        for target in targets:
            planned, folders = _tree_plan(root, target)
            files.extend(planned); directories.extend(folders)
        # The image is first: if its removal fails, preserve its graph/catalog.
        deleted_bytes, deleted_files, errors = 0, 0, []
        for path in dict.fromkeys(files):
            try:
                path = _clean(path, directory=False)
                size = path.stat().st_size
                path.unlink(); deleted_bytes += size; deleted_files += 1
            except OSError as exc:
                if path == image:
                    raise
                errors.append(str(exc))
        for path in sorted(set(directories), key=lambda p: len(p.parts), reverse=True):
            try: _clean(path, directory=True).rmdir()
            except OSError as exc: errors.append(str(exc))

        removed = 0
        removed_ids = set()
        derived_phases = {'task_handoff', 'context_checkpoint', 'generation_draft_page', 'generation_draft_manifest'}
        activities = _rows(conn, 'MATCH (a:Activity) RETURN a.id AS id,a.payload AS payload')
        for row in activities:
            if not mentions(row['payload']):
                continue
            payload = json.loads(row['payload'])
            plan, result = payload.get('plan') or {}, payload.get('result') or {}
            derived = (payload.get('context') or {}).get('phase') in derived_phases
            if not derived and plan.get('action') not in {'generate_image', 'image_draft', 'show_image', 'remove_artifact'} and 'image_handoff' not in result:
                # Keep unrelated work that happened to cite this render.
                def clean_value(value):
                    if isinstance(value, str): return redact(value)
                    if isinstance(value, list): return [clean_value(item) for item in value]
                    if isinstance(value, dict): return {key: clean_value(item) for key, item in value.items()}
                    return value
                _rows(conn, 'MATCH (a:Activity {id:$id}) SET a.payload=$payload',
                      {'id': row['id'], 'payload': json.dumps(clean_value(payload), ensure_ascii=False)})
                continue
            for table in ('ActivityCheckpoint', 'Reflection'):
                _rows(conn, f'MATCH (n:{table} {{activity_id:$id}}) DETACH DELETE n', {'id': row['id']})
            _rows(conn, 'MATCH (a:Activity {id:$id}) DETACH DELETE a', {'id': row['id']})
            removed_ids.add(row['id'])
            removed += 1
        # Derived indexes/handoffs may cite only a deleted receipt ID. Drop
        # affected derived records rather than rewriting host evidence hashes.
        changed = True
        while changed:
            changed = False
            for row in activities:
                if row['id'] in removed_ids:
                    continue
                payload = json.loads(row['payload'])
                if (payload.get('context') or {}).get('phase') not in derived_phases:
                    continue
                if any('"' + deleted + '"' in row['payload'] for deleted in removed_ids):
                    for table in ('ActivityCheckpoint', 'Reflection'):
                        _rows(conn, f'MATCH (n:{table} {{activity_id:$id}}) DETACH DELETE n', {'id': row['id']})
                    _rows(conn, 'MATCH (a:Activity {id:$id}) DETACH DELETE a', {'id': row['id']})
                    removed_ids.add(row['id']); removed += 1; changed = True
        # Detached receipts and saved references must not re-offer the deleted image.
        for table, field in (('ActivityCheckpoint', 'payload'), ('Reflection', 'summary')):
            rows = _rows(conn, f'MATCH (n:{table}) RETURN n.id AS id,n.{field} AS text')
            for row in rows:
                if mentions(row['text']):
                    _rows(conn, f'MATCH (n:{table} {{id:$id}}) DETACH DELETE n', {'id': row['id']})
        for table, fields in (('Memory', ('title', 'content', 'source', 'search_text')),
                              ('Message', ('content', 'search_text')),
                              ('AgendaRevision', ('text',))):
            rows = _rows(conn, f'MATCH (n:{table}) RETURN n.id AS id,' + ','.join(f'n.{key} AS {key}' for key in fields))
            for row in rows:
                if any(mentions(row[key]) for key in fields):
                    _rows(conn, f'MATCH (n:{table} {{id:$id}}) SET ' + ','.join(f'n.{key}=${key}' for key in fields),
                          {'id': row['id'], **{key: redact(row[key]) for key in fields}})
        for table, fields in (('KnowledgeClaim', ('subject', 'predicate', 'object', 'evidence', 'source', 'search_text')),
                              ('KnowledgeEntity', ('name', 'description', 'search_text'))):
            rows = _rows(conn, f'MATCH (n:{table}) RETURN n.id AS id,' + ','.join(f'n.{key} AS {key}' for key in fields))
            for row in rows:
                if mentions(row['id']) or any(mentions(row[key]) for key in fields):
                    if table == 'KnowledgeEntity':
                        _rows(conn, 'MATCH (c:KnowledgeClaim) WHERE c.subject=$id OR c.object=$id DETACH DELETE c', {'id': row['id']})
                    _rows(conn, f'MATCH (n:{table} {{id:$id}}) DETACH DELETE n', {'id': row['id']})
        for row in trash:
            _rows(conn, 'MATCH (o:TrashOperation {id:$id}) DETACH DELETE o', {'id': row['operation_id']})
        _rows(conn, "MATCH (t:TrashEntry {kind:'artifact',item_id:$id}) DETACH DELETE t", {'id': identifier})
    memory.checkpoint()
    if (root / 'visual_history').exists():
        from .visual_history import History
        History(root).forget_generated(identifier)
    if errors:
        raise OSError('Image removed; some associated files could not be deleted: ' + '; '.join(errors))
    return {'id': identifier, 'files': deleted_files, 'bytes': deleted_bytes, 'image_activities': removed}


@after_work_change
def purge_conversations(memory, *, source='user'):
    """Forget learned conversation content while retaining behavior/configuration.

    Startup/current ConfigArtifact, Character, AppKnowledge, LocalSkill and
    KnowledgeType records are retained. Existing backup/log files are untouched.
    """
    from .memory import _rows
    _user(source)
    tables = ('KnowledgeClaim', 'KnowledgeEntity', 'Memory', 'Message', 'StateEvent',
              'SessionSpeakerSeed', 'SpeakerEmbedding', 'SpeakerAttribution',
              'SpeakerCluster', 'SpeakerRecording', 'Speaker', 'Session',
              'ActivityCheckpoint', 'Reflection', 'Activity', 'AgendaRevision', 'CodeProposal', 'SkillRepair', 'WorkItem', 'HarnessRun')
    counts = {}
    from .harness_store import purge_run_journals
    purge_run_journals(memory)
    with memory._operation(write=True) as conn:
        from .expert_library import preserve_skill_evidence
        preserve_skill_evidence(memory, connection=conn)
        from .drafts import purge_draft_exports
        counts['draft_export_files'] = purge_draft_exports(memory)
        _rows(conn, "MATCH(n:HarnessRevision) WHERE n.kind='WorkItem' DETACH DELETE n")
        return _purge_conversation_records(conn, tables, counts)


def _purge_conversation_records(conn, tables, counts):
    from .memory import _rows
    operations = _rows(conn, "MATCH (t:TrashEntry) WHERE t.kind IN ['claim','entity','type'] RETURN t.operation_id AS id")
    for row in operations:
        _rows(conn, 'MATCH (o:TrashOperation {id:$id}) DETACH DELETE o', {'id': row['id']})
    _rows(conn, "MATCH (t:TrashEntry) WHERE t.kind IN ['claim','entity','type'] DETACH DELETE t")
    for table in tables:
        counts[table] = int(_rows(conn, f'MATCH (n:{table}) RETURN count(n) AS count')[0]['count'])
        _rows(conn, f'MATCH (n:{table}) DETACH DELETE n')
    return counts
