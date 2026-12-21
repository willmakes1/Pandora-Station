"""User-only removal of project work, never identity or initialization.

Fixed host paths and graph tables only. Preview is read-only; execution requires
stopped writers and exact confirmation. Files and Kuzu cannot share a transaction:
partial filesystem failures are reported, not disguised as a completed wipe.
Existing backups/logs and disk-sector recovery are outside this operation.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .owned_trash import _clean

CONFIRMATION = 'CONFIRM WIPE'
DEFAULT_OPTIONS = dict(projects=True, generated_images=True, project_knowledge=True,
                       vm_files=True, owned_temps=True, conversations=False,
                       learned_memories=False, agent_skills=False)
WORK_TABLES = ('ActivityCheckpoint', 'Reflection', 'Activity', 'AgendaRevision',
               'PendingQuestion', 'CodeProposal', 'SkillRepair', 'WorkItem', 'HarnessRun')
PROTECTED_TABLES = ('Character', 'CharacterTrait', 'Speaker', 'SpeakerEmbedding',
                    'ConfigArtifact', 'AppKnowledgeCard', 'AppKnowledgeRevision',
                    'Memory', 'Message', 'Session', 'StateEvent', 'KnowledgeType',
                    'ExpertLibrary', 'ExpertRecord', 'ExpertRevision', 'HarnessWorkflow', 'HarnessRevision',
                    'WorkEligibility')
HOST_TARGETS = {
    'projects': ('design_history', 'draft_exports', 'local_site_previews',
                 'harness_runs', 'research_workspaces', 'research_workspace_links.json', 'user_updates',
                 'website_outbox', 'website_lifecycle.json', 'website_publisher/published.json', 'website_publisher/previous.json',
                 'project_verification.sqlite', 'project_verification.sqlite-wal',
                 'project_verification.sqlite-shm', 'visual_history'),
    'generated_images': ('generated_images', 'image_jobs.json', 'last_generated_image.json'),
    # Atomic image-queue/marker leftovers only; never arbitrary tmp/cache trees.
    'owned_temps': ('image_jobs.json.tmp', 'last_generated_image.json.tmp'),
}
PROTECTED_PATHS = ('settings.json', 'self_style.json', 'configuration_mirror', 'models',
                   'dependency_cache', 'runtimes', 'local_vm', 'image_references',
                   'reference_documents', 'userreference_documents', 'voice_samples',
                   'designed_wardrobe', 'avatar', 'avatars', 'animations', 'maintenance',
                   'memory', 'owner_email_outbox', 'improvement', 'expert_libraries')
PROTECTED_PATHS += ('harness_templates', 'harness_pending.json', 'harness_layout.json')
PROTECTED_PATHS += ('website_publisher/service.json', 'website_publisher/service.lock',
                    'website_publisher/cleanup_epoch.json')


def _options(options):
    if not isinstance(options, dict) or set(options) - (DEFAULT_OPTIONS.keys() | {'research_task_ids'}):
        raise ValueError('Unknown project-cleanup scope.')
    if 'research_task_ids' in options:
        from .research_cleanup import validate_selection
        selected = validate_selection(options['research_task_ids'])
        choices = {key: False for key in DEFAULT_OPTIONS}
        choices['projects'] = True
        if any(value != choices[key] for key, value in options.items() if key in DEFAULT_OPTIONS):
            raise ValueError('Selected research cleanup cannot be combined with other deletion categories.')
        return dict(choices, research_task_ids=selected)
    value = dict(DEFAULT_OPTIONS, **options)
    if any(type(v) is not bool for v in value.values()):
        raise ValueError('Project-cleanup choices must be booleans.')
    if value['conversations'] or value['learned_memories']:
        raise ValueError('Project cleanup preserves conversations and personal memories; broad memory deletion is unavailable here.')
    return value


def validate_cleanup_options(options):
    """Validate scopes before UI orchestration pauses any running worker."""
    return _options(options)


def _root(memory, data_root):
    from .config import DATA
    owned = getattr(memory, '_owned_data_root', None)
    root = _clean(data_root or owned or DATA, directory=True)
    expected = _clean(owned or DATA, directory=True)
    if root != expected:
        raise ValueError('Cleanup root does not match this memory store.')
    return root


def _fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _files(root, target):
    """Reject links/reparse points and special files before selecting any delete."""
    target = _clean(target)
    if target == root or not target.is_relative_to(root):
        raise ValueError('Project cleanup cannot leave its fixed owned directory.')
    if not target.exists():
        return [], []
    info = target.lstat()
    if stat.S_ISREG(info.st_mode):
        return [dict(path=target.relative_to(root).as_posix(), bytes=info.st_size,
                     modified_ns=info.st_mtime_ns, inode=info.st_ino)], []
    if not stat.S_ISDIR(info.st_mode):
        raise ValueError(f'Unsupported special file in project cleanup: {target.name}')
    files, folders = [], [target.relative_to(root).as_posix()]
    for child in sorted(target.iterdir()):
        found, dirs = _files(root, child)
        files.extend(found); folders.extend(dirs)
    return files, folders


def _project_ids(root, diagnostics):
    path = _clean(root / 'design_history', directory=True)
    if not path.exists():
        return set()
    result = set()
    for child in sorted(path.iterdir()):
        child = _clean(child)
        if not child.is_dir():
            continue
        record = _clean(child / 'history.json', directory=False)
        if not record.exists():
            continue
        if record.stat().st_size > 16 * 1024**2:
            diagnostics.append(f'Project registry {child.name} too large to identify; semantic matches left intact.')
            continue
        try:
            data = json.loads(record.read_text(encoding='utf8'))
            if data.get('id') == child.name and re.fullmatch(r'[a-z0-9][a-z0-9_-]{0,79}', child.name):
                result.add(child.name)
        except (ValueError, UnicodeError):
            diagnostics.append(f'Unreadable project registry {child.name}; unproven semantic matches left intact.')
    return result


def _image_reference_matcher(root, files, identifiers):
    identifiers = set(identifiers)
    paths = set()
    for row in files:
        path = root / row['path']
        if path.suffix.lower() not in ('.png', '.jpg', '.jpeg', '.webp', '.json'):
            continue
        paths.update((path.as_posix(), row['path'], 'user_data/' + row['path']))
        if re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{10}', path.stem):
            identifiers.add(path.stem)
    expression = (re.compile(r'(?<![A-Za-z0-9_./-])(?:' + '|'.join(re.escape(p) for p in sorted(paths, key=len, reverse=True))
                            + r')(?![A-Za-z0-9_./-])', re.IGNORECASE if os.name == 'nt' else 0) if paths else None)
    def mentions(value):
        if not isinstance(value, str):
            return False
        normalized = re.sub('/+', '/', value.replace('\\', '/'))
        if expression and expression.search(normalized):
            return True
        # A supplied reference copy can have the same filename. Explicit paths
        # outside the selected image directory are not the deleted artifact.
        return any(match.group(0) in identifiers and (match.start() == 0 or normalized[match.start()-1] != '/')
                   for match in re.finditer(r'(?<![A-Za-z0-9_-])[0-9]{8}T[0-9]{6}-[a-f0-9]{10}(?![A-Za-z0-9_-])', normalized))
    return mentions


def _retained_experiments(root, diagnostics):
    """Describe saved tool experiments without changing/replaying their state."""
    result = []
    try:
        folder = _clean(root / 'improvements', directory=True)
        for child in sorted(folder.iterdir()) if folder.exists() else ():
            child = _clean(child)
            if not child.is_dir():
                continue
            record = _clean(child / 'record.json', directory=False)
            if not record.exists():
                continue
            if record.stat().st_size > 16 * 1024**2:
                raise ValueError('Oversized tool experiment record')
            value = json.loads(record.read_text('utf8'))
            if not isinstance(value, dict) or value.get('id') != child.name or value.get('schema_version') != 1:
                raise ValueError('Unrecognized tool experiment record')
            result.append({'id': child.name, 'recorded_status': value.get('status'),
                           'active_or_pending': bool(value.get('pending_mutation')) or
                               value.get('status') in ('awaiting_trials', 'evaluated')})
    except (OSError, ValueError, TypeError) as exc:
        diagnostics.append('Tool experiment files retained; some could not be inspected: ' + str(exc))
    if result:
        active = sum(row['active_or_pending'] for row in result)
        diagnostics.append(f'Retained {len(result)} tool experiments ({active} active/pending); '
                           'their source snapshots stay available and may appear in future work.')
    return result


def _graph_plan(conn, options, projects, diagnostics, mentions_image=lambda value: False):
    from .memory import _rows
    all_tables = list(WORK_TABLES) if options['projects'] else []
    if options['projects']:
        present = {row['name'] for row in _rows(conn, 'CALL show_tables() RETURN name')}
        all_tables.extend(table for table in ('ResearchRecord', 'ResearchWorkspace') if table in present)
    ids = {}
    harness_revisions = _rows(conn, 'MATCH(n:HarnessRevision) RETURN n.id AS id,n.kind AS kind,n.owner_id AS owner,n.payload AS payload')
    selected_harness_revisions = {r['id'] for r in harness_revisions if options['projects'] and r['kind'] == 'WorkItem'}
    if options['agent_skills']:
        learned = {r['owner'] for r in harness_revisions if r['kind'] == 'HarnessWorkflow'
                   and (payload := json.loads(r['payload'])).get('revision') == 1 and payload.get('source') == 'agent'}
        ids['HarnessWorkflow'] = sorted(learned)
        selected_harness_revisions.update(r['id'] for r in harness_revisions if r['kind'] == 'HarnessWorkflow' and r['owner'] in learned)
    ids['HarnessRevision'] = sorted(selected_harness_revisions)
    if options['project_knowledge'] or options['generated_images']:
        entities = _rows(conn, 'MATCH (n:KnowledgeEntity) RETURN n.id AS id,n.type_name AS kind,n.name AS name,n.description AS description')
        claims = _rows(conn, 'MATCH (n:KnowledgeClaim) RETURN n.id AS id,n.subject AS subject,'
                       'n.predicate AS predicate,n.object AS object,n.object_kind AS object_kind,n.evidence AS evidence')
        identity = {r['id'] for r in entities if r['kind'] in ('user', 'character')}
        selected = {r['id'] for r in entities if options['project_knowledge'] and r['id'] not in identity and (
            r['kind'] in ('project', 'design_project', 'task', 'work_item', 'workspace_asset')
            or r['id'] in projects or r['name'] in projects or r['id'].startswith('repair.'))}
        selected.update(r['object'] for r in claims if options['project_knowledge'] and r['predicate'] == 'working_on'
                        and r['object_kind'] == 'entity' and r['object'] not in identity)
        if options['generated_images']:
            selected.update(r['id'] for r in entities if r['id'] not in identity and (
                mentions_image(r['id']) or (r['kind'] in ('image', 'artifact', 'render', 'generated_image')
                    and any(mentions_image(r[key]) for key in ('name', 'description')))))
        selected &= {r['id'] for r in entities}
        ids['KnowledgeEntity'] = sorted(selected)
        ids['KnowledgeClaim'] = sorted({r['id'] for r in claims if r['subject'] in selected
            or (r['object_kind'] == 'entity' and r['object'] in selected)
            or (options['project_knowledge'] and r['predicate'] in ('working_on', 'observed_execution_recovery'))
            or (options['generated_images'] and any(mentions_image(r[key]) for key in ('id','subject','object','evidence')))})
        unknown = sum(r['kind'] == 'topic' and r['id'] not in selected for r in entities)
        if unknown and options['project_knowledge']:
            diagnostics.append(f'{unknown} unclassified topic entities retained; they may contain personal knowledge.')
    if options['agent_skills']:
        skills = _rows(conn, 'MATCH (s:LocalSkill),(r:LocalSkillRevision) '
            "WHERE r.skill_id=s.id AND r.revision=1 AND r.source='reflection' "
            'RETURN s.id AS id,r.activity_id AS activity_id')
        ids['LocalSkill'] = sorted({r['id'] for r in skills if r['activity_id']})
        if ids['LocalSkill']:
            revisions = _rows(conn, 'MATCH (r:LocalSkillRevision) WHERE r.skill_id IN $ids RETURN r.id AS id',
                              {'ids': ids['LocalSkill']})
            ids['LocalSkillRevision'] = sorted(r['id'] for r in revisions)
    if options['generated_images'] and not options['projects']:
        # Narrow candidate scan, then inspect actual top-level action only.
        candidates = _rows(conn, 'MATCH (a:Activity) WHERE a.payload CONTAINS $image '
            'RETURN a.id AS id,a.payload AS payload', {'image': 'image'})
        image_ids = []
        for row in candidates:
            try:
                data = json.loads(row['payload'])
            except ValueError:
                diagnostics.append(f'Activity {row["id"]} retained: unreadable payload.')
                continue
            if (data.get('plan') or {}).get('action') in ('generate_image', 'image_draft', 'show_image', 'remove_artifact'):
                image_ids.append(row['id'])
        ids['Activity'] = sorted(image_ids)
        for table in ('ActivityCheckpoint', 'Reflection'):
            ids[table] = [r['id'] for r in _rows(conn, f'MATCH (n:{table}) WHERE n.activity_id IN $ids '
                'RETURN n.id AS id', {'ids': image_ids})] if image_ids else []
    trash = _rows(conn, 'MATCH (t:TrashEntry) RETURN t.id AS id,t.kind AS kind,t.item_id AS item_id,'
                  't.generation AS generation,t.operation_id AS operation_id,t.payload AS payload')
    project_trash = set()
    if options['project_knowledge']:
        for row in trash:
            if row['kind'] != 'entity':
                continue
            try:
                data = json.loads(row['payload'])
                if data.get('type_name') not in ('user', 'character') and (
                    data.get('type_name') in ('project', 'design_project', 'task', 'work_item', 'workspace_asset')
                    or row['item_id'] in projects or row['item_id'].startswith('repair.')):
                    project_trash.add(row['item_id'])
            except (ValueError, TypeError):
                diagnostics.append(f'Unclassified trash entry {row["id"]} retained.')
    selected_trash = []
    image_trash = set()
    if options['generated_images']:
        for row in trash:
            if row['kind'] != 'entity':
                continue
            try:
                data = json.loads(row['payload'])
                if data.get('type_name') not in ('user','character') and (mentions_image(row['item_id']) or
                        (data.get('type_name') in ('image','artifact','render','generated_image') and
                         any(mentions_image(data.get(key)) for key in ('name','description')))):
                    image_trash.add(row['item_id'])
            except (ValueError, TypeError):
                continue
    for row in trash:
        table = {'claim': 'KnowledgeClaim', 'entity': 'KnowledgeEntity', 'skill': 'LocalSkill'}.get(row['kind'])
        project_claim = False
        if options['project_knowledge'] and row['kind'] == 'claim':
            try:
                data = json.loads(row['payload'])
                related = set(ids.get('KnowledgeEntity', ())) | project_trash
                project_claim = (data.get('predicate') in ('working_on', 'observed_execution_recovery')
                    or data.get('subject') in related or (data.get('object_kind') == 'entity' and data.get('object') in related))
            except (ValueError, TypeError):
                diagnostics.append(f'Unclassified trash entry {row["id"]} retained.')
        image_record = False
        if options['generated_images'] and row['kind'] in ('claim', 'entity'):
            try:
                data = json.loads(row['payload'])
                related_images = set(ids.get('KnowledgeEntity', ())) | image_trash
                image_record = (row['kind'] == 'claim' and (
                    any(mentions_image(data.get(key)) for key in ('id','subject','object','evidence'))
                    or data.get('subject') in related_images
                    or (data.get('object_kind') == 'entity' and data.get('object') in related_images)))
                if row['kind'] == 'entity' and data.get('type_name') not in ('user','character'):
                    image_record = mentions_image(row['item_id']) or (
                        data.get('type_name') in ('image','artifact','render','generated_image')
                        and any(mentions_image(data.get(key)) for key in ('name','description')))
            except (ValueError, TypeError):
                diagnostics.append(f'Unclassified trash entry {row["id"]} retained.')
        if ((row['kind'] == 'artifact' and options['generated_images'])
                or (row['kind'] == 'entity' and row['item_id'] in project_trash)
                or project_claim or image_record or (table and row['item_id'] in ids.get(table, ()))):
            selected_trash.append(row)
    ids['TrashEntry'] = sorted(r['id'] for r in selected_trash)
    # Never remove an operation that also holds an unselected personal snapshot.
    selected_trash_ids = set(ids['TrashEntry'])
    ids['TrashOperation'] = sorted({r['operation_id'] for r in selected_trash if r['operation_id']
        and not any(other['operation_id'] == r['operation_id'] and other['id'] not in selected_trash_ids for other in trash)})
    counts = {table: int(_rows(conn, f'MATCH (n:{table}) RETURN count(n) AS count')[0]['count']) for table in all_tables}
    counts.update({table: len(values) for table, values in ids.items() if table not in all_tables})
    return dict(all_tables=all_tables, ids=ids, counts=counts), selected_trash


def _plan(memory, options, root, conn):
    diagnostics, blockers = [], []
    try:
        projects = _project_ids(root, diagnostics) if options['project_knowledge'] else set()
    except (ValueError, OSError) as exc:
        projects = set(); blockers.append(str(exc))
    image_files, image_ids = [], []
    if options['generated_images']:
        from .memory import _rows
        try:
            image_files, _ = _files(root, root / 'generated_images')
        except (OSError, ValueError) as exc:
            blockers.append(str(exc))
        image_ids = [r['id'] for r in _rows(conn,
            "MATCH (t:TrashEntry {kind:'artifact'}) RETURN t.item_id AS id")
            if isinstance(r['id'],str) and re.fullmatch(r'[0-9]{8}T[0-9]{6}-[a-f0-9]{10}',r['id'])]
    graph, trash = _graph_plan(conn, options, projects, diagnostics,
                               _image_reference_matcher(root, image_files, image_ids))
    retained_experiments = _retained_experiments(root, diagnostics) if options['projects'] else []
    targets = [path for key, values in HOST_TARGETS.items() if options[key] for path in values]
    if options['owned_temps'] and root.exists():
        # These two TemporaryDirectory prefixes are registered in omni_speech;
        # eight random characters are Python's actual tempfile naming format.
        targets.extend(child.name for child in root.iterdir()
                       if re.fullmatch(r'omni-(?:speech|mic)-[a-z0-9_]{8}', child.name))
    for row in trash:
        if row['kind'] == 'artifact':
            if not re.fullmatch('[a-f0-9]{32}', row['generation'] or ''):
                blockers.append('An image trash generation is invalid; no deletion is safe.')
            else:
                targets.append('trash/' + row['generation'])
    files, folders = {}, set()
    for name in targets:
        try:
            selected, dirs = _files(root, root / name)
            files.update({r['path']: r for r in selected}); folders.update(dirs)
        except (OSError, ValueError) as exc:
            blockers.append(str(exc))
    snapshot = dict(options=options, root=str(root), files=sorted(files.values(), key=lambda r:r['path']),
                    directories=sorted(folders), graph=graph)
    return dict(snapshot, plan_id=_fingerprint(snapshot), ready=not blockers, blockers=blockers,
                diagnostics=diagnostics, file_count=len(files), bytes=sum(r['bytes'] for r in files.values()),
                preserved_tables=list(PROTECTED_TABLES), preserved_paths=list(PROTECTED_PATHS),
                preserved_record_scopes={'HarnessRevision': 'Workflow definition revisions; task history is project work.',
                    'HarnessWorkflow': 'Retained by default; agent-created definitions are removed only when agent_skills is selected.'},
                vm_delegated=options['vm_files'], retained_skills=not options['agent_skills'],
                retained_tool_experiments=retained_experiments,
                note='Only active owned project data is removed. Personal conversations may still mention earlier work. '
                     'Backups/logs remain; this is not forensic secure erasure.')


def preview_project_cleanup(memory, options, *, data_root=None):
    """Read-only fixed-scope inventory; no file/graph writes or worker changes."""
    options, root = _options(options), _root(memory, data_root)
    if options.get('research_task_ids'):
        from .research_cleanup import preview_research_cleanup
        return preview_research_cleanup(memory, options['research_task_ids'], data_root=root)
    with memory._operation() as conn:
        return _plan(memory, options, root, conn)


@contextmanager
def _website_maintenance(root, enabled):
    """Signal the independent local page updater while project files are removed."""
    if not enabled:
        yield
        return
    folder = _clean(root / 'website_publisher', directory=True)
    folder.mkdir(exist_ok=True)
    marker = _clean(folder / 'maintenance.json', directory=False)
    with marker.open('x', encoding='utf8') as handle:
        json.dump({'owner_pid': os.getpid(), 'operation': 'project_cleanup'}, handle)
        handle.flush()
        stamp = os.fstat(handle.fileno())
    try:
        # Persist the boundary after maintenance ends too: an updater that was
        # collecting before a fast wipe must not republish its stale snapshot.
        epoch = _clean(folder / 'cleanup_epoch.json', directory=False)
        temporary = _clean(folder / ('cleanup_epoch.' + uuid.uuid4().hex + '.tmp'), directory=False)
        try:
            with temporary.open('x', encoding='utf8') as handle:
                json.dump({'token': uuid.uuid4().hex, 'started_at': time.time(),
                           'owner_pid': os.getpid()}, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, epoch)
        finally:
            temporary.unlink(missing_ok=True)
        yield
    finally:
        if marker.exists():
            current = marker.lstat()
            if (current.st_dev, current.st_ino) == (stamp.st_dev, stamp.st_ino):
                _clean(marker, directory=False).unlink()


def execute_project_cleanup(memory, options, confirmation, *, workers_stopped=False,
                            source='user', data_root=None, expected_plan_id=None):
    """Pause derived-page refresh during the existing fixed-scope cleanup."""
    if source != 'user' or confirmation != CONFIRMATION or workers_stopped is not True:
        raise ValueError('Project cleanup requires a user action, exact CONFIRM WIPE, and stopped workers.')
    choices, root = _options(options), _root(memory, data_root)
    if choices.get('research_task_ids'):
        from .research_cleanup import execute_research_cleanup
        return execute_research_cleanup(memory, choices['research_task_ids'], confirmation,
            workers_stopped=workers_stopped, source=source, data_root=root, expected_plan_id=expected_plan_id)
    with _website_maintenance(root, choices['projects']):
        return _execute_project_cleanup(memory, choices, confirmation, workers_stopped=workers_stopped,
            source=source, data_root=data_root, expected_plan_id=expected_plan_id)


def _execute_project_cleanup(memory, options, confirmation, *, workers_stopped=False,
                            source='user', data_root=None, expected_plan_id=None):
    """Delete freshly validated fixed scopes only after explicit stopped-state confirmation."""
    if source != 'user' or confirmation != CONFIRMATION or workers_stopped is not True:
        raise ValueError('Project cleanup requires a user action, exact CONFIRM WIPE, and stopped workers.')
    options, root = _options(options), _root(memory, data_root)
    from .memory import _rows
    deleted_files = deleted_bytes = 0
    mutation_started = False
    try:
        with memory._operation(write=True) as conn:
            plan = _plan(memory, options, root, conn)
            if not plan['ready']:
                raise ValueError('Cleanup preflight blocked: ' + '; '.join(plan['blockers']))
            if expected_plan_id is not None and expected_plan_id != plan['plan_id']:
                raise ValueError('Project cleanup inventory changed; review a fresh preview before deleting.')
            if options['projects'] and not options['agent_skills']:
                from .expert_library import preserve_skill_evidence
                preserve_skill_evidence(memory, connection=conn, data_root=root)
            mutation_started = True
            try:
                # Recheck all paths immediately before deleting the first one.
                for row in plan['files']:
                    path = _clean(root / row['path'], directory=False)
                    info = path.stat()
                    if (info.st_size, info.st_mtime_ns, info.st_ino) != (row['bytes'], row['modified_ns'], row['inode']):
                        raise ValueError('Project files changed during cleanup preflight.')
                for row in plan['files']:
                    path = _clean(root / row['path'], directory=False)
                    path.unlink(); deleted_files += 1; deleted_bytes += row['bytes']
                for name in sorted(plan['directories'], key=lambda name: len(Path(name).parts), reverse=True):
                    _clean(root / name, directory=True).rmdir()
                if options['generated_images'] and not options['projects'] and (root / 'visual_history').exists():
                    from .visual_history import History
                    History(root).forget_generated()
            except (OSError, ValueError) as exc:
                return dict(status='partial' if deleted_files else 'blocked', files=deleted_files,
                            bytes=deleted_bytes, graph_changed=False, errors=[str(exc)], plan_id=plan['plan_id'])
            if options['projects']:
                # Preserve the owner's reset boundary before removing project
                # records. Retained conversations are history, not new requests.
                from .work_eligibility import record_work_reset
                record_work_reset(memory, conn=conn, reason='project_cleanup', retain_tasks=False)
            for table in plan['graph']['all_tables']:
                _rows(conn, f'MATCH (n:{table}) DETACH DELETE n')
            # Delete revisions first to leave no orphan generated skill source.
            order = sorted(plan['graph']['ids'], key=lambda table: (table != 'LocalSkillRevision', table))
            for table in order:
                identifiers = plan['graph']['ids'][table]
                if table not in plan['graph']['all_tables'] and identifiers:
                    _rows(conn, f'MATCH (n:{table}) WHERE n.id IN $ids DETACH DELETE n', {'ids': identifiers})
    except Exception as exc:
        if not mutation_started:
            raise
        return dict(status='partial' if deleted_files else 'blocked', files=deleted_files,
                    bytes=deleted_bytes, graph_changed=None,
                    errors=['Graph transaction failed after filesystem cleanup; rollback was attempted. '
                            'Inspect stored graph before retrying: ' + str(exc)],
                    plan_id=plan['plan_id'])
    try:
        storage = getattr(memory, '_checkpoint_storage', None)
        if storage is not None:
            # Files were removed above; the pre-wipe inventory still counts
            # them. Reconcile on this cleanup worker before RAM export reserves
            # space, otherwise a full quota can block saving the cleaned graph.
            inventory = storage.scan_now()
            if not inventory.get('known') or inventory.get('stale'):
                raise RuntimeError('Storage inventory after cleanup failed: ' +
                                   str(inventory.get('error') or 'inventory unavailable'))
        memory.checkpoint(force=True)
    except Exception as exc:
        return dict(status='partial', files=deleted_files, bytes=deleted_bytes,
                    graph_changed=any(plan['graph']['counts'].values()), graph_counts=plan['graph']['counts'],
                    errors=['Cleanup committed, but durable memory checkpoint failed: ' + str(exc)],
                    plan_id=plan['plan_id'])
    return dict(status='completed', files=deleted_files, bytes=deleted_bytes,
                graph_counts=plan['graph']['counts'], graph_changed=any(plan['graph']['counts'].values()),
                diagnostics=plan['diagnostics'], vm_delegated=options['vm_files'],
                plan_id=plan['plan_id'], skills_preserved=not options['agent_skills'])
