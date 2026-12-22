"""Host-owned verification receipts and per-agenda dirty-state tracking."""
from contextlib import contextmanager
import hashlib
import json
import re
import sqlite3
from pathlib import PurePosixPath

MUTATIONS={'blender_edit','blender_preview','write','append','edit','delete','replace_lines','run_python','run_blender','run_script','execute_code','replace_lines_and_run','import_asset',
           'document_build','document_render','document_calculate','document_edit'}


@contextmanager
def ledger(memory):
    from .owner_facts import catalog_root
    path=catalog_root(memory)/'project_verification.sqlite'
    path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path,timeout=5)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS agenda(id TEXT PRIMARY KEY, revision TEXT NOT NULL, verification TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS agenda_design(agenda_id TEXT NOT NULL, project TEXT NOT NULL, verification TEXT, PRIMARY KEY(agenda_id,project))')
        db.execute('CREATE TABLE IF NOT EXISTS native_build(agenda_id TEXT, session TEXT, project TEXT, build TEXT NOT NULL, PRIMARY KEY(agenda_id,session,project))')
        db.execute('CREATE TABLE IF NOT EXISTS source_geometry_check(source_path TEXT,source_sha256 TEXT,scene_path TEXT,scene_sha256 TEXT,observation TEXT NOT NULL,PRIMARY KEY(source_path,source_sha256,scene_path,scene_sha256))')
        yield db
        db.commit()
    finally: db.close()


def _design_bindings(memory, agenda_id):
    """Read existing bindings without creating a ledger during planner inspection."""
    from .owner_facts import catalog_root
    path = catalog_root(memory)/'project_verification.sqlite'
    if not path.is_file(): return []
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=5)
    try:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='agenda_design'").fetchone():
            return []
        return db.execute('SELECT project,verification FROM agenda_design WHERE agenda_id=? ORDER BY project', (agenda_id,)).fetchall()
    finally: db.close()


def bind_design_project(memory, project):
    """Only explicit design authoring binds a visual objective to its current agenda."""
    if memory is None: return
    if not isinstance(project, str) or re.fullmatch('[a-z0-9][a-z0-9_-]{0,79}', project) is None:
        raise ValueError('Invalid design project identity.')
    agenda = memory.current_agenda()
    if not agenda.get('text') or not agenda.get('id'): return
    with ledger(memory) as db:
        inserted = db.execute('INSERT OR IGNORE INTO agenda_design(agenda_id,project,verification) VALUES(?,?,NULL)',
                              (agenda['id'], project)).rowcount
        if inserted:
            db.execute('INSERT INTO agenda(id,revision,verification) VALUES(?,?,NULL) ON CONFLICT(id) DO UPDATE SET verification=NULL',
                       (agenda['id'], 'design:'+project))


def _design_quality(memory, project):
    from .design_history import DesignHistory
    from .owner_facts import catalog_root
    try:
        return DesignHistory(root=catalog_root(memory)/'design_history').quality(project)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {'ready':False, 'blockers':['Cannot read current design evidence: '+str(exc)[:160]],
                'next_steps':['Inspect this design project and restore its missing evidence.'], 'evidence':[]}


def _project_states(memory, bindings):
    """Bound projects split into active (most recently edited first) and explicitly parked ones."""
    from .design_history import DesignHistory
    from .owner_facts import catalog_root
    history = DesignHistory(root=catalog_root(memory)/'design_history')
    rows = []
    for project, encoded in bindings:
        try:
            board = history.read(project)
            parked, updated = board.get('status') == 'parked', float(board.get('updated') or 0)
        except (OSError, ValueError, KeyError, TypeError):
            parked, updated = False, 0.
        rows.append((parked, -updated, project, encoded))
    rows.sort()
    return ([(project, encoded) for parked, _, project, encoded in rows if not parked],
            [project for parked, _, project, _ in rows if parked])


def _quality_fingerprint(quality):
    state = {key:quality.get(key) for key in ('objective_revision','review_id','image_id','reference_id')}
    state['evidence'] = sorted(({key:row.get(key) for key in ('area','path','sha256','bytes')}
                                for row in quality.get('evidence', [])),
                               key=lambda row:(str(row['area']),str(row['path'])))
    state['source_geometry'] = quality.get('source_geometry', [])
    return hashlib.sha256(json.dumps(state,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def _observed_source_checks(memory, quality):
    """Reuse matching fixed-check receipts without rescanning workspace files or activity history."""
    if not quality.get('source_geometry'): return []
    from .owner_facts import catalog_root
    path = catalog_root(memory)/'project_verification.sqlite'
    if not path.is_file(): return []
    scenes = {(row.get('path'),row.get('sha256')) for row in quality.get('evidence', [])
              if row.get('area') == 'data' and str(row.get('path','')).lower().endswith('.blend')}
    if not scenes: return []
    db = sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=5)
    try:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='source_geometry_check'").fetchone():
            return []
        observed = []
        for source in quality['source_geometry']:
            rows = db.execute('SELECT scene_path,scene_sha256,observation FROM source_geometry_check '
                              'WHERE source_path=? AND source_sha256=?', (source['path'],source['sha256']))
            for scene, digest, encoded in rows:
                if (scene,digest) in scenes:
                    observed.append(json.loads(encoded))
        return observed
    finally:
        db.close()


def design_followthrough(memory):
    """Compact saved objective state for every agenda source; no VM IO or inference."""
    if memory is None: return {}
    agenda = memory.current_agenda()
    if not agenda.get('text') or not agenda.get('id'): return {}
    bindings = _design_bindings(memory, agenda['id'])
    if not bindings: return {}
    # The project being worked on comes first; parked projects are only named.
    active, parked = _project_states(memory, bindings)
    projects = []
    for project, _ in active[:4]:
        quality = _design_quality(memory, project)
        observed_sources = _observed_source_checks(memory, quality)
        projects.append({'project':project, 'ready_for_file_verification':quality.get('ready') is True,
            'concept_prerequisite': quality.get('concept_prerequisite'),
            **{key:quality.get(key) for key in ('objective_revision','review_id','image_id','reference_id')},
            'blockers':[str(x)[:240] for x in quality.get('blockers', [])[:6]],
            'next_steps':[str(x)[:240] for x in quality.get('next_steps', [])[:4]],
            'revision_findings': quality.get('revision_findings', [])[:4],
            **{key:quality[key] for key in ('source_geometry','geometry_requirements','source_check_requests',
                                          'source_check_scene_sha256') if quality.get(key)},
            **({'source_geometry_checks':observed_sources,
                'source_check_reuse':'Observed fixed checks for these captured scene/source hashes. Reuse their activity IDs; '
                    'do not recheck unchanged geometry. Failed checks need a relevant repair; changed geometry needs a new check. '
                    'Coverage is limited source reuse evidence, not complete fabric fidelity.'} if observed_sources else {}),
            **{key: quality[key] for key in ('revision_cycle', 'dependency_state') if key in quality},
            **({'parts':quality['parts'][:8],
                'parts_meaning':'glb is the exact /data file the host saved and hash-checked when it imported that '
                                "part's mesh (its folder name is the file's sha256). Use these paths directly; no /data "
                                'search is needed. harley_blender.assemble stops and names the path if a file is missing. '
                                "color (linear RGB, color_hex for reading) is sampled from the part's approved image and "
                                'is already in assemble_plan: close is fine, the owner refines colours later.'}
               if quality.get('parts') else {}),
            **({'assemble_plan':quality['assemble_plan']} if quality.get('assemble_plan') else {}),
            'artifact_count':len(quality.get('evidence', [])),
            'read_project':{'operation':'design_list','project':project}})
    return {'agenda_id':agenda['id'], 'projects':projects, 'total_projects':len(bindings),
            'omitted_projects':max(0,len(active)-len(projects)),
            **({'parked_projects':parked[:8]} if parked else {}),
            'meaning':'Saved visual objectives and fallible review state, not current file verification. '
                      'Use unresolved criteria and next_steps to advance the work; reread only missing or changed evidence.'}


def record_workspace_result(memory, result, *, activity_id=None):
    if memory is None: return
    if result.get('operation') == 'project':
        # A project save changes /work. Status, captured frames, and log reads
        # do not. A new native build can change assets without any source edit.
        if result.get('ok') is not True or result.get('execution_scope') != 'isolated_vm_project':
            return
        data = result.get('result') or {}
        if not data.get('ok') or not data.get('project'):
            return
        changed = (data.get('source_edit') or {}).get('workspace_changed') is True or bool(data.get('applied'))
        run = data.get('run') or {}
        launched = (run.get('build_id') and (run.get('preview') or {}).get('kind') == 'native'
                    and run.get('project_path') == data['project'].get('project_path'))
        if not changed and not launched:
            return
        agenda = memory.current_agenda()
        if not agenda.get('text') or not agenda.get('id'):
            return
        with ledger(memory) as db:
            if launched:
                db.execute('INSERT OR REPLACE INTO native_build VALUES(?,?,?,?)',
                    (agenda['id'], result['session_id'], run['project_path'], run['build_id']))
                row = db.execute('SELECT verification FROM agenda WHERE id=?', (agenda['id'],)).fetchone()
                previous = json.loads(row[0]) if row and row[0] else {}
                changed = (previous.get('kind') == 'interactive' and previous.get('project_path') == run['project_path']
                           and previous.get('build_id') != run['build_id'])
            if changed:
                # Invalidate existing evidence. A Code-only edit does not
                # automatically impose a testing requirement on a simple save.
                db.execute('UPDATE agenda SET revision=?,verification=NULL WHERE id=?',
                           (result['request_id'], agenda['id']))
        return
    if result.get('operation') == 'blender_inspect' and result.get('ok') is True and result.get('exit_code') == 0:
        probe = result.get('source_geometry') or (result.get('scene_tool') or {}).get('source_geometry')
        if (isinstance(probe, dict) and probe.get('source') == 'pandora.source_geometry_check'
                and type(probe.get('passed')) is bool and all(isinstance(probe.get(k),str)
                    and re.fullmatch('[0-9a-f]{64}',probe[k]) for k in ('source_sha256','scene_sha256'))):
            observation = {key:probe.get(key) for key in ('source_path','source_sha256','scene_path','scene_sha256',
                'passed','matched_cells','visible_matched_cells','coverage','checked_all_mesh_objects',
                'metadata_used_as_proof','complete_design_fidelity_verified','physical_print_verified','limits')}
            unmatched = probe.get('unmatched_geometry') or []
            observation.update(unmatched_geometry=unmatched[:8],
                unmatched_objects_omitted=max(0,len(unmatched)-8)+int(probe.get('unmatched_objects_omitted') or 0))
            observation.update(activity_id=activity_id,request_id=result.get('request_id'),session_id=result.get('session_id'))
            with ledger(memory) as db:
                db.execute('INSERT OR REPLACE INTO source_geometry_check VALUES(?,?,?,?,?)',
                    (probe['source_path'],probe['source_sha256'],probe['scene_path'],probe['scene_sha256'],json.dumps(observation)))
        return
    if result.get('operation') not in MUTATIONS: return
    if result.get('ok') is not True and result.get('before_manifest')==result.get('after_manifest') and result.get('data_before')==result.get('data_after'): return
    agenda=memory.current_agenda()
    if not agenda.get('text'): return
    with ledger(memory) as db:
        db.execute('INSERT INTO agenda(id,revision,verification) VALUES(?,?,NULL) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,verification=NULL',
                   (agenda['id'],result['request_id']))


def completion_guard(memory, *, checklist_task=None):
    agenda=memory.current_agenda()
    if not agenda.get('text'): return
    from .project_brief import guard_active_checks, require_checks
    if checklist_task is None:
        guard_active_checks(memory)
    else:
        if checklist_task.get('agenda_id') != agenda.get('id'):
            raise ValueError('The checklist task no longer belongs to the current agenda.')
        require_checks(checklist_task, memory.get_activity)
    from .design_prerequisites import guard_completion
    guard_completion(memory)
    with ledger(memory) as db:
        row=db.execute('SELECT revision,verification FROM agenda WHERE id=?',(agenda['id'],)).fetchone()
    if row and (not row[1] or json.loads(row[1]).get('workspace_revision')!=row[0]):
        raise ValueError('This agenda changed VM files without current completion evidence. Use mini_task verify_project with actual browser/geometry/test/document or interactive frame activity IDs and required_files, then inspect its result before closing. You may explicitly defer or abandon the goal instead of claiming completion.')
    # An explicitly parked project stays unfinished and is not claimed by this completion.
    active, _ = _project_states(memory, _design_bindings(memory, agenda['id']))
    for project, encoded in active:
        quality = _design_quality(memory, project)
        receipt = json.loads(encoded) if encoded else {}
        if (quality.get('ready') is not True or not row or receipt.get('workspace_revision') != row[0]
                or receipt.get('quality_fingerprint') != _quality_fingerprint(quality)):
            raise ValueError('Visual objective '+project+' lacks current objective-bound completion evidence. '
                             'Resolve its saved criteria, review the current render, and use verify_project on its current artifacts. '
                             'Visual review remains fallible; it does not certify physical manufacture. '
                             'If this project is not part of the current goal, park it with design_update status=parked.')


def carry_agenda_revision(memory, previous_id, disposition=None):
    """Progress edits cannot discard the unverified-work requirement."""
    current=memory.current_agenda()
    if not current.get('text') or current.get('id')==previous_id or disposition in {'choose','park','abandon'}:return
    with ledger(memory) as db:
        row=db.execute('SELECT revision FROM agenda WHERE id=?',(previous_id,)).fetchone()
        if row:
            db.execute('INSERT INTO agenda(id,revision,verification) VALUES(?,?,NULL) ON CONFLICT(id) DO UPDATE SET revision=excluded.revision,verification=NULL',
                       (current['id'],row[0]))
        db.execute('INSERT OR IGNORE INTO agenda_design(agenda_id,project,verification) '
                   'SELECT ?,project,NULL FROM agenda_design WHERE agenda_id=?', (current['id'],previous_id))
        db.execute('INSERT OR IGNORE INTO native_build SELECT ?,session,project,build FROM native_build WHERE agenda_id=?',
                   (current['id'],previous_id))


def _native_frame(plan, result, project_path):
    from .mini_task import task_outcome
    from .workspace_progress import coding_project_observation
    receipt = {'type': 'completed_tool_observation', 'ok': True,
               'call': plan, 'outcome': task_outcome(plan, result)}
    observed = coding_project_observation(receipt, {'result': result})
    run = (observed or {}).get('run') or {}
    if (not run.get('frame') or run['state'] != 'running' or observed['project_path'] != project_path
            or run['runtime'] == 'editor' or result.get('error') or result.get('failure')):
        raise ValueError('Use a successful project observe, interact, test or replay activity for this running native app.')
    return run


def _verify_native_files(files, session_id, project_path, runs, required, cancel, check):
    """Verify a whole source tree in one guest query, then hash only the linked binary inputs and frames."""
    from .project_contract import relative_path
    run = runs[0]
    identity = ('run_id', 'runtime', 'revision', 'build_id')
    if any(any(other[k] != run[k] for k in identity) for other in runs[1:]):
        raise ValueError('Use frames from one run of the same build.')

    def request(**payload):
        check()
        if cancel.is_set():
            raise InterruptedError('Verification cancelled.')
        response = files.remote.request({'op': 'project_control', 'session_id': session_id, 'payload': payload})
        if not isinstance(response, dict) or response.get('ok') is not True:
            raise ValueError('Cannot recheck native project. Inspect the saved run and project.')
        return response

    status = request(mode='status', run_id=run['run_id'])['run']
    if (any(status.get(k) != run[k] for k in identity) or status.get('project_path') != project_path
            or status.get('session_id', session_id) != session_id or status.get('preview', {}).get('kind') != 'native'
            or not (status.get('state') in {'running', 'stopped'}
                    or status.get('state') == 'exited' and status.get('exit_code') == 0)):
        raise ValueError('The observed native run failed or its build identity no longer matches.')
    checked = {}
    for item in [*status['assets'], *(r['frame'] for r in runs)]:
        path = relative_path(item['path'])
        if path in checked:
            if checked[path]['sha256'] != item['sha256']:
                raise ValueError('Conflicting evidence for /data/' + path)
            continue
        digest = hashlib.sha256()
        class Sink:
            def write(self, chunk):
                check()
                if cancel.is_set():
                    raise InterruptedError('Verification cancelled.')
                digest.update(chunk)
                return len(chunk)
        check()
        size = files.copy(session_id, 'data', path, Sink())
        if size <= 0 or digest.hexdigest() != item['sha256']:
            raise ValueError('Stale asset or frame: /data/' + path)
        checked[path] = dict(area='data', path=path, bytes=size, sha256=item['sha256'])
    project = request(mode='list', project_path=project_path)['project']
    if project.get('project_path') != project_path or project['revision'] != run['revision']:
        raise ValueError('The source tree changed after launch. Run and observe the current build.')
    prefix = project_path + '/' if project_path else ''
    sources = {prefix + row['path']: row for row in project['files']}
    for path in sorted(required):
        if path not in sources or not sources[path]['bytes']:
            raise ValueError('Missing or empty required source: /work/' + path)
    return ([dict(sources[path], area='work', path=path) for path in sorted(required)]
            + list(checked.values())), status['assets']


def verify_project(params, *, memory, files, session_id, cancel, check):
    if memory is None: raise ValueError('Completion verification needs activity receipts from Harley memory.')
    agenda = memory.current_agenda()
    bindings = _design_bindings(memory, agenda.get('id', '')) if agenda.get('text') else []
    with ledger(memory) as db:
        start_row = db.execute('SELECT revision FROM agenda WHERE id=?',(agenda.get('id',''),)).fetchone()
    interactive = params['kind'] == 'interactive'
    project_path = '' if interactive and params['path'] == '/work' else params['path'].rstrip('/')
    prefix = project_path + '/' if project_path else ''
    area=params.get('area','data' if params['kind'] in {'cad','document'} else 'work')
    findings=[]; evidence={}; receipts=[]; coverage={}; source_checks=[]; source_requirements=[]
    document_checks, runs, native_evidence, assets = [], [], [], []
    for identifier in params['evidence_ids']:
        check()
        row=memory.get_activity(identifier)
        plan=(row or {}).get('plan',{}); result=(row or {}).get('result',{})
        if (not row or row.get('status')!='completed' or plan.get('action')!='mini_task' or not isinstance(result,dict)
                or result.get('session_id')!=session_id or result.get('ok') is not True):
            findings.append('Invalid, failed or different-session evidence: '+identifier); continue
        op=result.get('operation')
        if plan.get('parameters',{}).get('operation')!=op:
            findings.append('Receipt operation does not match its tool call: '+identifier);continue
        if interactive:
            if op != 'project' or area != 'work':
                findings.append('Native checks require project frame receipts for /work source.')
                continue
            try:
                run = _native_frame(plan, result, project_path)
            except (ValueError, TypeError, KeyError) as exc:
                findings.append('Invalid frame receipt '+identifier+': '+str(exc)[:240])
                continue
            runs.append(run)
            receipts.append(dict(id=identifier, operation=op, frame=run['frame']))
            continue
        if params['kind'] == 'document':
            from .document_verification import document_receipt
            try:
                observed = document_receipt(result, plan.get('parameters', {}))
            except (ValueError, TypeError, KeyError) as exc:
                findings.append('Invalid document evidence '+identifier+': '+str(exc)[:240])
                continue
            document_checks.append(dict(observed, id=identifier))
            receipts.append({'id':identifier,'operation':op})
            for item in observed['evidence']:
                if item['area'] == area and item['path'].startswith(prefix):
                    previous = evidence.get(item['path'])
                    if previous and any(previous.get(key) != item[key] for key in ('sha256', 'bytes')):
                        findings.append('Document evidence disagrees on saved bytes: '+item['path'])
                    evidence[item['path']] = item
                    coverage.setdefault(op, set()).add(item['path'])
            continue
        if op == 'blender_inspect':
            probe = result.get('source_geometry') or (result.get('scene_tool') or {}).get('source_geometry')
            supplied = plan.get('parameters', {})
            expected_path = str(supplied.get('source_path', '')).removeprefix('/data/')
            scene_path = str(supplied.get('path', '')).removeprefix('/data/')
            if (not isinstance(probe, dict) or probe.get('source') != 'pandora.source_geometry_check'
                    or probe.get('passed') is not True or result.get('exit_code') != 0
                    or probe.get('source_path') != expected_path
                    or probe.get('source_sha256') != supplied.get('source_sha256')
                    or probe.get('scene_path') != scene_path
                    or type(probe.get('matched_cells')) is not int or probe['matched_cells'] < 1):
                findings.append('Source geometry evidence is absent, failed or mismatched: '+identifier)
                continue
            source_checks.append(dict(probe, activity_id=identifier))
            receipts.append({'id':identifier,'operation':op})
            continue
        if op not in {'browser_test','geometry_check','run_script','run_python','execute_code','replace_lines_and_run'}:
            findings.append('Evidence is not an executed check: '+identifier);continue
        if op in {'browser_test','geometry_check'} and result.get('passed') is not True:
            findings.append('A referenced check failed: '+identifier); continue
        if op not in {'browser_test','geometry_check'} and result.get('exit_code')!=0:
            findings.append('Test process did not exit successfully: '+identifier);continue
        receipts.append({'id':identifier,'operation':op})
        rows=result.get('evidence',[])
        if op not in {'browser_test','geometry_check'}:
            rows=[{'area':'work','path':p,'sha256':h} for p,h in (result.get('execution_input_manifest') or result.get('before_manifest') or {}).items()]
        for item in rows:
            if item.get('area')==area and str(item.get('path','')).startswith(prefix):
                evidence[item['path']]=item
                coverage.setdefault(op,set()).add(item['path'])
    required={prefix+p for p in params['required_files']}
    if interactive and runs and not findings:
        try:
            native_evidence, assets = _verify_native_files(files, session_id, project_path, runs, required, cancel, check)
        except InterruptedError:
            raise
        except (ValueError, TypeError, KeyError, RuntimeError, OSError) as exc:
            findings.append('Native verification failed: '+str(exc)[:300])
    design_evidence = {}; objectives = []; geometry_requirements = []
    for project, _ in ([] if interactive else bindings):
        quality = _design_quality(memory, project)
        captured = quality.get('evidence', [])
        if not any(item.get('area') == area and str(item.get('path','')).startswith(prefix) for item in captured):
            continue
        objectives.append({'project':project, 'quality_fingerprint':_quality_fingerprint(quality),
            **{key:quality.get(key) for key in ('objective_revision','review_id','image_id','reference_id')}})
        geometry_requirements.extend(dict(row, project=project) for row in quality.get('geometry_requirements', []))
        for source in quality.get('source_geometry', []):
            if source.get('role') != 'required_cell':
                continue
            source_requirements.append(dict(source, project=project))
            scene_hashes = {item['path']:item.get('sha256') for item in captured
                            if item.get('area') == 'data' and item.get('path') in required
                            and str(item.get('path')).lower().endswith('.blend')}
            matches = [probe for probe in source_checks
                       if probe.get('source_path') == source.get('path')
                       and probe.get('source_sha256') == source.get('sha256')
                       and probe.get('scene_path') in scene_hashes
                       and probe.get('scene_sha256') == scene_hashes[probe['scene_path']]]
            if not matches:
                findings.append('Required supplied geometry '+source['path']+' needs a current blender_inspect '
                                'source_path/source_sha256 check on a captured .blend; pixels and source labels do not prove reuse.')
        if quality.get('ready') is not True:
            findings.append('Visual objective '+project+' is not ready: '+'; '.join(str(x) for x in quality.get('blockers', [])[:6]))
        if params['kind'] == 'cad' and not any(PurePosixPath(str(item.get('path',''))).suffix.lower() == '.blend' for item in captured):
            findings.append('Visual CAD objective '+project+' requires its captured editable .blend scene.')
        for item in captured:
            path = item.get('path','')
            if item.get('area') != area or path not in required:
                findings.append('Declare every captured artifact of visual objective '+project+' in this verification: '+str(path))
                continue
            if (not isinstance(item.get('sha256'),str) or re.fullmatch('[0-9a-f]{64}',item['sha256']) is None
                    or type(item.get('bytes')) is not int or item['bytes'] <= 0):
                findings.append('Invalid captured artifact evidence for '+str(path)); continue
            previous = design_evidence.get(path)
            if previous and previous['sha256'] != item['sha256']:
                findings.append('Bound visual objectives disagree on current artifact '+path)
            design_evidence[path] = item
    if bindings and not objectives and not interactive:
        findings.append('This agenda has bound visual objectives, but the declared path/area/output files do not cover their captured artifacts. '
                        'Inspect design_followthrough/design_list and verify the actual project outputs after current visual review.')
    # Independent design objectives retain their own completion gate. A
    # captured application frame cannot substitute for design verification.
    all_paths = set() if interactive else set(evidence)|required|set(design_evidence)
    current = native_evidence
    source_current=[]
    for source in {row['path']:row for row in source_requirements}.values():
        check()
        digest = hashlib.sha256()
        class SourceSink:
            def write(self, chunk):
                check()
                if cancel.is_set(): raise InterruptedError('Source verification cancelled.')
                digest.update(chunk)
                return len(chunk)
        try:
            size = files.copy(session_id, 'data', source['path'], SourceSink())
            observed = dict(path=source['path'], sha256=digest.hexdigest(), bytes=size)
            source_current.append(observed)
            if not size or observed['sha256'] != source['sha256']:
                findings.append('Required supplied source changed: '+source['path'])
        except (OSError,ValueError,RuntimeError) as exc:
            findings.append('Cannot verify supplied source '+source['path']+': '+str(exc)[:160])
    for path in sorted(all_paths):
        check()
        if cancel.is_set(): raise InterruptedError('Verification cancelled.')
        digest=hashlib.sha256()
        class Sink:
            def write(self,chunk):digest.update(chunk);return len(chunk)
        try: size=files.copy(session_id,area,path,Sink())
        except (OSError,ValueError,RuntimeError) as exc:
            findings.append('Cannot read required/evidence file '+path+': '+str(exc)[:160]);continue
        actual={'area':area,'path':path,'sha256':digest.hexdigest(),'bytes':size};current.append(actual)
        if not size: findings.append('Empty deliverable: '+path)
        if path in evidence and evidence[path].get('sha256')!=actual['sha256']:findings.append('Evidence is stale for '+path)
        if path in design_evidence and any(design_evidence[path].get(key)!=actual[key] for key in ('sha256','bytes')):
            findings.append('Visual review/build evidence is stale for '+path)
    kinds={r['operation'] for r in receipts}
    kind=params['kind']
    if kind in {'web','portfolio'} and not coverage.get('browser_test'):findings.append('A passing actual browser check covering this project is required.')
    if kind=='cad' or geometry_requirements:
        geometry={p for p in required if PurePosixPath(p).suffix.lower() in {'.step','.stp','.stl'}}
        if not geometry or not geometry<=coverage.get('geometry_check',set()):findings.append('Each declared geometry deliverable needs a passing geometry_check of its current bytes.')
        if 'geometry_check' not in kinds:findings.append('A fixed geometry check is required.')
    if kind=='python' and not kinds & {'run_script','run_python','execute_code','replace_lines_and_run'}:findings.append('A successful current test execution is required.')
    document_summaries = []
    if kind == 'document':
        from .document_verification import verify_document_coverage
        document_findings, document_summaries = verify_document_coverage(required, document_checks, current, area=area)
        findings.extend(document_findings)
    if not evidence and not native_evidence:findings.append('No executed checks cover this project folder/area.')
    current_agenda = memory.current_agenda()
    if bindings:
        if current_agenda.get('id') != agenda.get('id') or _design_bindings(memory,agenda['id']) != bindings:
            findings.append('The bound agenda changed during verification; inspect the current objective and retry.')
        for objective in objectives:
            quality = _design_quality(memory,objective['project'])
            if quality.get('ready') is not True or _quality_fingerprint(quality) != objective['quality_fingerprint']:
                findings.append('Visual objective changed during verification: '+objective['project'])
    with ledger(memory) as db:
        end_row = db.execute('SELECT revision FROM agenda WHERE id=?',(agenda.get('id',''),)).fetchone()
    if end_row != start_row:
        findings.append('Workspace revision changed during verification; rerun checks on the current files.')
    passed=not findings
    result={'operation':'verify_project','ok':True,'passed':passed,'completion_verified':passed,
            'verification_scope':'declared_outputs_and_referenced_checks','kind':kind,'area':area,'path':params['path'],
            'required_files':params['required_files'],'evidence':current,'check_activities':receipts,'findings':findings,
            'limits':'Confirms declared files and freshness of referenced executed checks. Does not certify subjective quality, unspecified requirements, test adequacy, physical manufacture or public publication.'}
    if interactive and runs:
        result.update(project_path=project_path, build_id=runs[0]['build_id'], run_id=runs[0]['run_id'],
                      source_revision=runs[0]['revision'], assets=assets,
                      verification_scope='native_build_inputs_and_observed_frames',
                      visual_quality_verified=False, behavior_verified=False,
                      limits='Checks source revision, imported assets and saved frame bytes. Assess behavior and appearance separately.')
    if kind == 'document':
        result.update(document_checks=document_summaries, visual_quality_verified=False,
            document_verification_scope='Current saved files and fixed structural readback; formula workbooks additionally require '
                'matching recalculation evidence and complete error-free cached results. Does not establish visual layout, '
                'formula intent, business logic, factual accuracy or complete visual review.')
    if source_requirements:
        result.update(source_geometry_requirements=source_requirements, source_geometry_inputs=source_current,
            source_geometry_checks=[{key:row.get(key) for key in (
                'activity_id','source_path','source_sha256','scene_path','scene_sha256','passed',
                'matched_cells','visible_matched_cells','coverage','unmatched_geometry','unmatched_objects_omitted',
                'checked_all_mesh_objects','metadata_used_as_proof','complete_design_fidelity_verified',
                'physical_print_verified','limits')} for row in source_checks],
            source_geometry_scope='Observed rigid source-cell reuse in at least one current declared scene per required source. '
                'Coverage and unmatched geometry remain visible; a decorative copy on a solid panel does not prove a fabric panel, '
                'alternating overlap, folded closure, flexibility, strength or physical manufacture.')
    if geometry_requirements:
        result.update(geometry_requirements=geometry_requirements,
            geometry_requirement_scope='Requirements retained alongside current fixed-check receipts, not marked met by pixels. '
                'A passing geometry check covers only its reported measurements; closure function, overlap intent, '
                'strength, fatigue and physical performance remain unproven without appropriate evidence.')
    if bindings:
        result.update(design_objectives=objectives,
            visual_review_scope='Current saved criteria and fallible model review, bound to captured artifact bytes; not a guarantee of visual fidelity.')
    with ledger(memory) as db:
        row=db.execute('SELECT revision FROM agenda WHERE id=?',(agenda['id'],)).fetchone() if agenda.get('id') else None
        if interactive and passed and agenda.get('id') and agenda.get('text'):
            db.execute('BEGIN IMMEDIATE')
            row = db.execute('SELECT revision FROM agenda WHERE id=?', (agenda['id'],)).fetchone()
            latest = db.execute('SELECT build FROM native_build WHERE agenda_id=? AND session=? AND project=?',
                                (agenda['id'], session_id, project_path)).fetchone()
            if latest and latest[0] != result['build_id']:
                findings.append('The most recent launch has different assets or settings. Observe that build.')
                result.update(passed=False, completion_verified=False)
                passed = False
        if (row != start_row or memory.current_agenda().get('id') != agenda.get('id')):
            result['findings'].append('Agenda/workspace changed before verification could be committed.')
            result.update(passed=False,completion_verified=False)
            passed = False
        if interactive and passed and not row and agenda.get('id') and agenda.get('text'):
            row = ('native:'+result['build_id'],)
            db.execute('INSERT INTO agenda(id,revision,verification) VALUES(?,?,NULL)', (agenda['id'], row[0]))
        if row:
            if passed:
                result.update(agenda_id=agenda['id'],workspace_revision=row[0])
                for objective in objectives:
                    verified = dict(objective,workspace_revision=row[0])
                    db.execute('UPDATE agenda_design SET verification=? WHERE agenda_id=? AND project=?',
                               (json.dumps(verified),agenda['id'],objective['project']))
                if bindings:
                    pending = []
                    for project, encoded in db.execute('SELECT project,verification FROM agenda_design WHERE agenda_id=? ORDER BY project',(agenda['id'],)):
                        quality = _design_quality(memory, project)
                        saved = json.loads(encoded) if encoded else {}
                        if (quality.get('ready') is not True or saved.get('workspace_revision') != row[0]
                                or saved.get('quality_fingerprint') != _quality_fingerprint(quality)):
                            pending.append(project)
                    result.update(agenda_completion_verified=not pending,pending_design_projects=pending)
                db.execute('UPDATE agenda SET verification=? WHERE id=?',(json.dumps(result),agenda['id']))
            else:
                db.execute('UPDATE agenda SET verification=NULL WHERE id=?',(agenda['id'],))
                for objective in objectives:
                    db.execute('UPDATE agenda_design SET verification=NULL WHERE agenda_id=? AND project=?',
                               (agenda['id'],objective['project']))
    if bindings and not passed:
        result.update(agenda_completion_verified=False)
    return result
