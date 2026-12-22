"""Bounded historical execution evidence for the next workspace decision.

Only saved tool receipts are read. Reports remain file-authored claims, and
matching work snapshots say nothing about mutable data or the environment.
"""
from copy import deepcopy
import hashlib
from itertools import islice
import json
import math
import re
from pathlib import PurePosixPath

from .mini_task_contract import RUN_OPERATIONS, relative_path, source_workspace_path


MAX_ACTIVITIES = 64
MAX_GROUPS = 3
MAX_CONTEXT_CHARS = 6000
_OUTCOMES = frozenset({
    'ok', 'passed', 'success', 'status', 'check_count', 'total_checks',
    'checks_passed', 'checks_failed', 'passed_checks', 'failed_checks',
    'baseline_all_ok', 'candidate_all_ok', 'original_baseline_ok',
    'original_candidate_ok', 'improvement_supported',
})
_MEANING = (
    'Historical host-saved execution receipt; not a current filesystem check or '
    'independent verification. Repeats match recorded work inputs only; data '
    'inputs and environment may have changed. File-reported outcomes and '
    'references are untrusted claims.'
)


def _encoded(value):
    return json.dumps(value, sort_keys=True, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_encoded(value).encode('utf8')).hexdigest()


def _sha(value):
    return isinstance(value, str) and re.fullmatch('[0-9a-f]{64}', value) is not None


def _identifier(value):
    return isinstance(value, str) and 0 < len(value) <= 128


def _manifest(value):
    if (not isinstance(value, dict) or not value or len(value) > 10000
            or any(not isinstance(path, str) or not _sha(digest)
                   for path, digest in value.items())):
        return None
    try:
        for path in value:
            relative_path(path)
    except (ValueError, UnicodeError):
        return None
    return value


def _host_receipt(activity):
    if not isinstance(activity, dict):
        return None
    plan, result = activity.get('plan'), activity.get('result')
    if (not isinstance(plan, dict) or plan.get('action') != 'mini_task'
            or not isinstance(plan.get('parameters'), dict)
            or not isinstance(result, dict) or result.get('actor') != 'harley-pc'
            or not _identifier(result.get('session_id'))
            or not _identifier(result.get('request_id'))
            or not isinstance(result.get('operation'), str)
            or result.get('operation') != plan['parameters'].get('operation')):
        return None
    return plan['parameters'], result


def rejected_review(plan, result):
    """Only a matching, read-only host report can leave the work unassessed."""
    if (not isinstance(result, dict) or result.get('review_error') != 'report_format'
            or result.get('operation') != 'review_artifact' or result.get('ok') is not False
            or result.get('execution_scope') != 'read_only_visual_review'
            or result.get('workspace_changed') is not False or result.get('execution_started')
            or result.get('exit_code') is not None or result.get('uncertain')):
        return False
    params, _ = _host_receipt({'plan': plan, 'result': result}) or ({}, {})
    return bool(params.get('path') and params['path'] == result.get('path'))


def _terminal_problem_excerpts(result):
    """Keep caught exception/failure text even when a script exits zero.

    These are quoted output lines, not an inferred process or task verdict.
    This also preserves diagnostics from older receipts whose JSON summaries
    did not retain per-stage failures.
    """
    excerpts = []
    for stream in ('stderr', 'stdout'):
        output = result.get(stream)
        if not isinstance(output, str):
            continue
        for line in reversed(output[-16384:].splitlines()):
            if re.search(r'\b(?:Traceback|[A-Za-z_]\w*(?:Error|Exception)|failed\s*:)', line, re.I):
                excerpts.append({'stream': stream, 'text': line[:320], 'truncated': len(line) > 320})
                if len(excerpts) == 3:
                    return list(reversed(excerpts))
    return list(reversed(excerpts))


def _reports(result):
    readback = result.get('artifact_readback')
    if (not isinstance(readback, dict)
            or readback.get('source') != 'pandora.workspace_execution'
            or readback.get('status') not in {'observed', 'partial'}
            or readback.get('correctness_verified') is not False):
        return []
    observations = result.get('artifact_observations')
    if not isinstance(observations, list):
        return []
    reports = []
    for observation in observations[:8]:
        if not isinstance(observation, dict):
            continue
        report = observation.get('file_report')
        if (observation.get('operation') != 'inspect_artifact'
                or observation.get('artifact_origin') != 'persisted_data_readback'
                or observation.get('area') != '/data' or observation.get('ok') is not True
                or observation.get('correctness_verified') is not False
                or not _sha(observation.get('sha256')) or not isinstance(report, dict)
                or report.get('source') != 'pandora.artifact_report_readback'
                or report.get('source_sha256') != observation['sha256']
                or report.get('scope') != 'untrusted_file_reported_outcomes'
                or report.get('correctness_verified') is not False
                or not isinstance(report.get('values'), dict)):
            continue
        try:
            path = relative_path(observation.get('path'))
            # Keep only scalar outcome fields, never report-authored authority
            # claims or instructions. The host readback already bounds reports.
            values = {}
            for key, value in report['values'].items():
                if key in _OUTCOMES and (value is None or type(value) in (bool, int, float, str)):
                    values[key] = value
                elif key == 'summary' and isinstance(value, dict):
                    values[key] = {name: child for name, child in value.items()
                                   if name in _OUTCOMES and (child is None or type(child) in (bool, int, float, str))}
                elif key in {'reported_issues', 'reported_status', 'reported_references'} and isinstance(value, dict):
                    values[key] = {pointer: child for pointer, child in value.items()
                                   if isinstance(pointer, str) and pointer.startswith('/') and len(pointer) <= 240
                                   and type(child) in (bool, int, float, str)
                                   and (not isinstance(child, str) or len(child) <=
                                        (4096 if key == 'reported_references' else 240))}
            retained = {'path': path, 'source': report['source'],
                        'source_sha256': observation['sha256'], 'scope': report['scope'],
                        'run_readback_status': readback['status'],
                        'correctness_verified': False, 'values': values,
                        'truncated': report.get('truncated') is True or values != report['values']}
            # The executor's 1500-character report gains a path and readback
            # scope here. Leave room for that envelope instead of losing it.
            if not values or len(_encoded(retained)) > 1800:
                continue
        except (ValueError, TypeError, UnicodeError, RecursionError):
            continue
        reports.append(deepcopy(retained))
        if len(reports) == 2:
            break
    return reports


def _saved_artifacts(result):
    """Keep historical host-observed output identities, separate from report claims.

    No file reads or report-authored paths are followed here. These are the
    executor's persisted readbacks at that run, not current-file verification.
    """
    readback = result.get('artifact_readback')
    observations = result.get('artifact_observations')
    if (not isinstance(readback, dict) or readback.get('source') != 'pandora.workspace_execution'
            or readback.get('status') not in {'observed', 'partial'}
            or readback.get('correctness_verified') is not False or not isinstance(observations, list)):
        return [], False
    retained, omitted = [], len(observations) > 8
    for row in observations[:8]:
        if (not isinstance(row, dict) or row.get('operation') != 'inspect_artifact'
                or row.get('artifact_origin') != 'persisted_data_readback' or row.get('area') != '/data'
                or row.get('ok') is not True or row.get('correctness_verified') is not False
                or not _sha(row.get('sha256')) or type(row.get('bytes')) is not int
                or row['bytes'] < 0):
            omitted = True
            continue
        try:
            path = relative_path(row.get('path'))
        except (ValueError, UnicodeError):
            omitted = True
            continue
        item = dict(path=path, area='/data', sha256=row['sha256'], bytes=row['bytes'],
                    origin='persisted_data_readback', readback_status=readback['status'],
                    correctness_verified=False)
        if isinstance(row.get('format'), str) and len(row['format']) <= 24:
            item['format'] = row['format']
        if len(retained) == 4 or len(_encoded([*retained, item])) > 1600:
            omitted = True
            continue
        retained.append(item)
    return retained, omitted


def recent_workspace_runs(history):
    """Return at most three run groups from 64 newest-first activity records.

    The newest host workspace receipt selects the session. Preflight rejection,
    text claims and read-only calls cannot become execution evidence. A missing
    complete work manifest retains a single receipt without asserting repeats.
    """
    groups, seen_requests, session = {}, set(), None
    for activity in islice(history, MAX_ACTIVITIES):
        receipt = _host_receipt(activity)
        if receipt is None:
            continue
        params, result = receipt
        if session is None:
            session = result['session_id']
        if result['session_id'] != session:
            continue
        if (activity.get('status') not in ('completed', 'failed')
                or result.get('operation') not in RUN_OPERATIONS
                or result.get('execution_started') is not True
                or type(result.get('exit_code')) is not int
                or result['request_id'] in seen_requests):
            continue
        try:
            path = relative_path(result.get('path'))
            if path != source_workspace_path(params.get('path')):
                continue
        except (ValueError, UnicodeError):
            continue
        verified = _manifest(result.get('verified_inputs'))
        execution = _manifest(result.get('execution_input_manifest'))
        if verified is not None and execution is not None and verified != execution:
            continue
        manifest = verified if verified is not None else execution
        source_sha = verified.get(path) if verified is not None else None
        preflight = result.get('runtime_preflight')
        if isinstance(preflight, dict) and preflight.get('source') == 'pandora.workspace_source':
            if (preflight.get('status') != 'ready' or preflight.get('path') != path
                    or preflight.get('requested_operation') != result['operation']
                    or not _sha(preflight.get('source_sha256'))):
                continue
            if source_sha is not None and source_sha != preflight['source_sha256']:
                continue
            source_sha = preflight['source_sha256']
        if not _sha(source_sha) or (manifest is not None and manifest.get(path) != source_sha):
            continue
        args = params.get('args', [])
        if (not isinstance(args, list) or len(args) > 16000
                or any(not isinstance(arg, str) for arg in args)
                or sum(map(len, args)) > 16000):
            continue
        runtime = result.get('resolved_operation', result['operation'])
        if not isinstance(runtime, str) or runtime not in RUN_OPERATIONS:
            continue
        manifest_sha = _hash(manifest) if manifest is not None else None
        args_sha = _hash(args)
        scene_output = params.get('scene_output')
        if scene_output is not None:
            try:
                if relative_path(scene_output) != scene_output or not scene_output.lower().endswith('.blend'):
                    continue
            except (ValueError, UnicodeError):
                continue
        key = (result['operation'], runtime, path, source_sha, args_sha, scene_output,
               manifest_sha, None if manifest is not None else result['request_id'])
        seen_requests.add(result['request_id'])
        if key in groups:
            group = groups[key]
            group['same_recorded_work_inputs_run_count'] += 1
            counts = group['observed_exit_code_counts']
            code = str(result['exit_code'])
            counts[code] = counts.get(code, 0) + 1
            continue
        if len(groups) == MAX_GROUPS:
            continue
        group = {
            'source': 'host_saved_tool_receipt', 'session_id': session,
            'activity_id': str(activity.get('id', ''))[:128],
            'request_id': result['request_id'], 'operation': result['operation'],
            'resolved_operation': runtime, 'path': path, 'source_sha256': source_sha,
            'execution_started': True, 'exit_code': result['exit_code'],
            'correctness_verified': False, 'same_recorded_work_inputs_run_count': 1,
            'observed_exit_code_counts': {str(result['exit_code']): 1},
            'work_input_manifest_sha256': manifest_sha,
            'work_input_manifest_available': manifest is not None,
            'meaning': _MEANING,
        }
        from .mini_task import editable_scene_evidence
        scene = editable_scene_evidence(params, result)
        if scene is not None:
            group['editable_scene'] = scene
        observed_epoch = activity.get('updated_epoch')
        if type(observed_epoch) in (int, float) and math.isfinite(observed_epoch) and observed_epoch > 0:
            group['observed_epoch'] = observed_epoch
        if result['exit_code'] != 0 or result.get('ok') is False:
            diagnostic = str(result.get('stderr') or result.get('error') or result.get('failure') or '')
            if diagnostic:
                group['diagnostic'] = diagnostic[-1200:]
                group['diagnostic_scope'] = 'untrusted_operation_diagnostic'
                group['diagnostic_truncated'] = len(diagnostic) > 1200
        excerpts = _terminal_problem_excerpts(result)
        if excerpts:
            group['terminal_problem_excerpts'] = excerpts
            group['terminal_problem_scope'] = 'untrusted_terminal_output'
        if len(_encoded(args)) <= 256:
            group['args'] = deepcopy(args)
        else:
            group.update(args_sha256=args_sha, args_omitted=True)
        reports = _reports(result)
        if reports:
            group['artifact_reports'] = reports
        artifacts, omitted = _saved_artifacts(result)
        if artifacts:
            group['host_observed_artifacts'] = artifacts
        if omitted:
            group['host_observed_artifacts_omitted'] = True
        groups[key] = group
    retained = list(groups.values())
    # Keep newer output identities with their report claims before older
    # optional detail. Otherwise all reports can disappear while old artifact
    # lists consume the budget, defeating subject-hash comparison again.
    # Never shorten identities into misleading paths or hashes.
    while retained and len(_encoded(retained)) > MAX_CONTEXT_CHARS:
        detail = next(((group, field) for group in reversed(retained[1:])
                       for field in ('artifact_reports', 'host_observed_artifacts') if group.get(field)), None)
        if detail is None:
            newest = retained[0]
            detail = next(((newest, field) for field in ('host_observed_artifacts', 'artifact_reports')
                           if len(newest.get(field, [])) > 1), None)
            if detail is None:
                if len(retained) > 1:
                    retained.pop()  # Keep the newest report/output pair together.
                    continue
                detail = next(((newest, field) for field in ('artifact_reports', 'host_observed_artifacts')
                               if newest.get(field)), None)
                if detail is None:
                    retained.pop()
                    continue
        group, field = detail
        group[field].pop()
        group[field + '_omitted'] = True
        if not group[field]:
            del group[field]
    return retained


def latest_scene_revisions(workspace_runs, project=None, *, inspection_history=()):
    """Navigation from observed checkpoints, not filename-based project lineage.

    Group only exact session/data directories, newest host observation first.
    This never changes the agenda, scene inputs, files or an explicit choice of
    an older checkpoint. A shared directory is not proof of design equivalence.
    """
    candidates = []
    for index, run in enumerate((workspace_runs or [])[:MAX_GROUPS]):
        if (not isinstance(run, dict) or run.get('source') != 'host_saved_tool_receipt'
                or run.get('execution_started') is not True or run.get('exit_code') != 0
                or not _identifier(run.get('session_id')) or not _identifier(run.get('activity_id'))
                or not _sha(run.get('source_sha256'))):
            continue
        scene = run.get('editable_scene')
        if (not isinstance(scene, dict) or scene.get('source') != 'pandora.blender_scene_save'
                or scene.get('status') != 'saved_reopened' or scene.get('reopened') is not True
                or scene.get('new_revision') is not True or scene.get('area') != 'data'
                or scene.get('correctness_verified') is not False
                or scene.get('source_sha256') != run['source_sha256'] or not _sha(scene.get('sha256'))):
            continue
        try:
            path = relative_path(scene.get('path'))
        except (ValueError, UnicodeError):
            continue
        if not path.lower().endswith('.blend'):
            continue
        epoch = run.get('observed_epoch')
        epoch = epoch if type(epoch) in (int, float) and math.isfinite(epoch) and epoch > 0 else None
        candidates.append((epoch or 0, -index, run, scene, path, 'fixed_saved_checkpoint'))
    for index, activity in enumerate(islice(inspection_history or (), MAX_ACTIVITIES)):
        if not isinstance(activity, dict) or activity.get('status') != 'completed':
            continue
        plan, result = activity.get('plan') or {}, activity.get('result') or {}
        if not isinstance(plan, dict) or not isinstance(result, dict):
            continue
        params = plan.get('parameters') or {}
        scene = result.get('scene_tool') or {}
        if not isinstance(params, dict) or not isinstance(scene, dict):
            continue
        digest, epoch = result.get('source_sha256'), activity.get('updated_epoch')
        if (plan.get('action') != 'mini_task' or params.get('operation') != 'blender_inspect'
                or result.get('operation') != 'blender_inspect' or result.get('ok') is not True
                or result.get('exit_code') != 0 or result.get('execution_started') is not True
                or result.get('scene_modified') is not False or result.get('correctness_verified') is not False
                or result.get('area') != '/data' or not _identifier(result.get('session_id'))
                or not _identifier(result.get('request_id')) or not _identifier(activity.get('id'))
                or not _sha(digest) or type(epoch) not in (int, float) or not math.isfinite(epoch) or epoch <= 0
                or scene.get('source') != 'pandora.blender_scene' or scene.get('ok') is not True
                or scene.get('operation') != 'blender_inspect' or scene.get('source_sha256') != digest
                or scene.get('scene_modified') is not False or scene.get('correctness_verified') is not False):
            continue
        try:
            path = relative_path(params.get('path'))
        except (ValueError, UnicodeError):
            continue
        if (not path.lower().endswith('.blend') or result.get('path') != path or scene.get('path') != path
                or not any(row.get('area') == 'data' and row.get('path') == path and row.get('sha256') == digest
                           for row in result.get('evidence', []) if isinstance(row, dict))):
            continue
        # Fixed inspection opens the actual saved file with scripts disabled
        # and the executor verifies unchanged bytes. This is reopen evidence,
        # not a claim that this inspection wrote or originated the scene.
        navigation = {'session_id': result['session_id'], 'activity_id': activity['id']}
        candidates.append((epoch, -index, navigation, {'sha256': digest}, path, 'fixed_read_only_inspection'))
    if not candidates:
        return None
    # A captured scene gives an exact namespace to compare, not an inferred
    # project folder based on a title, project ID or a numbered filename.
    captured = set()
    if isinstance(project, dict):
        for image in (project.get('images') or []):
            if not isinstance(image, dict):
                continue
            for scene in (image.get('scene_captures') or []):
                if not isinstance(scene, dict) or not _sha(scene.get('sha256')):
                    continue
                try:
                    path = relative_path(scene.get('path'))
                except (ValueError, UnicodeError):
                    continue
                if path.lower().endswith('.blend'):
                    captured.add(str(PurePosixPath(path).parent))
    groups = {}
    for epoch, _, run, scene, path, provenance in sorted(candidates, key=lambda row: row[:2], reverse=True):
        directory = str(PurePosixPath(path).parent)
        key = run['session_id'], directory
        if key in groups:
            if path != groups[key]['latest_observed']['path'] and path not in groups[key]['other_observed_paths']:
                groups[key]['other_observed_paths'].append(path)
            continue
        identity = {'path': path, 'sha256': scene['sha256'], 'activity_id': run['activity_id']}
        if epoch:
            identity['observed_epoch'] = epoch
        groups[key] = {'session_id': run['session_id'], 'data_directory': directory,
            'observation_provenance': provenance,
            'latest_observed': identity, 'other_observed_paths': [],
            'inspect': {'operation': 'blender_inspect', 'path': path, 'detail': 'summary', 'limit': 100},
            'build_on': {'scene_input': path, 'expected_scene_sha256': scene['sha256']},
            'project_relation': ('same_directory_as_captured_scene' if directory != '.' and directory in captured
                                 else 'not_established'),
            'lineage_verified': False, 'current_files_verified': False, 'correctness_verified': False}
    return {'source': 'host_saved_scene_navigation', 'groups': list(groups.values())[:MAX_GROUPS],
        'guidance': 'For continuation, prefer newer fixed saved/reopened or read-only inspected evidence over stale agenda filenames after confirming '
                    'the intended build. Directory grouping is navigation, not proof of project identity or revision lineage. '
                    'Read-only inspection confirms opening those saved bytes; it does not claim to have created a new revision. '
                    'An explicitly chosen older checkpoint remains valid; never substitute automatically. Each Blender '
                    'execution starts fresh: use scene_input + expected_scene_sha256 to load the chosen scene before editing.'}
