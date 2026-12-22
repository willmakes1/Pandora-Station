"""Small advisory views of task-scoped Code receipts. No source or log execution."""
from __future__ import annotations

import hashlib
import json
import re

from .project_diagnostics import output_rows
from .visual_review_contract import current_review
from .workspace_progress import coding_project_missing


_DECLARATION = re.compile(
    r'^[ \t]*(?:(?:async|export|default|pub|static|abstract|public|private)\s+)*'
    r'(?:class|def|func|function|fn|interface|struct|enum|class_name)\s+'
    r'([A-Za-z_]\w{0,79})\b', re.ASCII)


def _source_page(payload, data, file, stamp):
    """Keep a character cursor and lexical line hints, never a code excerpt."""
    page = data.get('file') or {}
    saved = payload['mode'] == 'save'
    text = payload.get('content') if saved else page.get('content')
    if not isinstance(text, str) or len(text) > 65536:
        return None
    start = 0 if saved else page.get('offset')
    if type(start) is not int or start < 0:
        return None
    next_offset = page.get('next_offset')
    if next_offset is not None and (type(next_offset) is not int or not text or next_offset != start + len(text)):
        return None
    result = {'activity_id': stamp['activity_id'], 'path': file['path']}
    if next_offset is not None:
        result['next_offset'] = next_offset
    if not start:
        if next_offset is None and hashlib.sha256(text.encode()).hexdigest() != file['sha256']:
            return None
        hints = []
        for line, raw in enumerate(text.splitlines(), 1):
            match = _DECLARATION.match(raw[:240])
            if match:
                hints.append([match[1], line])
                if len(hints) == 8:
                    break
        if hints:
            result['declaration_hints_1based'] = hints
    return result if len(result) > 2 else None


def _key(path, run):
    return path, run['run_id'], run['revision'], run['runtime'], run.get('build_id')


def _frame_path(frame):
    digest = frame.get('sha256')
    if (isinstance(digest, str) and re.fullmatch('[a-f0-9]{64}', digest)
            and frame.get('path') == 'preview-frames/' + digest + '.png'):
        return frame['path']


def frame_review_target(project, *, new_request=False):
    """An optional inspection of immutable pixels, never a completion requirement."""
    run = project.get('run') or {}
    visual = (project.get('checkpoint') or {}).get('visual') or {}
    path = _frame_path(run.get('frame') or {})
    if not (path and run.get('native') and run.get('build_id') and run.get('matches_observed_source')
            and run.get('revision') and run['revision'] == project.get('source_revision')
            and not run.get('historical_observation') and run.get('state') in ('running', 'exited', 'stopped')
            and _exit(run) != 'failed' and visual.get('status') == 'captured'
            and not visual.get('review_failed') and (new_request or not visual.get('same_pixels_prior_review'))):
        return None
    target = {'path': path}
    before = visual.get('before_path')
    if (visual.get('image_bytes_changed') and isinstance(before, str) and before != path
            and re.fullmatch(r'preview-frames/[a-f0-9]{64}[.]png', before)):
        target['before_path'] = before
    return target


def _exit(run):
    if run['state'] == 'failed' or run['state'] == 'exited' and type(run.get('exit_code')) is int and run['exit_code']:
        return 'failed'
    if run['state'] == 'exited' and run.get('exit_code') == 0:
        return 'exit_zero'
    return None


class CodeCheckpoints:
    """Reconstructed in chronological order for a single eligible task and session."""
    def __init__(self):
        self.pages = {}
        self.reads = {}
        self.runs = {}
        self.baselines = {}
        self.captures = {}

    def read_lines(self, activity, result):
        from .mini_task import _line_read_progress
        if activity.get('status') != 'completed' or (activity.get('context') or {}).get('delivered_to_model') is False:
            return
        page = _line_read_progress(activity['plan'], result)
        if page:
            key = result['path'], page['source_sha256']
            self.reads.setdefault(key, []).append((page['start_line'], page['end_line'], activity['id']))

    def remember(self, row, observation, payload, data, stamp, *, inspection=None):
        path = row['project_path']
        file = observation.get('file')
        if file and payload['mode'] in ('save', 'inspect') and observation.get('source_revision'):
            page = _source_page(payload, data, file, stamp)
            self.pages[path, file['path']] = (file['sha256'], page)
        run = observation.get('run')
        if not run:
            return
        key = _key(path, run)
        state = self.runs.setdefault(key, {})
        if inspection and inspection.get('mode') == 'logs':
            # Bind only compact, host-derived page metadata to this exact
            # run/build. Never replay program text as a persistent instruction.
            review = {k: inspection[k] for k in (
                'state', 'offset', 'next_offset', 'earlier_output_expired') if k in inspection}
            review['activity_id'] = stamp['activity_id']
            state['failure_review'] = review
            if inspection.get('signal'):
                state['log_signal'] = {'kind': inspection['signal'], 'source': 'untrusted_log',
                    'activity_id': stamp['activity_id'], 'page_line_1based': inspection['page_line_1based']}
        if payload['mode'] == 'launch':
            # Compare only the same entry, options and assets. Never forward
            # arguments (which can contain private data) to the next prompt.
            config = {k: payload.get(k) for k in ('entry', 'args', 'native', 'assets')}
            state['config'] = (path, run['runtime'], hashlib.sha256(
                json.dumps(config, sort_keys=True).encode()).digest())
        verdict = _exit(run)
        if run.get('status_observed') and verdict and 'config' in state and not state.get('terminal'):
            previous = self.baselines.get(state['config'])
            if previous and previous[0] != run['revision'] and previous[1] != verdict:
                state['change'] = {'prior_activity_id': previous[2], 'previous': previous[1],
                    'observed': verdict, 'signal': 'possible_regression' if verdict == 'failed' else 'exit_recovered'}
            self.baselines[state['config']] = (run['revision'], verdict, stamp['activity_id'])
            state['terminal'] = verdict
        if run.get('logs_observed') and run['revision'] == row.get('source_revision'):
            # Program output is untrusted. Only an exact known manifest path
            # and coordinates can become a read suggestion, never a verdict.
            text = data['logs']['content']
            manifest = {name for name, item in row['files'].items() if item.get('exists')}
            for category, _, location in output_rows(text[-16384:], manifest):
                if category == 'problems' and location:
                    name, line, column = location
                    state['location'] = {'path': name, 'line': line, 'column': column,
                        'activity_id': stamp['activity_id'], 'source': 'untrusted_log'}
        frame = run.get('frame')
        if frame:
            before = state.get('frame')
            prior = state.get('visual') or {}
            state['frame'] = frame
            state['visual'] = {'status': 'captured', 'reviewed': False}
            # A repeated observation of identical bytes is not a new judgment.
            # A fresh interaction, changed pixels or a new build starts a new check.
            if (before and frame['path'] == _frame_path(before) and frame['sha256'] == before['sha256']
                    and payload['mode'] == 'observe'):
                known = prior.get('same_pixels_prior_review')
                if prior.get('reviewed'):
                    known = prior['status']
                elif prior.get('review_failed'):
                    known = 'unavailable'
                if known:
                    state['visual']['same_pixels_prior_review'] = known
            if before and _frame_path(before) and payload['mode'] == 'interact':
                state['visual'].update(before_path=before['path'],
                    image_bytes_changed=frame['sha256'] != before['sha256'])
            if _frame_path(frame):
                self.captures[frame['path']] = key

    def review(self, activity, result):
        """Only associate a review with its exact saved capture and optional prior frame."""
        params = activity['plan']['parameters']
        path = params.get('path')
        state = self.runs.get(self.captures.get(path)) if isinstance(path, str) else None
        if not state or path != _frame_path(state['frame']):
            return
        frame, visual = state['frame'], state['visual']
        if activity.get('status') == 'failed' or result.get('ok') is False:
            if not visual['reviewed']:
                visual.pop('same_pixels_prior_review', None)
                visual.update(review_failed=True,
                              review_error='report_format' if result.get('review_error') == 'report_format' else 'unavailable',
                              note='No assessment. This does not indicate a defect in the work.')
            return
        artifact, judgment = result.get('artifact'), result.get('visual_review')
        if not (activity.get('status') == 'completed' and result.get('ok') is True
                and not result.get('reused') and not result.get('no_new_evidence')
                and result.get('execution_scope') == 'read_only_visual_review'
                and result.get('correctness_verified') is False and current_review(judgment)
                and judgment.get('review_stage') == 'artifact' and judgment.get('judgment_verified') is False
                and isinstance(judgment.get('summary'), str) and judgment['summary'].strip()
                and isinstance(artifact, dict) and artifact.get('image_decoded') is True
                and artifact.get('sha256') == frame['sha256'] and path == result.get('path')):
            return
        comparison = result.get('comparison')
        if params.get('before_path') or comparison:
            if not (isinstance(comparison, dict) and params.get('before_path') == visual.get('before_path')
                    == _frame_path(comparison) and params.get('before_path')):
                return
        # Older receipts can lack image_inputs. Never ignore conflicting input identities.
        if 'image_inputs' in result:
            inputs = result['image_inputs']
            if not (isinstance(inputs, list) and len(inputs) == (2 if comparison else 1)
                    and all(isinstance(item, dict) for item in inputs)
                    and inputs[0].get('role') == 'candidate' and inputs[0].get('label') == path
                    and inputs[0].get('sha256') == frame['sha256']):
                return
            if comparison and (inputs[1].get('role') != 'reference' or _frame_path(inputs[1]) != comparison['path']):
                return
        visual.pop('review_failed', None)
        visual.pop('review_error', None)
        visual.pop('note', None)
        visual.pop('same_pixels_prior_review', None)
        visual.update(status='model_comparison' if comparison else 'model_review', reviewed=True,
                      activity_id=activity['id'], judgment_verified=False)
        if isinstance(judgment.get('issues'), list):
            visual['reported_issues'] = len(judgment['issues'])

    def project(self, row, hint_limit):
        path, run = row['project_path'], row.get('run')
        checkpoint = {}
        if run:
            checkpoint['process_check'] = coding_project_missing(row) or 'observed'
            if run.get('matches_observed_source'):
                if checkpoint['process_check'] == 'observe_native_project_frame':
                    # Copy the validated run identity only. This is a tool pattern,
                    # never an instruction to launch another instance or send input.
                    checkpoint['capture_when_ready'] = {'operation': 'project', 'payload': json.dumps(
                        {'mode': 'observe', 'run_id': run['run_id']}, separators=(',', ':'))}
                state = self.runs.get(_key(path, run), {})
                if state.get('failure_review') and checkpoint['process_check'] == 'resolve_project_run_failure':
                    checkpoint['failure_review'] = dict(state['failure_review'])
                    if state.get('log_signal'):
                        checkpoint['failure_review']['signal'] = dict(state['log_signal'])
                if state.get('change') and _exit(run) == state['terminal']:
                    checkpoint['exit_change'] = state['change']
                if state.get('frame') and run.get('frame') == state['frame']:
                    checkpoint['visual'] = state['visual']
                    target = frame_review_target({'source_revision': row.get('source_revision'), 'run': run,
                                                  'checkpoint': checkpoint})
                    if target:
                        checkpoint['review_if_available'] = {'operation': 'review_artifact', **target,
                            'goal': 'Describe visible results and any mismatch with the intended outcome.'}
                location = state.get('location')
                if location and (row['files'].get(location['path']) or {}).get('exists'):
                    checkpoint['diagnostic'] = dict(location)
                    workspace_path = '/'.join(filter(None, (path, location['path'])))
                    source = workspace_path, row['files'][location['path']]['sha256']
                    for first, last, activity_id in reversed(self.reads.get(source, ())):
                        if first <= location['line'] <= last:
                            checkpoint['diagnostic']['source_read'] = {'activity_id': activity_id}
                            break
        focus = (checkpoint.get('diagnostic') or {}).get('path') or next(reversed(row.get('direct_paths') or {}), None)
        digest, page = self.pages.get((path, focus), (None, None))
        if page and (row['files'].get(focus) or {}).get('sha256') == digest:
            page = dict(page)
            hints = page.pop('declaration_hints_1based', None)
            if hints and hint_limit:
                page['declaration_hints_1based'] = hints[:hint_limit]
            if 'next_offset' in page or 'declaration_hints_1based' in page:
                checkpoint['source_page'] = page
        return checkpoint
