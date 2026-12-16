"""Read-only views of saved improvement evidence; no inference or experiments."""
from copy import deepcopy
import math

MODES = ('off', 'propose', 'automatic')


def enforce_improvement_policy(params, settings, *, source='agent'):
    """Narrow existing helper-experiment authority; never grant permissions."""
    if source == 'user' or params.get('operation') == 'improvement_list':
        return
    mode = settings.get('agent_improvement_mode', 'automatic')
    if mode not in MODES:
        raise PermissionError('Unknown helper-improvement mode; review settings.')
    if mode == 'off':
        raise PermissionError('Helper experiments are disabled; saved evidence remains readable.')
    if mode == 'propose' and params.get('operation') == 'improvement_decide' and params.get('decision') == 'adopt':
        raise PermissionError('Helper adoption requires owner review. Keep the evaluated proposal for the Improve panel.')


def _timing(runs, variant):
    selected = [row for row in runs if row.get('variant') == variant]
    values = [row.get('duration_seconds') for row in selected]
    measured = [v for v in values if type(v) in (int, float) and math.isfinite(v) and v >= 0]
    return {'samples': len(selected), 'measured': len(measured),
            'seconds': sum(measured) if selected and len(measured) == len(selected) else None}


def experiment_row(record):
    contract, evaluation = record.get('contract', {}), record.get('evaluation') or {}
    runs = evaluation.get('runs', [])
    baseline, candidate = _timing(runs, 'baseline'), _timing(runs, 'candidate')
    paired = bool(baseline['samples'] and baseline['samples'] == candidate['samples'])
    saved = {k: record.get(k) for k in ('id', 'status', 'updated_at', 'contract_sha256')}
    saved.update(goal=contract.get('goal', ''), kind=contract.get('kind', ''),
                 test_count=len(contract.get('tests', [])), baseline=baseline, candidate=candidate,
                 candidate_passes=evaluation.get('candidate_passes'), baseline_failures=evaluation.get('baseline_failures'),
                 eligible=evaluation.get('eligible'), findings=evaluation.get('findings', []),
                 timing_comparison='paired observations, not a controlled performance benchmark' if paired else 'not measured',
                 independent_holdout=evaluation.get('independent_holdout', False),
                 test_adequacy_verified=evaluation.get('test_adequacy_verified', False),
                 decisions=deepcopy(record.get('decisions', [])),
                 pending_mutation=bool(record.get('pending_mutation')),
                 source_revision={'baseline_sha256': contract.get('baseline', {}).get('sha256'),
                                  'candidate_sha256': contract.get('candidate', {}).get('sha256')})
    if paired and baseline['seconds'] is not None and candidate['seconds'] is not None and baseline['seconds'] > 0:
        saved['observed_time_change_percent'] = 100 * (candidate['seconds'] / baseline['seconds'] - 1)
    return saved


def dashboard_snapshot(memory, settings=None, *, offset=0, limit=30):
    from .improvement_experiments import _list_page, _read
    from .reusable_lessons import execute_lesson
    page = _list_page(memory, offset, limit)
    rows, errors = [], []
    for item in page['experiments']:
        try:
            rows.append(experiment_row(_read(memory, item['id'])))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({'id': item['id'], 'error': str(exc)})
    settings = settings or {}
    lessons = execute_lesson(memory, {'mode': 'search', 'include_retired': True, 'limit': 20}, source='user')
    return {'experiments': rows, 'total': page['total_count'], 'offset': offset,
            'next_offset': page['next_offset'], 'errors': errors, 'lessons': lessons,
            'controls': {key: settings.get(key, default) for key, default in (
                ('agent_reusable_lessons_enabled', True), ('agent_improvement_mode', 'automatic'),
                ('reflection_allow_learning', True), ('reflection_allow_skills', True))},
            'scope': 'Helper experiment checks are evidence for their frozen tests only. Timings describe these runs; no general intelligence score is calculated.'}
