"""Task-scoped, cited research records and reproducible arithmetic.

Files are canonical; the optional graph entry is only a discovery pointer. No
network access, forecast generation, trading, or automatic permanent memory.
Verification checks saved inputs and arithmetic, never the truth of a forecast.
"""
from __future__ import annotations

from contextlib import contextmanager
from copy import deepcopy
import csv
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation, localcontext
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
import re
import threading
import uuid
from urllib.parse import urlsplit

from .owned_trash import _clean
from .research_read_limits import RECORD_PAGE_DEFAULT_CHARS, RECORD_PAGE_MIN_CHARS, RECORD_PAGE_MAX_CHARS
from .research_read_limits import record_page_schema, context_page_schema, read_budget

METHOD = 'binary_contract_ev_v1'
QUANTITY_METHOD = 'binary_quantity_ev_v2'
MAX_FILE_BYTES = 128 * 1024**2
MAX_ARTIFACT_BYTES = 32 * 1024**2
MAX_RECORDS = 2000
BASE_KINDS = ('candidates', 'evidence', 'assessments', 'rankings')
KINDS = (*BASE_KINDS, 'analyses', 'forecasts', 'resolutions')
RESEARCH_SCHEMA = (
    'CREATE NODE TABLE IF NOT EXISTS ResearchWorkspace(id STRING,title STRING,revision INT64,sha256 STRING,path STRING,PRIMARY KEY(id))',
    'CREATE NODE TABLE IF NOT EXISTS ResearchRecord(id STRING,task_id STRING,kind STRING,record_id STRING,revision INT64,sha256 STRING,title STRING,summary STRING,source_url STRING,source_sha256 STRING,created_at STRING,PRIMARY KEY(id))',
    'CREATE REL TABLE IF NOT EXISTS RESEARCH_CONTAINS(FROM ResearchWorkspace TO ResearchRecord)',
    'CREATE REL TABLE IF NOT EXISTS RESEARCH_DEPENDS_ON(FROM ResearchRecord TO ResearchRecord,scope STRING,sha256 STRING)',
    'CREATE REL TABLE IF NOT EXISTS RESEARCH_CITES_LIBRARY(FROM ResearchRecord TO ExpertRevision)',
)
_IDENTIFIER = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z')
_LOCK = threading.RLock()


def _json(value):
    try:
        return json.dumps(value, allow_nan=False, ensure_ascii=False, sort_keys=True, separators=(',', ':'))
    except (TypeError, ValueError, RecursionError) as exc:
        raise ValueError('Research records must be finite JSON.') from exc


def _hash(value):
    return hashlib.sha256(_json(value).encode('utf8')).hexdigest()


def _id(value):
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError('Research IDs must contain 1–64 letters, numbers, dots, underscores or hyphens.')
    return value


def _text(value, name, *, empty=False):
    if not isinstance(value, str) or (not empty and not value.strip()) or any(
            ord(c) < 32 and c not in '\n\r\t' or 0xD800 <= ord(c) <= 0xDFFF for c in value):
        raise ValueError(f'{name} must be valid text.')
    return value


def _fields(value, required=(), optional=()):
    if not isinstance(value, dict) or set(required) - value.keys() or value.keys() - set(required) - set(optional):
        raise ValueError('Unknown or missing research fields; required: ' + ', '.join(sorted(required)))


def _timestamp(value):
    _text(value, 'Timestamp')
    try:
        result = datetime.fromisoformat(value.replace('Z', '+00:00'))
        if result.tzinfo is None or result.utcoffset() is None:
            raise ValueError()
        return result.astimezone(timezone.utc)
    except (ValueError, OverflowError) as exc:
        raise ValueError('Timestamps must be ISO 8601 with a timezone.') from exc


def _decimal(value, name, *, probability=False):
    if type(value) not in (str, int, float):
        raise ValueError(f'{name} must be a finite decimal.')
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f'{name} must be a finite decimal.') from exc
    # Bound numeric complexity, not prose or prompt length. Prevent hostile
    # exponents from allocating gigantic strings during report serialization.
    if not result.is_finite() or len(result.as_tuple().digits) > 40 or abs(result.as_tuple().exponent) > 40:
        raise ValueError(f'{name} must be a finite decimal with at most 40 digits/scale.')
    if result < 0 or probability and result > 1:
        raise ValueError(f'{name} must be between zero and one.' if probability else f'{name} must be nonnegative.')
    return result


def _ds(value):
    text = format(value, 'f')
    return text.rstrip('0').rstrip('.') if '.' in text else text


def _ids(value):
    if not isinstance(value, list) or len(value) > MAX_RECORDS:
        raise ValueError('Evidence references must be a bounded list of IDs.')
    return list(dict.fromkeys(_id(v) for v in value))


def research_root(memory=None, data_root=None):
    if data_root is None:
        if memory is None:
            from .config import DATA
            data_root = DATA
        else:
            from .owner_facts import catalog_root
            data_root = catalog_root(memory)
    root = _clean(Path(data_root) / 'research_workspaces', directory=True)
    from .storage_budget import _network_path
    if _network_path(root):
        raise ValueError('Research workspaces require local storage.')
    return root


def _path(root, task_id):
    return _clean(root / (_id(task_id) + '.json'), directory=False)


def _latest(state, kind, identifier):
    rows = state['records'].get(kind, {}).get(identifier, [])
    return rows[-1] if rows else None


def _forecast_context(candidate):
    return {key: candidate[key] for key in ('id', 'title', 'contract_type', 'rules', 'forecast_context') if key in candidate}


def _pin(state, kind, identifier, *, scope=None):
    row = _latest(state, kind, identifier)
    if row is None:
        raise ValueError(f'Missing {kind} record: {identifier}')
    pin = {'kind': kind, 'id': identifier, 'revision': row['revision'], 'sha256': row['sha256']}
    if scope == 'forecast':
        pin.update(scope=scope, sha256=_hash(_forecast_context(row['payload'])))
    elif scope == 'cost':
        from .research_costs import candidate_cost_context
        pin.update(scope=scope, sha256=_hash(candidate_cost_context(row['payload'])))
    return pin


def _append(state, kind, payload, dependencies, now):
    rows = state['records'][kind].setdefault(payload['id'], [])
    content = {'payload': payload, 'dependencies': dependencies}
    digest = _hash(content)
    if rows and rows[-1]['sha256'] == digest:
        return rows[-1]
    row = dict(content, revision=len(rows) + 1, sha256=digest, created_at=now)
    rows.append(row)
    return row


def _load(path):
    path = _clean(path, directory=False)
    if path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(f'Research workspace exceeds its {MAX_FILE_BYTES // 1024**2} MiB storage bound.')
    state = json.loads(path.read_text('utf8'))
    _fields(state, {'schema_version', 'task', 'revision', 'records', 'sha256', 'updated_at'})
    if state['schema_version'] != 1 or state['task']['id'] != path.stem or state['sha256'] != _hash({k: v for k, v in state.items() if k != 'sha256'}):
        raise ValueError('Research workspace identity or hash mismatch.')
    if not set(BASE_KINDS) <= set(state['records']) <= set(KINDS):
        raise ValueError('Invalid research record collections.')
    for records in state['records'].values():
        for identifier, revisions in records.items():
            _id(identifier)
            if not isinstance(revisions, list) or not revisions:
                raise ValueError('Invalid research revision history.')
            for number, row in enumerate(revisions, 1):
                if row['revision'] != number or row['payload']['id'] != identifier or row['sha256'] != _hash(
                        {'payload': row['payload'], 'dependencies': row['dependencies']}):
                    raise ValueError('Research record revision hash mismatch.')
    # Add empty collections in memory only. Existing workspaces are not rewritten
    # until an explicitly authorized mutation commits a new revision.
    for kind in KINDS:
        state['records'].setdefault(kind, {})
    return state


@contextmanager
def _workspace_state(path, mode, validate_page):
    """Use one integrity-checked snapshot under _LOCK for the whole operation."""
    if validate_page is None:
        yield None if mode == 'create' else _load(path)
        return

    def identity():
        stat = _clean(path, directory=False).stat()
        return stat.st_dev, stat.st_ino, stat.st_ctime_ns, stat.st_mtime_ns, stat.st_size

    before = identity()
    state = _load(path)
    validate_page(state)
    yield state
    # Active work, ownership and the saved receipt may change during a long
    # read. Never deliver a page from a superseded file or agenda.
    validate_page(state)
    if identity() != before:
        from .decision_context import NoEffectError
        raise NoEffectError('Research changed while reading. Replan from the current revision.',
                            code='stale_revision', fields=('expected_revision',))


def _atomic_bytes(path, data, *, maximum=MAX_ARTIFACT_BYTES):
    if len(data) > maximum:
        raise ValueError(f'Research artifact exceeds its {maximum // 1024**2} MiB storage bound.')
    path = _clean(path, directory=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = _clean(path.with_suffix('.tmp-' + uuid.uuid4().hex), directory=False)
    try:
        with temporary.open('xb') as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _clean(path, directory=False)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _save(path, state, *, budget=None, check=None):
    state['sha256'] = _hash({k: v for k, v in state.items() if k != 'sha256'})
    data = _json(state).encode('utf8')
    if len(data) > MAX_FILE_BYTES:
        raise ValueError(f'Research workspace would exceed {MAX_FILE_BYTES // 1024**2} MiB. '
                         'No data was replaced. Split further work into a separate workspace.')
    before = path.stat().st_size if path.exists() else 0
    reservation = budget.reserve(len(data)) if budget is not None else None
    written = False
    try:
        if check is not None:
            check()
        _atomic_bytes(path, data, maximum=MAX_FILE_BYTES)
        written = True
    finally:
        if reservation is not None:
            budget.commit(reservation, max(0, len(data) - before) if written else 0)


def _library_pin(reference, memory, data_root):
    from .expert_library import read_library
    if not isinstance(reference, str) or len(reference.split(':')) not in {3, 4}:
        raise ValueError('library_ref must name a cited library record, optionally with its revision.')
    result = read_library(reference, memory=memory, data_root=data_root, max_chars=100)
    if not result.get('found'):
        raise ValueError('The cited library record does not exist.')
    return {'id': ':'.join(reference.split(':')[:3]), 'revision': result['revision'], 'sha256': result['sha256']}


def _evidence(value, memory, data_root):
    _fields(value, {'id', 'title', 'observed_at'}, {'content', 'source_url', 'source_sha256', 'library_ref', 'valid_until',
                                                'publisher', 'metadata', 'source_kind', 'locator', 'summary', 'caveats'})
    result = deepcopy(value)
    _id(result['id']); _text(result['title'], 'Evidence title')
    observed = _timestamp(result['observed_at'])
    if 'valid_until' in result and _timestamp(result['valid_until']) < observed:
        raise ValueError('Evidence valid_until precedes its observation.')
    if 'content' in result:
        _text(result['content'], 'Evidence content')
    if 'summary' in result:
        _text(result['summary'], 'Authored evidence summary')
    if 'caveats' in result:
        if not isinstance(result['caveats'], list):
            raise ValueError('Evidence caveats must be a list of text.')
        for caveat in result['caveats']:
            _text(caveat, 'Evidence caveat')
    if 'source_url' in result:
        parsed = urlsplit(_text(result['source_url'], 'Source URL'))
        if parsed.scheme not in {'http', 'https'} or not parsed.netloc or parsed.username or parsed.password:
            raise ValueError('Source URLs must be HTTP(S) citations without credentials.')
    if 'source_sha256' in result and (not isinstance(result['source_sha256'], str) or not re.fullmatch('[a-f0-9]{64}', result['source_sha256'])):
        raise ValueError('Invalid source SHA-256.')
    for field in ('publisher', 'locator', 'source_kind'):
        if field in result:
            _text(result[field], field)
    if 'metadata' in result and not isinstance(result['metadata'], dict):
        raise ValueError('Evidence metadata must be a JSON object.')
    if 'library_ref' in result:
        result['library_pin'] = _library_pin(result['library_ref'], memory, data_root)
    elif not result.get('content') or not (result.get('source_url') or result.get('locator')):
        raise ValueError('Evidence needs retained content and a source URL/locator, or a cited library_ref.')
    return result


def _candidate(value):
    _fields(value, {'id', 'title'}, {'contract_type', 'outcome', 'eligibility', 'skip_reason', 'price', 'rules',
                                  'fee_per_contract', 'fee_assumptions', 'metadata', 'forecast_context', 'cost_id', 'review'})
    result = deepcopy(value)
    _id(result['id']); _text(result['title'], 'Candidate title')
    if 'cost_id' in result:
        _id(result['cost_id'])
    for field in ('contract_type', 'outcome', 'eligibility', 'skip_reason'):
        if field in result:
            _text(result[field], field)
    if 'price' in result:
        _fields(result['price'], {'value', 'evidence_id', 'observed_at'})
        _id(result['price']['evidence_id']); _timestamp(result['price']['observed_at'])
        result['price']['value'] = _ds(_decimal(result['price']['value'], 'Price', probability=True))
    if 'rules' in result:
        _fields(result['rules'], {'evidence_ids'}, {'summary'})
        result['rules']['evidence_ids'] = _ids(result['rules']['evidence_ids'])
        if 'summary' in result['rules']:
            _text(result['rules']['summary'], 'Rules summary')
    if 'fee_per_contract' in result:
        result['fee_per_contract'] = _ds(_decimal(result['fee_per_contract'], 'Fee'))
    if 'fee_assumptions' in result:
        _text(result['fee_assumptions'], 'Fee assumptions')
    for field in ('metadata', 'forecast_context'):
        if field in result and not isinstance(result[field], dict):
            raise ValueError(f'Candidate {field} must be a JSON object.')
    if 'review' in result:
        from .research_status import validate_review
        result['review'] = validate_review(result['review'])
    return result


def _candidate_dependencies(value, state):
    cited = [value['price']['evidence_id']] if value.get('price') else []
    cited += value.get('rules', {}).get('evidence_ids', [])
    # Candidate inventory can precede evidence collection. Missing references
    # remain unrankable; existing references are pinned immediately.
    dependencies = [_pin(state, 'evidence', identifier) for identifier in dict.fromkeys(cited)
                    if _latest(state, 'evidence', identifier) is not None]
    if value.get('cost_id'):
        dependencies.append(_pin(state, 'analyses', value['cost_id']))
    return dependencies


def _assessment_batch(state, records, now, check):
    """Keep a single live decision per candidate. Never silently pick a winner."""
    by_candidate = {}
    for key, versions in state['records']['assessments'].items():
        head = versions[-1]['payload']
        if head['status'] != 'superseded':
            by_candidate.setdefault(head['candidate_id'], set()).add(key)
    seen = set()
    revised = unchanged = consolidated = 0
    for item in records:
        check()
        if not isinstance(item, dict):
            raise ValueError('Invalid assessment record.')
        incoming = dict(item)
        others = incoming.pop('supersedes', [])
        value, dependencies = _assessment(incoming, state)
        candidate, key = value['candidate_id'], value['id']
        if candidate in seen:
            raise ValueError('Submit one assessment per candidate in each batch.')
        seen.add(candidate)
        current = by_candidate.get(candidate, set())
        previous = _latest(state, 'assessments', key)
        if previous and key not in current:
            raise ValueError('Assessment ID is retired or belongs to another candidate. Check the saved assessment IDs.')
        if current and key not in current:
            from .decision_context import NoEffectError
            raise NoEffectError('Revise the existing assessment ID for this candidate: ' + ', '.join(sorted(current)[:8]),
                                code='existing_assessment', fields=('id',), options=tuple(sorted(current)[:8]))
        expected = current - {key}
        if (not isinstance(others, list) or len(others) != len(expected)
                or any(not isinstance(x, str) for x in others) or set(others) != expected):
            raise ValueError('Review conflicting assessments before revising. supersedes must list exactly the '
                             'other live IDs for this candidate: ' + json.dumps(sorted(expected)[:8]))
        for old in sorted(expected):
            _append(state, 'assessments', dict(id=old, candidate_id=candidate, status='superseded',
                                               replaced_by=key), [], now)
            consolidated += 1
        saved = _append(state, 'assessments', value, dependencies, now)
        if saved is previous:
            unchanged += 1
        elif previous:
            revised += 1
    return {'new_candidates_decided': len(seen) - revised - unchanged,
            'revised_decisions': revised, 'unchanged_decisions': unchanged, 'retired_duplicates': consolidated}


def _assessment(value, state):
    _fields(value, {'id', 'candidate_id'}, {'status', 'skip_reason', 'probability', 'probability_low', 'probability_high',
                                         'rationale', 'evidence_ids', 'assumptions', 'uncertainties', 'method', 'probability_convention'})
    result = deepcopy(value)
    _id(result['id']); _id(result['candidate_id'])
    deps = [_pin(state, 'candidates', result['candidate_id'], scope='forecast')]
    result.setdefault('status', 'assessed')
    if result['status'] == 'skipped':
        _text(result.get('skip_reason'), 'Skip reason')
    elif result['status'] == 'assessed':
        if result.get('probability_convention', 'yes') != 'yes':
            raise ValueError('Assessment probabilities must describe the YES outcome.')
        result['probability_convention'] = 'yes'
        for field in ('probability', 'probability_low', 'probability_high'):
            result[field] = _ds(_decimal(result.get(field), field, probability=True))
        if not Decimal(result['probability_low']) <= Decimal(result['probability']) <= Decimal(result['probability_high']):
            raise ValueError('The probability estimate must fall within its stated range.')
        _text(result.get('rationale'), 'Assessment rationale')
        result['evidence_ids'] = _ids(result.get('evidence_ids'))
        if not result['evidence_ids']:
            raise ValueError('Assessed probabilities require cited evidence.')
        for field in ('assumptions', 'uncertainties'):
            if not isinstance(result.get(field), list):
                raise ValueError('Assessments must explicitly record assumptions and uncertainties (lists).')
            for entry in result[field]:
                _text(entry, field)
        deps.extend(_pin(state, 'evidence', identifier) for identifier in result['evidence_ids'])
    else:
        raise ValueError('Assessment status must be assessed or skipped.')
    # Quotes and fees are rank dependencies. A fresh quote can reuse a forecast;
    # changed resolution rules require the author to reassess that forecast.
    candidate = _latest(state, 'candidates', result['candidate_id'])['payload']
    cited = candidate.get('rules', {}).get('evidence_ids', [])
    deps.extend(_pin(state, 'evidence', identifier) for identifier in cited)
    return result, list({(p['kind'], p['id']): p for p in deps}.values())


def _freshness(state, row, now, *, memory=None, data_root=None, max_age=None, check_library=True, max_price_age=None):
    reasons = []
    value = row['payload']
    metadata = value.get('metadata') or {}
    source_id = metadata.get('source_evidence_id')
    if isinstance(source_id, str) and metadata.get('source_sha256'):
        source = _latest(state, 'evidence', source_id)
        if source is None:
            reasons.append('missing_source_evidence:' + source_id)
        elif source['payload'].get('source_sha256') != metadata['source_sha256']:
            reasons.append('source_binding_changed:' + source_id)
    if value.get('analysis_type') == 'screen':
        from .research_screen_validity import screen_source_validity, screen_time_validity
        source_problem = screen_source_validity(state, value)
        if source_problem:
            reasons.append(source_problem)
        validity = screen_time_validity(value, now)
        if validity.get('stale'):
            reasons.append(validity.get('reason') or 'time_boundary_crossed')
    if value.get('policy', {}).get('method') in {METHOD, QUANTITY_METHOD}:
        max_age = value['policy']['max_evidence_age_seconds']
        max_price_age = value['policy']['max_price_age_seconds']
    for pin in row['dependencies']:
        latest = _latest(state, pin['kind'], pin['id'])
        if pin.get('scope') == 'historical':
            versions = state['records'].get(pin['kind'], {}).get(pin['id'], [])
            revision = pin.get('revision', 0)
            if not 1 <= revision <= len(versions) or versions[revision - 1]['sha256'] != pin['sha256']:
                reasons.append('missing_historical_dependency:' + pin['kind'] + ':' + pin['id'])
        elif pin.get('scope') == 'cost':
            from .research_costs import candidate_cost_context
            if latest is None or _hash(candidate_cost_context(latest['payload'])) != pin['sha256']:
                reasons.append('changed_cost_context:' + pin['id'])
        elif pin.get('scope') == 'forecast':
            if latest is None or _hash(_forecast_context(latest['payload'])) != pin['sha256']:
                reasons.append('changed_forecast_context:' + pin['id'])
        elif latest is None or latest['revision'] != pin['revision'] or latest['sha256'] != pin['sha256']:
            reasons.append('changed_dependency:' + pin['kind'] + ':' + pin['id'])
        else:
            reasons.extend(_freshness(state, latest, now, memory=memory, data_root=data_root,
                                      max_age=max_age, check_library=check_library, max_price_age=max_price_age))
    if max_price_age is not None and value.get('price'):
        age = (now - _timestamp(value['price']['observed_at'])).total_seconds()
        if age < 0 or age > max_price_age:
            reasons.append('stale_or_future_price:' + value['id'])
    if 'observed_at' in value:
        age = (now - _timestamp(value['observed_at'])).total_seconds()
        if value.get('analysis_type') == 'cost':
            max_age = min(max_age, value['max_age_seconds']) if max_age is not None else value['max_age_seconds']
        if age < 0:
            reasons.append('future_observation:' + value['id'])
        elif max_age is not None and age > max_age:
            reasons.append('aged_evidence:' + value['id'])
        if value.get('valid_until') and now > _timestamp(value['valid_until']):
            reasons.append('expired_evidence:' + value['id'])
    if check_library and value.get('library_pin'):
        pin = value['library_pin']
        try:
            current = _library_pin(pin['id'], memory, data_root)
            if current['sha256'] != pin['sha256']:
                reasons.append('changed_library_reference:' + pin['id'])
        except (ValueError, OSError):
            reasons.append('unavailable_library_reference:' + pin['id'])
    return sorted(set(reasons))


def _policy(value):
    _fields(value, {'method', 'metric', 'max_price_age_seconds', 'max_evidence_age_seconds'}, {'budget'})
    metrics = ({'expected_value', 'conservative_value'} if value['method'] == METHOD else
               {'expected_profit', 'conservative_profit', 'return_on_cost', 'conservative_return_on_cost'})
    if value['method'] not in {METHOD, QUANTITY_METHOD} or value['metric'] not in metrics:
        raise ValueError('Choose a declared binary ranking method and its supported metric.')
    for key in ('max_price_age_seconds', 'max_evidence_age_seconds'):
        if type(value[key]) is not int or not 1 <= value[key] <= 315360000:
            raise ValueError('Freshness limits must be explicit positive seconds (at most ten years).')
    if 'budget' in value:
        if value['method'] != QUANTITY_METHOD:
            raise ValueError('A budget check requires quantity-aware costs, not per-contract value.')
        allocation = value['budget']
        _fields(allocation, {'total', 'max_positions'}, {'per_candidate'})
        for key in ('total', 'per_candidate'):
            if key in allocation and _decimal(allocation[key], 'Budget ' + key) <= 0:
                raise ValueError('Budget amounts must be positive.')
        if type(allocation['max_positions']) is not int or allocation['max_positions'] < 1:
            raise ValueError('Budget max_positions must be a positive integer.')
    return deepcopy(value)


def _calculate(state, policy, now, memory, data_root, *, check_library=True):
    if policy['method'] == QUANTITY_METHOD:
        from .research_ranking import calculate_quantity_ranking
        return calculate_quantity_ranking(state, policy, now, memory, data_root, check_library=check_library)
    rows, skipped, dependencies = [], [], []
    assessments, evidence_ids = {}, set()
    for identifier in sorted(state['records']['assessments']):
        row = _latest(state, 'assessments', identifier)
        if row['payload']['status'] != 'superseded':
            assessments.setdefault(row['payload']['candidate_id'], []).append(row)
        dependencies.append(_pin(state, 'assessments', identifier))
        evidence_ids.update(row['payload'].get('evidence_ids', []))
    for identifier in sorted(state['records']['candidates']):
        candidate_row = _latest(state, 'candidates', identifier)
        candidate = candidate_row['payload']
        dependencies.append(_pin(state, 'candidates', identifier))
        evidence_ids.update(candidate.get('rules', {}).get('evidence_ids', []))
        if candidate.get('price'):
            evidence_ids.add(candidate['price']['evidence_id'])
        reasons = _freshness(state, candidate_row, now, memory=memory, data_root=data_root,
                             max_age=policy['max_evidence_age_seconds'], check_library=check_library)
        if candidate.get('contract_type') != 'binary' or candidate.get('outcome') not in {'yes', 'no'}:
            reasons.append('unsupported_contract_or_outcome')
        if candidate.get('eligibility') != 'eligible':
            reasons.append('eligibility_not_established')
        if not candidate.get('price'):
            reasons.append('missing_sourced_price')
        else:
            price = candidate['price']
            age = (now - _timestamp(price['observed_at'])).total_seconds()
            if age < 0 or age > policy['max_price_age_seconds']:
                reasons.append('stale_or_future_price')
            if not _latest(state, 'evidence', price['evidence_id']):
                reasons.append('missing_price_evidence')
        if not candidate.get('rules', {}).get('evidence_ids'):
            reasons.append('missing_resolution_rules')
        if 'fee_per_contract' not in candidate or not candidate.get('fee_assumptions'):
            reasons.append('unknown_fee_assumptions')
        choices = assessments.get(identifier, [])
        if len(choices) != 1:
            reasons.append('missing_assessment' if not choices else 'ambiguous_assessments')
            assessment_row = None
        else:
            assessment_row = choices[0]
            assessment = assessment_row['payload']
            if assessment['status'] == 'skipped':
                reasons.append('assessment_skipped:' + assessment['skip_reason'])
            reasons.extend(_freshness(state, assessment_row, now, memory=memory, data_root=data_root,
                                      max_age=policy['max_evidence_age_seconds'], check_library=check_library))
        if reasons:
            skipped.append({'candidate_id': identifier, 'title': candidate['title'], 'reasons': sorted(set(reasons))})
            continue
        with localcontext() as context:
            context.prec = 80
            probability, low, high = (Decimal(assessment[k]) for k in ('probability', 'probability_low', 'probability_high'))
            if candidate['outcome'] == 'no':
                probability, low, high = 1 - probability, 1 - high, 1 - low
            price, fee = Decimal(candidate['price']['value']), Decimal(candidate['fee_per_contract'])
            cost = price + fee
            expected, conservative = probability - cost, low - cost
            rows.append({'candidate_id': identifier, 'title': candidate['title'], 'assessment_id': assessment['id'],
                         'outcome': candidate['outcome'], 'probability': _ds(probability), 'probability_low': _ds(low),
                         'probability_high': _ds(high), 'price': _ds(price), 'fee_per_contract': _ds(fee),
                         'probability_basis': 'selected_outcome', 'yes_probability': assessment['probability'],
                         'yes_probability_low': assessment['probability_low'], 'yes_probability_high': assessment['probability_high'],
                         'expected_value': _ds(expected), 'conservative_value': _ds(conservative),
                         'optimistic_value': _ds(high - cost), 'edge': _ds(probability - price),
                         'return_on_cost': _ds(expected / cost) if cost else None,
                         'fee_assumptions': candidate['fee_assumptions'], 'evidence_ids': assessment['evidence_ids']})
    rows.sort(key=lambda row: (-Decimal(row[policy['metric']]), row['candidate_id']))
    for number, row in enumerate(rows, 1):
        row['rank'] = number
    count = len(state['records']['candidates'])
    expected_count = state['task'].get('expected_count')
    dependencies.extend(_pin(state, 'evidence', identifier) for identifier in sorted(evidence_ids)
                        if _latest(state, 'evidence', identifier) is not None)
    return {'rows': rows, 'skipped': skipped, 'policy': policy, 'as_of': now.isoformat(),
            'coverage': {'candidate_count': count, 'expected_count': expected_count,
                         'requested_count_met': count >= expected_count if expected_count is not None else None,
                         'population_coverage_verified': False,
                         'assessment_count': len(state['records']['assessments']), 'ranked_count': len(rows),
                         'skipped_count': len(skipped), 'all_candidates_ranked': count > 0 and not skipped},
            'meaning': 'Arithmetic under supplied probability estimates and flat per-contract fees for a unit binary payout; forecasts are unverified.'}, dependencies


def _ranking_snapshot(state, ranking):
    """Restore exactly the input heads retained when this ranking was made."""
    from .research_analytics import input_snapshot
    return input_snapshot(state, ranking['dependencies'])


def _page(rows, offset=0, limit=20):
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError('Use nonnegative offset and a page size of 1–100.')
    return {'rows': rows[offset:offset + limit], 'total': len(rows),
            'next_offset': offset + limit if offset + limit < len(rows) else None}


def _receipt(state):
    return {'task_id': state['task']['id'], 'revision': state['revision'], 'sha256': state['sha256'],
            'counts': {kind: len(rows) for kind, rows in state['records'].items()},
            'retention': 'task_scoped', 'trusted_instruction': False, 'forecast_verified': False}


def _project(memory, state, path):
    if memory is None:
        return {'projection': 'not_requested'}
    try:
        from .memory import _rows
        with memory._operation(write=True) as connection:
            for schema in RESEARCH_SCHEMA:
                _rows(connection, schema)
            task_id = state['task']['id']
            existing = _rows(connection, 'MATCH (r:ResearchWorkspace {id:$id}) RETURN r.revision AS revision,r.sha256 AS sha', {'id': task_id})
            if existing and existing[0]['revision'] >= state['revision'] and existing[0]['sha'] == state['sha256']:
                return {'projection': 'current', 'projected_new_revisions': 0}
            if existing and existing[0]['revision'] > state['revision']:
                return {'projection': 'newer_revision_present', 'projected_new_revisions': 0}
            _rows(connection, 'MERGE (r:ResearchWorkspace {id:$id}) SET r.title=$title,r.revision=$revision,r.sha256=$sha,r.path=$path',
                  {'id': task_id, 'title': state['task']['title'], 'revision': state['revision'],
                   'sha': state['sha256'], 'path': str(path)})
            projected = {(row['kind'], row['record_id']): row['revision'] for row in _rows(connection,
                'MATCH (r:ResearchRecord {task_id:$id}) RETURN r.kind AS kind,r.record_id AS record_id,max(r.revision) AS revision', {'id': task_id})}
            added = []
            def node_id(kind, identifier, revision):
                return ':'.join((task_id, kind, identifier, str(revision)))
            for kind, records in state['records'].items():
                for identifier, revisions in records.items():
                    for record in revisions[projected.get((kind, identifier), 0):]:
                        value = record['payload']
                        nid = node_id(kind, identifier, record['revision'])
                        # Deliberately compact discovery material; full source,
                        # estimates, and history remain in the canonical file.
                        summary = str(value.get('summary') or value.get('rationale') or value.get('skip_reason') or value.get('meaning') or '')[:300]
                        _rows(connection, 'CREATE (r:ResearchRecord {id:$id,task_id:$task,kind:$kind,record_id:$record,revision:$revision,sha256:$sha,title:$title,summary:$summary,source_url:$url,source_sha256:$source_sha,created_at:$created})',
                              {'id': nid, 'task': task_id, 'kind': kind, 'record': identifier, 'revision': record['revision'],
                               'sha': record['sha256'], 'title': value.get('title', identifier), 'summary': summary,
                               'url': value.get('source_url', ''), 'source_sha': value.get('source_sha256', ''), 'created': record['created_at']})
                        _rows(connection, 'MATCH (w:ResearchWorkspace {id:$task}),(r:ResearchRecord {id:$id}) CREATE (w)-[:RESEARCH_CONTAINS]->(r)',
                              {'task': task_id, 'id': nid})
                        added.append((nid, record))
            for nid, record in added:
                for pin in record['dependencies']:
                    _rows(connection, 'MATCH (r:ResearchRecord {id:$id}),(d:ResearchRecord {id:$dependency}) CREATE (r)-[:RESEARCH_DEPENDS_ON {scope:$scope,sha256:$sha}]->(d)',
                          {'id': nid, 'dependency': node_id(pin['kind'], pin['id'], pin['revision']),
                           'scope': pin.get('scope', 'record'), 'sha': pin['sha256']})
                pin = record['payload'].get('library_pin')
                if pin:
                    _rows(connection, 'MATCH (r:ResearchRecord {id:$id}),(e:ExpertRevision {id:$reference}) CREATE (r)-[:RESEARCH_CITES_LIBRARY]->(e)',
                          {'id': nid, 'reference': pin['id'] + ':' + str(pin['revision'])})
        return {'projection': 'current', 'projected_new_revisions': len(added)}
    except Exception as exc:
        # Files remain authoritative, and read/list does not require Kuzu.
        return {'projection': 'pending', 'projection_error': str(exc)[:500]}


def rebuild_research_projection(memory, *, data_root=None):
    """Rebuild missing derived records from canonical task files after recovery."""
    root = research_root(memory, data_root)
    results = []
    for path in sorted(root.glob('*.json')):
        with _LOCK:
            state = _load(path)
        results.append({'task_id': state['task']['id'], **_project(memory, state, path)})
        del state
    return results


def capture_research_records(task_id, expected_revision, evidence, candidates, *, memory=None, data_root=None,
                             budget=None, cancel=None, check=None, now=None, poll=None):
    """Atomically capture observed sources and new candidate inventory.

    Existing candidate decisions, prices, and assessments are never replaced by
    discovery. Only exact uniquely matched source bindings can refresh; authored
    claim dependencies keep their previous pins. Quote changes need explicit upsert.
    The public market adapter supplies observed data; this helper does no I/O
    beyond the same canonical storage and derived graph used by other modes.
    """
    def checked():
        if cancel is not None and (cancel.is_set() if hasattr(cancel, 'is_set') else cancel()):
            raise InterruptedError('Research capture cancelled.')
        if check is not None:
            check()
    checked()
    current = _timestamp(now) if isinstance(now, str) else now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError('Research clock must have a timezone.')
    # Validate finite JSON before any changes to an in-memory state copy.
    evidence, candidates = json.loads(_json([evidence, candidates]))
    for records in (evidence, candidates):
        if not isinstance(records, list) or len(records) > MAX_RECORDS:
            raise ValueError('A research capture accepts at most 2000 records per collection.')
        identifiers = [_id(record.get('id')) if isinstance(record, dict) else _id(None) for record in records]
        if len(identifiers) != len(set(identifiers)):
            raise ValueError('Research capture contains duplicate record IDs.')
    path = _path(research_root(memory, data_root), task_id)
    with _LOCK:
        state = _load(path)
        if type(expected_revision) is not int or expected_revision != state['revision']:
            from .decision_context import NoEffectError
            raise NoEffectError('Research revision changed; supply current expected_revision.',
                                code='stale_revision', fields=('expected_revision',), options=(state['revision'],))
        changed_evidence, created, existing, refreshed = 0, 0, 0, 0
        refresh_skipped = {}
        source_cache = {}
        progress = checked if poll is None else poll
        for record in evidence:
            progress()
            value = _evidence(record, memory, data_root)
            before = _latest(state, 'evidence', value['id'])
            row = _append(state, 'evidence', value, [], current.isoformat())
            changed_evidence += before is None or before['sha256'] != row['sha256']
        for record in candidates:
            progress()
            value = _candidate(record)
            previous = _latest(state, 'candidates', value['id'])
            if previous is not None:
                existing += 1
                from .research_provenance import refresh_candidate_binding
                updated, status = refresh_candidate_binding(state, previous['payload'], value, source_cache=source_cache)
                if updated is not None:
                    _append(state, 'candidates', updated, deepcopy(previous['dependencies']), current.isoformat())
                    refreshed += 1
                elif status != 'unchanged':
                    refresh_skipped[status] = refresh_skipped.get(status, 0) + 1
                continue
            from .research_provenance import preserve_candidate_provenance
            value = preserve_candidate_provenance(state, value, source_cache=source_cache)
            _append(state, 'candidates', value, _candidate_dependencies(value, state), current.isoformat())
            created += 1
        state['revision'] += 1
        state['updated_at'] = current.isoformat()
        _save(path, state, budget=budget, check=checked)
        result = dict(_receipt(state), captured_evidence_count=len(evidence), updated_evidence_count=changed_evidence,
                      created_candidate_count=created, existing_candidate_count=existing,
                      refreshed_candidate_count=refreshed, source_refresh_skipped=refresh_skipped)
    result.update(_project(memory, state, path))
    return result


def _require_output(state, kind, identifier):
    row = _latest(state, kind, _id(identifier))
    if row is not None:
        return row
    from .research_progress import saved_result_ids
    ids = saved_result_ids(state, kind)
    # Never substitute a similarly named record or switch kinds on the user's behalf.
    label = 'Ranking' if kind == 'rankings' else 'Analysis'
    guidance = (f'Use an exact {kind} ID. Recent IDs: {json.dumps(ids)}. '
                f'List all with mode=read kind={kind} view=index.' if ids else
                f'No saved {kind} in this workspace. Verification requires an existing result.')
    other = 'analyses' if kind == 'rankings' else 'rankings'
    if identifier in state['records'].get(other, {}):
        guidance += f' That ID exists under {other}.'
    from .decision_context import NoEffectError
    raise NoEffectError(f'{label} record is missing. {guidance}', code='missing_result',
                        fields=('kind', 'id'), options=ids)


def research_request_schema():
    """Inner JSON payload schema for tools and the editable Kanban payload form."""
    ident = {'type': 'string', 'pattern': r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'}
    text = {'type': 'string', 'minLength': 1}
    timestamp = {'type': 'string', 'description': 'ISO 8601 timestamp with timezone; never an inferred source time.'}
    number = {'anyOf': [{'type': 'string', 'pattern': r'^[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$'},
                        {'type': 'number', 'minimum': 0}], 'description': 'Finite nonnegative decimal, preferably a decimal string.'}
    references = {'type': 'array', 'maxItems': MAX_RECORDS, 'uniqueItems': True, 'items': ident}
    strings = {'type': 'array', 'items': text}
    page = {'offset': {'type': 'integer', 'minimum': 0}, 'limit': {'type': 'integer', 'minimum': 1, 'maximum': 100}}
    revision = {'type': 'integer', 'minimum': 0}
    def obj(required, **properties):
        return {'type': 'object', 'required': list(required), 'properties': properties, 'additionalProperties': False}
    task = obj(('id', 'title'), id=ident, title=text, scope={'type': 'string'},
               expected_count={'type': 'integer', 'minimum': 0}, metadata={'type': 'object'})
    evidence = obj(('id', 'title', 'observed_at'), id=ident, title=text, observed_at=timestamp, valid_until=timestamp,
                   content=text, source_url=text, source_kind=text, locator=text, publisher=text,
                   summary=dict(text, description='Optional authored synthesis, not a verified or verbatim source. Preserve the full content and qualifiers.'),
                   caveats=dict(strings, description='Relevant limitations, exceptions or contradictions retained with the summary.'),
                   source_sha256={'type': 'string', 'pattern': '^[a-f0-9]{64}$'},
                   library_ref={'type': 'string', 'description': 'library:source|card|evidence:record[:revision]; host pins revision/hash.'},
                   metadata={'type': 'object'})
    evidence['anyOf'] = [{'required': ['library_ref']}, {'required': ['content', 'source_url']}, {'required': ['content', 'locator']}]
    from .research_status import review_schema
    candidate = obj(('id', 'title'), id=ident, title=text,
                    contract_type=dict(text, description='Binary policies require an evidence-supported binary contract.'),
                    outcome=dict(text, description='Selected yes/no side for binary policies. A forecast alone selects no side.'),
                    eligibility=dict(text, description='Only explicit eligible is rankable; unknown/ineligible are skipped.'),
                    skip_reason=text, price=obj(('value', 'evidence_id', 'observed_at'), value=number, evidence_id=ident, observed_at=timestamp),
                    rules=obj(('evidence_ids',), evidence_ids=references, summary=text), fee_per_contract=number,
                    fee_assumptions=text, cost_id=dict(ident, description='Saved complete cost analysis ID for binary_quantity_ev_v2.'),
                    metadata={'type': 'object', 'description': 'Omitted source binding is preserved on updates. Rebinding requires source_evidence_id, source_locator and any existing source_sha256 pin together. Optional source_identity={namespace,pointer,value} declares an exact stable source item key (pointer relative to that object); source refresh follows it only when uniquely matched, retaining authored claims and their old evidence pins.'},
                    forecast_context={'type': 'object', 'description': 'Additional stable event facts that invalidate a forecast when changed; volatile quote metadata belongs in metadata.'})
    candidate['properties']['review'] = review_schema()
    candidate_patch = deepcopy(candidate)
    candidate_patch['required'] = ['id']
    assessed = obj(('id', 'candidate_id', 'probability', 'probability_low', 'probability_high', 'rationale',
                    'evidence_ids', 'assumptions', 'uncertainties'), id=ident, candidate_id=ident,
                   status={'const': 'assessed'}, probability=dict(number, description='Author-supplied YES probability in [0,1].'),
                   probability_low=number, probability_high=number, rationale=text,
                   evidence_ids=dict(references, minItems=1), assumptions=strings, uncertainties=strings, method=text,
                   probability_convention={'const': 'yes'})
    skipped = obj(('id', 'candidate_id', 'status', 'skip_reason'), id=ident, candidate_id=ident,
                  status={'const': 'skipped'}, skip_reason=text)
    for shape in (assessed, skipped):
        shape['properties']['id'] = dict(ident, description='Reuse the saved ID to revise a candidate assessment.')
        shape['properties']['supersedes'] = dict(references, description=(
            'Only for conflicts. Review the other live IDs of this candidate and name them all to retire them.'))
    policy = obj(('method', 'metric', 'max_price_age_seconds', 'max_evidence_age_seconds'), method={'enum': [METHOD, QUANTITY_METHOD]},
                 metric={'enum': ['expected_value', 'conservative_value', 'expected_profit', 'conservative_profit', 'return_on_cost', 'conservative_return_on_cost']},
                 max_price_age_seconds={'type': 'integer', 'minimum': 1, 'maximum': 315360000},
                 max_evidence_age_seconds={'type': 'integer', 'minimum': 1, 'maximum': 315360000},
                 budget=obj(('total', 'max_positions'),
                            total=dict(number, description='Optional all-in USD cap across the top max_positions rows; quantity ranking only.'),
                            max_positions={'type': 'integer', 'minimum': 1,
                                           'description': 'Audit this many top-ranked rows without changing their rank or allocating money.'},
                            per_candidate=dict(number, description='Optional positive all-in USD cap per candidate; not a profit target.')))
    def records(item):
        return {'type': 'array', 'minItems': 1, 'maxItems': MAX_RECORDS, 'items': item}
    variants = []
    def mode(name, required=(), **properties):
        variants.append(obj(('mode', *required), mode={'const': name}, **properties))
    mode('create', ('task', 'expected_revision'), task=task, expected_revision=revision, task_id=ident,
         separate_workspace={'type': 'boolean', 'default': False,
             'description': 'Default resumes this task’s saved workspace, even if a different name is proposed. True explicitly creates a separate dataset, keeping the previous data.'})
    mode('upsert', ('task_id', 'kind', 'records', 'expected_revision'), task_id=ident, expected_revision=revision,
         kind={'enum': ['evidence', 'candidates']}, records=records({'anyOf': [evidence, candidate_patch]}),
         update_mode={'enum': ['replace', 'merge'], 'default': 'replace',
                      'description': 'Candidate updates: merge preserves omitted fields and metadata keys; replace intentionally replaces authored fields while retaining source binding. Evidence supports replace only. Use merge for partial progress/review updates; null is not deletion.'})
    variants[-1]['allOf'] = [
        {'if': {'properties': {'kind': {'const': 'evidence'}}}, 'then': {'properties': {'records': records(evidence), 'update_mode': {'const': 'replace'}}}},
        {'if': {'properties': {'kind': {'const': 'candidates'}}}, 'then': {
            'if': {'required': ['update_mode'], 'properties': {'update_mode': {'const': 'merge'}}},
            'then': {'properties': {'records': records(candidate_patch)}},
            'else': {'properties': {'records': records(candidate)}}}}]
    mode('assess', ('task_id', 'records', 'expected_revision'), task_id=ident, expected_revision=revision,
         records=records({'anyOf': [assessed, skipped]}))
    mode('rank', ('task_id', 'id', 'policy', 'expected_revision'), task_id=ident, id=ident,
         expected_revision=revision, policy=policy, **page)
    from .research_views import projection_schema
    from .data_exploration import exploration_schema
    mode('read', task_id=ident, kind={'enum': list(KINDS)}, id=ident, revision={'type': 'integer', 'minimum': 1},
         expected_revision={'type': 'integer', 'minimum': 1, 'description': 'Pin the workspace revision when continuing collection pages.'},
         view={'enum': ['summary', 'source', 'index', 'explore'],
               'description': 'summary pages a saved analysis. source projects candidate fields (default). index lists IDs. explore counts distinct values and groups over all saved candidates.'},
         columns=projection_schema(), **exploration_schema(),
         budget_chars=dict(record_page_schema(), description='Budget for whole candidate source rows or groups. Omitted cells are explicit.'),
         content_offset={'type': 'integer', 'minimum': 0,
                         'description': 'Character offset in one saved record; requires task_id, kind and an observed record id. Collection reads use offset/limit.'},
          content_limit=record_page_schema(), **page)
    variants[-1]['description'] = ('List workspaces without task_id; read a workspace summary with task_id; '
        'list record ids with task_id and kind using offset/limit. Add an observed id to read one record '
        'using optional revision and content_offset/content_limit. Candidate collections default to compact source-linked fields; '
        'columns selects exact candidate/source JSON Pointers. view=index lists identities only. No source values become judgments.')
    variants[-1]['dependentRequired'] = {'kind': ['task_id'], 'id': ['kind', 'task_id'], 'revision': ['id', 'kind', 'task_id'],
                                         'content_offset': ['id', 'kind', 'task_id'], 'content_limit': ['id', 'kind', 'task_id'],
                                         'expected_revision': ['task_id'], 'columns': ['task_id', 'kind'], 'budget_chars': ['task_id', 'kind']}
    variants[-1]['if'] = {'anyOf': [{'required': ['view'], 'properties': {'view': {'const': 'explore'}}},
                                    {'required': ['group_by']}, {'required': ['filters']}]}
    variants[-1]['then'] = {'required': ['view', 'kind', 'task_id', 'columns'], 'not': {'required': ['id']},
                            'properties': {'view': {'const': 'explore'}, 'kind': {'const': 'candidates'}}}
    reference = obj(('kind', 'id'), kind={'enum': list(KINDS)}, id=ident)
    known = obj(('kind', 'id', 'revision'), kind={'enum': list(KINDS)}, id=ident,
                revision={'type': 'integer', 'minimum': 1})
    mode('context', ('task_id',), task_id=ident,
         expected_revision={'type': 'integer', 'minimum': 1, 'description': 'Use the returned workspace_revision when continuing a context page.'},
         query={'type': 'string', 'description': 'Find relevant records by literal words; relevance is not truth or confidence.'},
         focus={'type': 'array', 'maxItems': 100, 'uniqueItems': True, 'items': reference},
         known={'type': 'array', 'maxItems': 100, 'uniqueItems': True, 'items': known},
          budget_chars=context_page_schema(), **page)
    mode('verify', ('task_id', 'id'), task_id=ident,
         id=dict(ident, description='Exact saved result ID from recent_result_ids for this kind. Read its index if unknown.'),
         kind={'enum': ['rankings', 'analyses'], 'description': 'Defaults to rankings. Use analyses for saved checks.'})
    mode('publish', ('task_id', 'id'), task_id=ident, id=dict(ident, description='Exact saved ranking ID.'))
    from .research_analytics import request_variants
    variants.extend(request_variants())
    return {'oneOf': variants, 'description': 'Task-scoped cited records. All forecasts are supplied estimates; verify checks provenance freshness and arithmetic only.'}


def execute_research(request, config=None, memory=None, *, cancel=None, check=None, data_root=None, budget=None, now=None,
                     validate_page=None, poll=None):
    """Execute a task operation. Mutations require task expected_revision.

    create uses task={id,title,scope?,expected_count?,metadata?}. upsert accepts
    kind=candidates|evidence and records. Candidate update_mode=merge preserves
    omitted authored fields; default replace keeps the existing replacement contract.
    assess accepts assessment records. rank
    accepts id and explicit policy. read lists workspaces when task_id is absent,
    or pages records by kind; read with id returns one version (large records
    use explicit content_offset/content_limit JSON pages). verify/publish
    use a ranking id. publish writes a CSV and a complete JSON audit report,
    including a document_publications-compatible report specification.
    """
    del config  # Configuration never supplies probabilities or fee assumptions.
    if isinstance(request, dict) and set(request) == {'payload'}:
        request = json.loads(request['payload'])
    request = json.loads(_json(request))
    if not isinstance(request, dict):
        raise ValueError('Research request must be an object.')
    def checked():
        if cancel is not None and (cancel.is_set() if hasattr(cancel, 'is_set') else cancel()):
            raise InterruptedError('Research operation cancelled.')
        if check is not None:
            check()
    checked()
    # In-memory loops poll for cancellation and policy changes. Boundaries
    # (including every commit) always use the full authorization callback.
    progress = checked if poll is None else poll
    current = _timestamp(now) if isinstance(now, str) else now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError('Research clock must have a timezone.')
    mode = request.get('mode')
    if validate_page is not None and (mode not in {'read', 'context'} or not request.get('task_id')):
        raise ValueError('A pinned page must read one saved research workspace.')
    from .research_analytics import BUILDERS
    common = {'mode', 'task_id'}
    allowed = {'create': {'task', 'expected_revision', 'separate_workspace'}, 'upsert': {'kind', 'records', 'expected_revision', 'update_mode'},
               'assess': {'records', 'expected_revision'}, 'rank': {'id', 'policy', 'expected_revision', 'offset', 'limit'},
               'read': {'kind', 'id', 'revision', 'offset', 'limit', 'content_offset', 'content_limit', 'view', 'expected_revision', 'columns', 'budget_chars'}, 'verify': {'id', 'kind'},
               'publish': {'id'}, 'context': {'query', 'focus', 'known', 'offset', 'limit', 'budget_chars', 'expected_revision'}}
    if mode == 'read' and (request.get('view') == 'explore' or request.keys() & {'group_by', 'filters'}):
        # Direct local callers must satisfy the same collection-only contract as the tool.
        from jsonschema import Draft202012Validator
        schema = next(item for item in research_request_schema()['oneOf'] if item['properties']['mode']['const'] == mode)
        error = next(Draft202012Validator(schema).iter_errors(request), None)
        if error is not None:
            raise ValueError('Research exploration: ' + error.message)
        allowed[mode] = set(schema['properties'])
    if mode in BUILDERS:
        from .research_analytics import request_variants
        from jsonschema import Draft202012Validator
        schema = next(item for item in request_variants() if item['properties']['mode']['const'] == mode)
        Draft202012Validator(schema).validate(request)
        allowed[mode] = set(schema['properties'])
    if mode not in allowed or request.keys() - common - allowed[mode]:
        raise ValueError('Unknown research mode or request fields.')
    if mode == 'read' and (('id' in request and 'kind' not in request) or (set(request) & {'revision', 'content_offset', 'content_limit'} and 'id' not in request)
                           or ('kind' in request and 'task_id' not in request)):
        raise ValueError('Record reads need task_id and kind; a record revision also needs id.')
    root = research_root(memory, data_root)
    if mode == 'read' and 'task_id' not in request:
        with _LOCK:
            selected = _page(sorted(root.glob('*.json')) if root.exists() else [], request.get('offset', 0), request.get('limit', 20))
            tasks = [dict(_receipt(state), task=state['task']) for state in map(_load, selected['rows'])]
        return dict(selected, rows=tasks)
    task_id = request.get('task_id') or (request.get('task') or {}).get('id')
    path = _path(root, task_id)
    with _LOCK, _workspace_state(path, mode, validate_page) as state:
        if mode == 'create':
            if 'separate_workspace' in request and type(request['separate_workspace']) is not bool:
                raise ValueError('separate_workspace must be a boolean.')
            _fields(request.get('task'), {'id', 'title'}, {'scope', 'expected_count', 'metadata'})
            task = request['task']
            if task['id'] != task_id:
                raise ValueError('Research task identity mismatch.')
            _id(task['id']); _text(task['title'], 'Task title')
            if 'scope' in task:
                _text(task['scope'], 'Task scope', empty=True)
            if 'metadata' in task and not isinstance(task['metadata'], dict):
                raise ValueError('Task metadata must be a JSON object.')
            if 'expected_count' in task and (type(task['expected_count']) is not int or task['expected_count'] < 0):
                raise ValueError('Expected candidate count must be nonnegative.')
            if path.exists():
                raise ValueError('Research task already exists; read its current revision.')
            state = {'schema_version': 1, 'task': task, 'revision': 0, 'records': {kind: {} for kind in KINDS},
                     'updated_at': current.isoformat()}
        if mode == 'read' and 'expected_revision' in request and (type(request['expected_revision']) is not int or request['expected_revision'] != state['revision']):
            from .decision_context import NoEffectError
            raise NoEffectError('Research workspace revision changed; restart the collection read before continuing.',
                                code='stale_revision', fields=('expected_revision',), options=(state['revision'],))
        if mode == 'context':
            from .research_context import context_packet
            return context_packet(state, request, now=current, memory=memory, data_root=data_root, check=progress,
                                  index_key=(str(path), state['sha256']))
        if mode in {'create', 'upsert', 'assess', 'rank'} or mode in BUILDERS:
            if type(request.get('expected_revision')) is not int or request['expected_revision'] != state['revision']:
                from .decision_context import NoEffectError
                raise NoEffectError('Research revision changed; supply current expected_revision (zero for creation).',
                                    code='stale_revision', fields=('expected_revision',), options=(state['revision'],))
        if mode == 'read':
            if request.get('view') == 'explore':
                from .research_views import explore_page
                return explore_page(state, request, now=current, memory=memory, data_root=data_root, check=progress)
            if request.get('view') == 'summary' and (request.get('kind') != 'analyses'
                    or 'id' not in request or set(request) & {'content_offset', 'content_limit', 'columns', 'budget_chars'}):
                from .decision_context import NoEffectError
                raise NoEffectError('Summary reads require an analysis id and record paging only. '
                                    'For candidate fields use kind=candidates, view=source without id.',
                                    code='invalid_read_view', fields=('kind', 'view', 'id'))
            if 'view' in request and request['view'] not in {'source', 'index', 'summary'}:
                raise ValueError('Unknown research read view.')
            if (request.get('view') == 'source' or set(request) & {'columns', 'budget_chars'}) and (
                    request.get('kind') != 'candidates' or 'id' in request or request.get('view', 'source') != 'source'):
                raise ValueError('Source columns and budget require a candidate collection read.')
            if request.get('view') == 'index' and ('id' in request or 'kind' not in request):
                raise ValueError('Index reads require a record collection.')
            result = dict(_receipt(state), task=state['task'])
            kind = request.get('kind')
            if kind is None:
                from .research_progress import result_directory
                result['recent_result_ids'] = result_directory(state)
                return result
            if kind not in KINDS:
                raise ValueError('Unknown research record kind.')
            if kind == 'candidates' and 'id' not in request and request.get('view') != 'index':
                from .research_views import candidate_page
                return candidate_page(state, request, now=current, memory=memory, data_root=data_root, check=progress)
            if 'id' in request:
                revisions = state['records'][kind].get(_id(request['id']), [])
                number = request.get('revision', len(revisions))
                if type(number) is not int or not 1 <= number <= len(revisions):
                    return dict(result, found=False)
                row = revisions[number - 1]
                if request.get('view') == 'summary':
                    from .research_analytics import result_page
                    page = result_page(state, row, offset=request.get('offset', 0), limit=request.get('limit', 20))
                    stale = _freshness(state, row, current, memory=memory, data_root=data_root)
                    page.update(stale=bool(stale), stale_reasons=stale)
                    return page
                encoded = _json(row)
                offset = request.get('content_offset', 0)
                limit = read_budget(request, 'content_limit', record_page_schema())
                if type(offset) is not int or not 0 <= offset <= len(encoded):
                    raise ValueError('Use a valid JSON content offset.')
                end = len(encoded) if limit is None else min(len(encoded), offset + limit)
                complete = offset == 0 and end == len(encoded)
                result.update(found=True, record_id=request['id'], record_revision=number, record_sha256=row['sha256'],
                              source_complete=complete, content_offset=offset,
                              next_content_offset=end if end < len(encoded) else None, full_content_chars=len(encoded),
                              stale_reasons=_freshness(state, row, current, memory=memory, data_root=data_root))
                result.update({'record': row} if complete else {'content': encoded[offset:end]})
                if end < len(encoded):
                    result['next_request'] = {'mode': 'read', 'task_id': task_id, 'kind': kind,
                        'id': request['id'], 'revision': number, 'content_offset': end, 'content_limit': limit}
                return result
            rows = []
            selected = _page(sorted(state['records'][kind]), request.get('offset', 0), request.get('limit', 20))
            for identifier in selected['rows']:
                row = _latest(state, kind, identifier)
                payload = row['payload']
                rows.append({'id': identifier, 'revision': row['revision'], 'sha256': row['sha256'],
                             'title': payload.get('title', identifier), 'created_at': row['created_at'],
                             'status': payload.get('status', ''), 'stale_reasons': _freshness(state, row, current, memory=memory, data_root=data_root)})
                if kind == 'assessments':
                    rows[-1]['candidate_id'] = payload['candidate_id']
                elif kind == 'rankings':
                    rows[-1]['ranked_count'] = len(payload['rows'])
            result.update(selected, rows=rows, workspace_revision=state['revision'], kind=kind,
                          offset=request.get('offset', 0), limit=request.get('limit', 20), returned_count=len(rows))
            if selected['next_offset'] is not None:
                result['next_request'] = dict(request, offset=selected['next_offset'],
                                             limit=request.get('limit', 20), expected_revision=state['revision'])
            return result
        if mode in {'upsert', 'assess'}:
            kind = request.get('kind') if mode == 'upsert' else 'assessments'
            if kind not in {'evidence', 'candidates', 'assessments'} or mode == 'upsert' and kind == 'assessments':
                raise ValueError('Upsert supports candidates/evidence; use assess for assessments.')
            update_mode = request.get('update_mode', 'replace')
            if update_mode not in {'replace', 'merge'} or update_mode == 'merge' and kind != 'candidates':
                raise ValueError('update_mode=merge is supported only for candidate updates.')
            records = request.get('records')
            if not isinstance(records, list) or not 1 <= len(records) <= MAX_RECORDS:
                raise ValueError('Provide 1–2000 research records.')
            seen, source_cache = set(), {}
            if kind == 'assessments':
                changes = _assessment_batch(state, records, current.isoformat(), progress)
                if changes['unchanged_decisions'] == len(records) and not changes['retired_duplicates']:
                    return dict(_receipt(state), **changes, reused=True, projection='unchanged')
            for record in records if kind != 'assessments' else ():
                progress()
                if not isinstance(record, dict) or record.get('id') in seen:
                    raise ValueError('Duplicate or invalid research record.')
                seen.add(_id(record.get('id')))
                if kind == 'evidence':
                    value, dependencies = _evidence(record, memory, data_root), []
                elif kind == 'candidates':
                    previous = _latest(state, kind, record['id'])
                    incoming = deepcopy(record)
                    if update_mode == 'merge' and previous is not None:
                        incoming.setdefault('title', previous['payload']['title'])
                    value = _candidate(incoming)
                    from .research_provenance import preserve_candidate_provenance, merge_candidate_update
                    value = preserve_candidate_provenance(state, value, previous['payload'] if previous else None,
                                                          source_cache=source_cache)
                    if update_mode == 'merge':
                        value = merge_candidate_update(previous['payload'] if previous else None, value)
                    dependencies = _candidate_dependencies(value, state)
                    if update_mode == 'merge' and previous is not None:
                        # A partial progress update does not reaffirm old price,
                        # rules or cost claims against a newly fetched source.
                        retained = set()
                        old = previous['payload']
                        if 'price' not in record and old.get('price'):
                            retained.add(('evidence', old['price']['evidence_id']))
                        if 'rules' not in record:
                            retained.update(('evidence', item) for item in old.get('rules', {}).get('evidence_ids', []))
                        if 'cost_id' not in record and old.get('cost_id'):
                            retained.add(('analyses', old['cost_id']))
                        old_pins = [deepcopy(pin) for pin in previous['dependencies'] if (pin['kind'], pin['id']) in retained]
                        dependencies = [pin for pin in dependencies if (pin['kind'], pin['id']) not in retained] + old_pins
                _append(state, kind, value, dependencies, current.isoformat())
            if kind == 'evidence':
                from .research_provenance import refresh_evidence_bindings
                source_refresh = refresh_evidence_bindings(state, seen, current.isoformat(), check=progress)
        if mode == 'rank':
            value, dependencies = _calculate(state, _policy(request.get('policy')), current, memory, data_root)
            value['id'] = _id(request.get('id'))
            _append(state, 'rankings', value, dependencies, current.isoformat())
        if mode in BUILDERS:
            from .research_analytics import build
            kind = BUILDERS[mode][2]
            if kind in {'forecasts', 'resolutions'} and _latest(state, kind, request['id']) is not None:
                raise ValueError('Frozen forecasts and resolutions are immutable; use a new ID.')
            value, dependencies, kind = build(state, request, now=current, check=progress)
            if kind == 'analyses':
                value['request'] = deepcopy(request)
                value.setdefault('as_of', current.isoformat())
            saved_analytics = _append(state, kind, value, dependencies, current.isoformat())
        if mode == 'verify' and request.get('kind') == 'analyses':
            from .research_analytics import verify_analysis
            row = _require_output(state, 'analyses', request.get('id'))
            return verify_analysis(state, row, now=current, check=progress, memory=memory, data_root=data_root)
        if mode == 'verify' and request.get('kind', 'rankings') != 'rankings':
            raise ValueError('Verification supports rankings or analyses.')
        if mode in {'verify', 'publish'}:
            ranking = _require_output(state, 'rankings', request.get('id'))
            saved = ranking['payload']
            snapshot = _ranking_snapshot(state, ranking)
            recomputed, _ = _calculate(snapshot, saved['policy'], _timestamp(saved['as_of']), memory, data_root, check_library=False)
            stale = _freshness(state, ranking, current, memory=memory, data_root=data_root)
            current_result, dependencies = _calculate(state, saved['policy'], current, memory, data_root)
            # Arithmetic reproducibility is independent of today's availability
            # or freshness. Current-input checks below handle those separately.
            included = {row['candidate_id'] for row in saved['rows']}
            recomputed_rows = [row for row in recomputed['rows'] if row['candidate_id'] in included]
            for number, row in enumerate(recomputed_rows, 1):
                row['rank'] = number
            same = recomputed_rows == saved['rows']
            if 'budget_check' in saved:
                same = same and recomputed.get('budget_check') == saved['budget_check']
            if dependencies != ranking['dependencies']:
                stale.append('changed_candidate_or_assessment_set')
            if current_result['rows'] != saved['rows'] or current_result['skipped'] != saved['skipped']:
                stale.append('freshness_or_inputs_changed')
            if 'budget_check' in saved and current_result.get('budget_check') != saved['budget_check']:
                stale.append('budget_check_changed')
            verification = {'task_id': task_id, 'ranking_id': saved['id'], 'ranking_revision': ranking['revision'],
                            'ranking_sha256': ranking['sha256'], 'arithmetic_reproducible': same,
                            'inputs_current': not stale, 'stale_reasons': sorted(set(stale)),
                            'coverage': saved['coverage'], 'forecast_verified': False,
                            'meaning': 'Checks saved dependencies, freshness and arithmetic; does not validate forecast accuracy.'}
            if 'budget_check' in saved:
                verification['budget_check'] = deepcopy(saved['budget_check'])
            if mode == 'verify':
                from .research_progress import ranking_gaps
                verification['saved_exclusion_counts'] = ranking_gaps(saved)
                return verification
            if stale or not same:
                raise ValueError('Ranking is stale or not reproducible; refresh its inputs and rank again before publication.')
            return _publish(root, state, ranking, verification, budget=budget, check=checked)
        state['revision'] += 1
        state['updated_at'] = current.isoformat()
        _save(path, state, budget=budget, check=checked)
        result = _receipt(state)
        if mode == 'assess':
            result.update(changes)
        if mode == 'upsert' and kind == 'evidence':
            result.update(source_refresh)
        if mode in BUILDERS:
            if kind == 'analyses':
                from .research_analytics import result_page
                result = result_page(state, saved_analytics, offset=request.get('offset', 0),
                                     limit=request.get('limit', 20), just_saved=True)
            else:
                result.update(saved=True, record_kind=kind, record_id=value['id'], record_revision=saved_analytics['revision'],
                              read_request={'mode': 'read', 'task_id': task_id, 'kind': kind, 'id': value['id']})
        if mode == 'rank':
            from .research_progress import ranking_gaps
            result.update(_page(value['rows'], request.get('offset', 0), request.get('limit', 20)))
            result.update({'ranking_id': value['id'], 'coverage': value['coverage'], 'saved_exclusion_counts': ranking_gaps(value),
                           'skipped': _page(value['skipped'], request.get('offset', 0), request.get('limit', 20)), 'policy': value['policy']})
            if 'budget_check' in value:
                result['budget_check'] = deepcopy(value['budget_check'])
    result.update(_project(memory, state, path))
    return result


def _publish(root, state, ranking, verification, *, budget, check):
    value = ranking['payload']
    snapshot = _ranking_snapshot(state, ranking)
    folder = _clean(root / state['task']['id'] / 'artifacts', directory=True)
    stem = value['id'] + '-r' + str(ranking['revision']) + '-' + ranking['sha256'][:12]
    # Quoting alone does not stop spreadsheet formula evaluation.
    def safe_cell(value):
        text = str(value)
        return "'" + text if text.lstrip().startswith(('=', '+', '-', '@', '\t', '\r')) else text
    fields = ['rank', 'candidate_id', 'title', 'outcome', 'probability', 'probability_low', 'probability_high',
              'price', 'fee_per_contract', 'expected_value', 'conservative_value', 'edge', 'return_on_cost']
    quantity_aware = value['policy']['method'] == QUANTITY_METHOD
    if quantity_aware:
        fields += ['quantity', 'total_cost', 'unit_cost', 'expected_profit', 'conservative_profit',
                   'conservative_return_on_cost', 'break_even_probability', 'cost_id']
        if any('budget' in row for row in value['rows']):
            fields += ['budget', 'unspent_budget', 'payout_if_won', 'profit_if_won']
    stream = StringIO(newline='')
    writer = csv.DictWriter(stream, fields)
    writer.writeheader()
    for row in value['rows']:
        writer.writerow({key: safe_cell(row[key]) if key in {'candidate_id', 'title', 'outcome'} else row.get(key, '') for key in fields})
    sections = [{'type': 'paragraph', 'text': value['meaning']},
                {'type': 'paragraph', 'text': 'Coverage: ' + _json(value['coverage'])}]
    if 'budget_check' in value:
        sections.append({'type': 'paragraph', 'text': 'Budget check (ranked prefix): ' + _json(value['budget_check'])})
    for row in value['rows']:
        if quantity_aware:
            text = (f"{row['rank']}. {row['title']} | {row['outcome']} | quantity {row['quantity']} | "
                    f"simulated total cost USD {row['total_cost']} | expected profit USD {row['expected_profit']} | "
                    f"conservative profit USD {row['conservative_profit']} | expected return on cost {row['return_on_cost']} | "
                    f"conservative return on cost {row['conservative_return_on_cost']} | "
                    f"break-even probability {row['break_even_probability']}")
            if 'budget' in row:
                text += (f" | allocation cap USD {row['budget']} | unspent USD {row['unspent_budget']} | "
                         f"payout if won USD {row['payout_if_won']} | profit if won USD {row['profit_if_won']}")
        else:
            text = f"{row['rank']}. {row['title']} | {row['outcome']} | expected value {row['expected_value']} | conservative value {row['conservative_value']}"
        sections.append({'type': 'paragraph', 'text': text})
    sections.append({'type': 'paragraph', 'text': 'Skipped candidates: ' + _json(value['skipped'])})
    report = {'schema_version': 1, 'task': state['task'], 'ranking': ranking, 'verification': verification,
              'sources': {identifier: rows[-1] for identifier, rows in snapshot['records']['evidence'].items()},
              'assessments': {identifier: rows[-1] for identifier, rows in snapshot['records']['assessments'].items()},
              'candidates': {identifier: rows[-1] for identifier, rows in snapshot['records']['candidates'].items()},
              'document_spec': {'format': 'pdf', 'title': state['task']['title'], 'sections': sections}}
    if quantity_aware:
        report['analyses'] = {identifier: rows[-1] for identifier, rows in snapshot['records']['analyses'].items()}
    from .document_publications import _validate
    try:
        _validate(report['document_spec'], folder)
        report['document_spec_validated'] = True
    except ValueError as exc:
        # Preserve the complete audit rather than truncate unusually large
        # research to fit the document engine's different layout constraints.
        report.pop('document_spec')
        report['document_spec_validated'] = False
        report['document_spec_error'] = str(exc)
    outputs = [(folder / (stem + '.csv'), stream.getvalue().encode('utf-8-sig')),
               (folder / (stem + '.json'), _json(report).encode('utf8'))]
    reservation = budget.reserve(sum(len(data) for _, data in outputs)) if budget is not None else None
    added = 0
    try:
        receipts = []
        for path, data in outputs:
            check()
            path = _clean(path, directory=False)
            if path.exists():
                if path.read_bytes() != data:
                    raise ValueError('Published artifact differs; use a new ranking revision.')
            else:
                _atomic_bytes(path, data)
                added += len(data)
            receipts.append({'path': str(path), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
        return {'task_id': state['task']['id'], 'ranking_id': value['id'], 'artifacts': receipts,
                'verification': verification, 'report_format': 'JSON audit report',
                'document_spec_available': report['document_spec_validated'],
                **({'document_spec': dict(report['document_spec'], output='research/' + stem + '.pdf')}
                   if report['document_spec_validated'] else {})}
    finally:
        if reservation is not None:
            budget.commit(reservation, added)
