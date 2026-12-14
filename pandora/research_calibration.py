"""Frozen binary forecasts and descriptive calibration; no inference or trading.

Times and references prevent accidental hindsight within the saved ledger. They
cannot prove that an author did not already know an outcome or that a source is
true. Declared event identities deduplicate samples, not establish independence.
"""
from decimal import Decimal, localcontext


def request_variants():
    ident = {'type': 'string', 'pattern': r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'}
    time = {'type': 'string', 'description': 'ISO 8601 timestamp with timezone.'}
    revision = {'type': 'integer', 'minimum': 1}
    def variant(mode, required, **fields):
        return {'type': 'object', 'additionalProperties': False,
                'required': ['mode', 'task_id', 'id', 'expected_revision', *required],
                'properties': {'mode': {'const': mode}, 'task_id': ident, 'id': ident,
                               'expected_revision': {'type': 'integer', 'minimum': 0}, **fields}}
    return [
        variant('forecast', ['assessment_id', 'assessment_revision', 'event_key', 'resolution_not_before'],
                assessment_id=ident, assessment_revision=revision,
                event_key=dict(ident, description='Stable identity of one binary question, reused across forecast revisions; not a broader event containing different questions.'),
                resolution_not_before=dict(time, description='Earliest expected resolution time, strictly after host recording time.')),
        variant('resolve', ['forecast_id', 'outcome', 'evidence_id', 'resolved_at'],
                forecast_id=ident, outcome={'enum': ['yes', 'no', 'void', 'unknown']},
                evidence_id=ident, resolved_at=time, supersedes=ident),
        variant('calibration', ['selection'], selection={'enum': ['earliest', 'latest']},
                event_keys={'type': 'array', 'uniqueItems': True, 'maxItems': 2000, 'items': ident},
                bins={'type': 'integer', 'minimum': 2, 'maximum': 20, 'default': 5}),
    ]


def _validate(request, mode):
    from jsonschema import Draft202012Validator
    schema = next(row for row in request_variants() if row['properties']['mode']['const'] == mode)
    error = next(Draft202012Validator(schema).iter_errors(request), None)
    if error is not None:
        raise ValueError('Research ' + mode + ': ' + error.message)


def _clock(now):
    from .research_workspace import _timestamp
    return _timestamp(now if isinstance(now, str) else now.isoformat())


def _row(state, kind, identifier, revision=None):
    rows = state.get('records', {}).get(kind, {}).get(identifier, [])
    number = len(rows) if revision is None else revision
    if type(number) is not int or not 1 <= number <= len(rows):
        raise ValueError('Missing ' + kind + ' record revision: ' + identifier)
    return rows[number - 1]


def _pin(kind, identifier, row, *, historical=True):
    return {'kind': kind, 'id': identifier, 'revision': row['revision'], 'sha256': row['sha256'],
            **({'scope': 'historical'} if historical else {})}


def _intact(state, pin):
    from .research_workspace import _hash
    try:
        row = _row(state, pin['kind'], pin['id'], pin['revision'])
        digest = _hash({'payload': row['payload'], 'dependencies': row['dependencies']})
        return row['sha256'] == pin['sha256'] == digest
    except (ValueError, KeyError, TypeError):
        return False


def _question(candidate):
    from .research_workspace import _forecast_context, _hash
    content = _forecast_context(candidate)
    # Repeated candidate IDs for the exact same declared question may share a
    # sample; different question/rules text under one event key is ambiguous.
    content.pop('id', None)
    return _hash(content)


def _fresh_question(state, forecast):
    try:
        return _question(_row(state, 'candidates', forecast['candidate_id'])['payload']) == forecast['question_sha256']
    except (ValueError, KeyError):
        return False


def _rules_current(state, forecast):
    """Rule-source revisions are distinct from ordinary forecast evidence."""
    pins = forecast.get('rule_evidence_pins', [])
    if not pins:
        return False
    for pin in pins:
        if not _intact(state, pin):
            return False
        try:
            current = _row(state, 'evidence', pin['id'])
        except ValueError:
            return False
        if current['revision'] != pin['revision'] or current['sha256'] != pin['sha256']:
            return False
    return True


def _unique(state, kind, identifier):
    if identifier in state.get('records', {}).get(kind, {}):
        raise ValueError(kind.capitalize() + ' IDs are immutable; use a new ID and retain the original record.')


def build_forecast(state, request, *, now, check=None):
    """Freeze one saved assessment, never accept a supplied recording time."""
    from .research_workspace import _decimal, _ds, _freshness, _timestamp
    _validate(request, 'forecast')
    current = _clock(now)
    if check: check()
    _unique(state, 'forecasts', request['id'])
    cutoff = _timestamp(request['resolution_not_before'])
    if cutoff <= current:
        raise ValueError('Forecast resolution_not_before must be in the future; no retrospective freeze.')
    assessment = _row(state, 'assessments', request['assessment_id'], request['assessment_revision'])
    value = assessment['payload']
    if value.get('status', 'assessed') != 'assessed' or value.get('probability_convention', 'yes') != 'yes':
        raise ValueError('Freeze requires an assessed YES probability.')
    if _timestamp(assessment['created_at']) > current:
        raise ValueError('Assessment cannot be recorded in the future.')
    reasons = _freshness(state, assessment, current, check_library=False)
    if reasons:
        raise ValueError('Assessment dependencies need review before freezing: ' + ', '.join(reasons[:4]))
    candidate = _row(state, 'candidates', value['candidate_id'])
    if not candidate['payload'].get('rules', {}).get('evidence_ids'):
        raise ValueError('Forecast needs a sourced outcome definition in candidate rules.')
    question_hash = _question(candidate['payload'])
    for versions in state.get('records', {}).get('forecasts', {}).values():
        if check: check()
        prior = versions[-1]['payload']
        if prior['candidate_id'] == value['candidate_id'] and prior['event_key'] != request['event_key']:
            raise ValueError('A candidate must retain its existing event_key for deduplication.')
        if prior['event_key'] == request['event_key'] and prior['question_sha256'] != question_hash:
            raise ValueError('An event_key cannot combine different questions or resolution rules.')
    # Existing known resolution prevents registering another ostensibly new
    # prospective prediction for an already resolved event.
    for versions in state.get('records', {}).get('resolutions', {}).values():
        if check: check()
        prior = versions[-1]['payload']
        if prior.get('event_key') == request['event_key'] and prior.get('outcome') in {'yes', 'no', 'void'}:
            raise ValueError('The event already has a recorded outcome; no new prospective forecast.')
    probabilities = {key: _decimal(value.get(key), key, probability=True)
                     for key in ('probability', 'probability_low', 'probability_high')}
    if not probabilities['probability_low'] <= probabilities['probability'] <= probabilities['probability_high']:
        raise ValueError('Frozen probability must lie within its supplied range.')
    dependencies = [_pin('assessments', request['assessment_id'], assessment),
                    _pin('candidates', value['candidate_id'], candidate)]
    for pin in assessment['dependencies']:
        source = _row(state, pin['kind'], pin['id'], pin['revision'])
        dependencies.append(_pin(pin['kind'], pin['id'], source))
    dependencies = list({(p['kind'], p['id'], p['revision']): p for p in dependencies}.values())
    rule_pins = [_pin('evidence', identifier, _row(state, 'evidence', identifier))
                 for identifier in candidate['payload']['rules']['evidence_ids']]
    payload = {'id': request['id'], 'title': 'Forecast: ' + candidate['payload']['title'],
               'event_key': request['event_key'], 'candidate_id': value['candidate_id'],
               'assessment_id': request['assessment_id'], 'assessment_revision': assessment['revision'],
               'question_sha256': question_hash, 'probability_convention': 'yes',
               'rule_evidence_pins': rule_pins,
               **{key: _ds(number) for key, number in probabilities.items()},
               'recorded_at': current.isoformat(), 'resolution_not_before': cutoff.isoformat(),
               'status': 'frozen', 'prospective_time_check': True,
               'knowledge_before_outcome_verified': False}
    return payload, dependencies


def build_resolution(state, request, *, now, check=None):
    """Record a sourced declared outcome; corrections explicitly supersede."""
    from .research_workspace import _timestamp
    _validate(request, 'resolve')
    current = _clock(now)
    if check: check()
    _unique(state, 'resolutions', request['id'])
    forecast = _row(state, 'forecasts', request['forecast_id'])
    value = forecast['payload']
    if not _fresh_question(state, value):
        raise ValueError('The forecast question/rules changed; do not score it against a different event.')
    if not _rules_current(state, value):
        raise ValueError('The referenced resolution-rule evidence changed; review the frozen outcome definition before scoring.')
    if not all(_intact(state, pin) for pin in forecast['dependencies']):
        raise ValueError('Frozen forecast dependencies are unavailable or changed.')
    resolved = _timestamp(request['resolved_at'])
    if not _timestamp(value['recorded_at']) < resolved <= current:
        raise ValueError('Resolution must follow forecast recording and cannot be in the future.')
    if request['outcome'] in {'yes', 'no'} and resolved < _timestamp(value['resolution_not_before']):
        raise ValueError('Resolution predates the declared forecast cutoff; prospective scoring is not valid.')
    evidence = _row(state, 'evidence', request['evidence_id'])
    observed = _timestamp(evidence['payload']['observed_at'])
    if not resolved <= observed <= current or _timestamp(evidence['created_at']) > current:
        raise ValueError('Outcome evidence must be observed at/after resolution and by the host recording time.')
    prior = [row[-1]['payload'] for row in state.get('records', {}).get('resolutions', {}).values()
             if row[-1]['payload']['forecast_id'] == request['forecast_id']]
    superseded = {row.get('supersedes') for row in prior}
    heads = [row for row in prior if row['id'] not in superseded]
    dependencies = [_pin('forecasts', request['forecast_id'], forecast),
                    _pin('evidence', request['evidence_id'], evidence)]
    if heads:
        if len(heads) != 1 or request.get('supersedes') != heads[0]['id']:
            raise ValueError('A new resolution must explicitly supersede the current resolution ID.')
        previous = _row(state, 'resolutions', request['supersedes'])
        dependencies.append(_pin('resolutions', request['supersedes'], previous))
    elif 'supersedes' in request:
        raise ValueError('supersedes must identify this forecast\'s current resolution.')
    payload = {'id': request['id'], 'title': 'Outcome: ' + value['event_key'],
               'forecast_id': request['forecast_id'], 'event_key': value['event_key'],
               'question_sha256': value['question_sha256'], 'outcome': request['outcome'],
               'resolved_at': resolved.isoformat(), 'recorded_at': current.isoformat(),
               'evidence_id': request['evidence_id'], 'evidence_revision': evidence['revision'],
               'outcome_truth_verified': False}
    if 'supersedes' in request: payload['supersedes'] = request['supersedes']
    return payload, dependencies


def build_calibration(state, request, *, now, check=None):
    """Score one prospective prediction per declared event, without reforecasting."""
    from .research_workspace import _decimal, _ds, _timestamp, _pin as state_pin
    _validate(request, 'calibration')
    current = _clock(now)
    bins = request.get('bins', 5)
    requested = set(request.get('event_keys', [])) if 'event_keys' in request else None
    groups, dependencies, excluded, scored = {}, [], {}, []
    def exclude(reason): excluded[reason] = excluded.get(reason, 0) + 1
    for identifier, versions in sorted(state.get('records', {}).get('forecasts', {}).items()):
        if check: check()
        row = versions[-1]; value = row['payload']
        if requested is not None and value['event_key'] not in requested: continue
        dependencies.append(_pin('forecasts', identifier, row))
        dependencies.append(state_pin(state, 'candidates', value['candidate_id'], scope='forecast'))
        for rule_pin in value.get('rule_evidence_pins', []):
            try:
                current_rule = _row(state, 'evidence', rule_pin['id'])
            except ValueError:
                continue
            dependencies.append(_pin('evidence', rule_pin['id'], current_rule, historical=False))
        if not all(_intact(state, pin) for pin in row['dependencies']):
            exclude('missing_or_changed_snapshot'); continue
        if not _fresh_question(state, value):
            exclude('changed_question'); continue
        if not _rules_current(state, value):
            exclude('changed_resolution_rules'); continue
        if _timestamp(value['recorded_at']) > current:
            exclude('future_forecast'); continue
        groups.setdefault(value['event_key'], []).append(value)
    resolutions = {}
    for identifier, versions in sorted(state.get('records', {}).get('resolutions', {}).items()):
        if check: check()
        row = versions[-1]; value = row['payload']
        if value['event_key'] not in groups: continue
        dependencies.append(_pin('resolutions', identifier, row))
        resolutions.setdefault(value['event_key'], []).append((row, value))
    for event, forecasts in sorted(groups.items()):
        if check: check()
        rows = resolutions.get(event, [])
        superseded = {value.get('supersedes') for _, value in rows}
        active = [(row, value) for row, value in rows if value['id'] not in superseded]
        if not active:
            exclude('pending_event'); continue
        valid = []
        for row, value in active:
            if not all(_intact(state, pin) for pin in row['dependencies']):
                exclude('missing_or_changed_resolution'); continue
            # Changed source content requires an explicit corrected resolution,
            # even though the original evidence revision remains auditable.
            latest_evidence = _row(state, 'evidence', value['evidence_id'])
            dependencies.append(_pin('evidence', value['evidence_id'], latest_evidence, historical=False))
            if latest_evidence['revision'] != value['evidence_revision']:
                exclude('changed_outcome_evidence'); continue
            if _timestamp(value['recorded_at']) > current or _timestamp(value['resolved_at']) > current:
                exclude('future_resolution'); continue
            if value['outcome'] == 'unknown':
                exclude('unknown_outcome'); continue
            valid.append(value)
        if not valid: continue
        if len({value['outcome'] for value in valid}) != 1:
            exclude('conflicting_outcomes'); continue
        outcome = valid[0]['outcome']
        if outcome == 'void':
            exclude('void_event'); continue
        resolved_at = min(_timestamp(value['resolved_at']) for value in valid)
        eligible = [value for value in forecasts
                    if _timestamp(value['recorded_at']) < resolved_at
                    and _timestamp(value['resolution_not_before']) <= resolved_at
                    and value['question_sha256'] == valid[0]['question_sha256']]
        excluded['nonprospective_forecasts'] = excluded.get('nonprospective_forecasts', 0) + len(forecasts) - len(eligible)
        if not eligible: continue
        eligible.sort(key=lambda value: (value['recorded_at'], value['id']))
        chosen = eligible[0] if request['selection'] == 'earliest' else eligible[-1]
        excluded['duplicate_event_forecasts'] = excluded.get('duplicate_event_forecasts', 0) + len(eligible) - 1
        p = _decimal(chosen['probability'], 'Frozen probability', probability=True)
        y = Decimal(1 if outcome == 'yes' else 0)
        with localcontext() as context:
            context.prec = 80
            loss_probability = p if y else 1 - p
            infinite = loss_probability == 0
            scored.append({'event_key': event, 'forecast_id': chosen['id'],
                           'probability': _ds(p), 'outcome': outcome, 'brier': _ds((p-y)**2),
                           'log_loss': None if infinite else _ds(Decimal(0) if loss_probability == 1 else -loss_probability.ln()),
                           'log_loss_infinite': infinite})
    buckets = [{'lower': _ds(Decimal(i)/bins), 'upper': _ds(Decimal(i+1)/bins),
                'upper_inclusive': i == bins-1, 'count': 0, 'mean_probability': None,
                'observed_yes_rate': None} for i in range(bins)]
    with localcontext() as context:
        context.prec = 80
        count = len(scored)
        for index, bucket in enumerate(buckets):
            selected = [row for row in scored if min(bins-1, int(Decimal(row['probability'])*bins)) == index]
            bucket['count'] = len(selected)
            if selected:
                bucket['mean_probability'] = _ds(sum(Decimal(row['probability']) for row in selected)/len(selected))
                bucket['observed_yes_rate'] = _ds(Decimal(sum(row['outcome'] == 'yes' for row in selected))/len(selected))
        brier = sum(Decimal(row['brier']) for row in scored)/count if count else None
        infinite = any(row['log_loss_infinite'] for row in scored)
        summary = {'scored_events': count, 'mean_brier': _ds(brier) if count else None,
                   'mean_probability': _ds(sum(Decimal(row['probability']) for row in scored)/count) if count else None,
                   'observed_yes_rate': _ds(Decimal(sum(row['outcome'] == 'yes' for row in scored))/count) if count else None,
                   'baseline_probability': '0.5', 'baseline_brier': '0.25' if count else None,
                   'brier_skill_vs_half': _ds(1-brier/Decimal('.25')) if count else None,
                   'mean_log_loss': _ds(sum(Decimal(row['log_loss']) for row in scored)/count) if count and not infinite else None,
                   'log_loss_infinite': infinite, 'excluded': {k: v for k,v in sorted(excluded.items()) if v},
                   'distinct_declared_events': len(groups),
                   'missing_event_keys': sorted(requested - groups.keys()) if requested is not None else []}
    payload = {'id': request['id'], 'title': 'Forecast calibration', 'analysis_type': 'calibration',
               'method': 'binary_calibration_v1', 'as_of': current.isoformat(), 'selection': request['selection'],
               'summary': summary, 'bins': buckets, 'rows': scored,
               'limitations': ['Outcome truth and prior author knowledge are not independently verified.',
                              'Event keys are author-declared; distinct keys do not establish independence.',
                              'Small or selected samples do not establish forecasting skill.',
                              'Supplied probability ranges are not calibrated confidence intervals; interval coverage is not computed.',
                              'Historical scores do not change forecasts or guarantee future accuracy.']}
    return payload, list({(p['kind'], p['id'], p['revision'], p.get('scope')): p for p in dependencies}.values())
