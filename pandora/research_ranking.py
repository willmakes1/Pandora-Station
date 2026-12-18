"""Binary value ranking using saved quantity-aware purchase simulations."""
from decimal import Decimal, localcontext


def _budget_check(rows, budget):
    """Audit the ranked prefix, without selecting trades or changing ranks."""
    from .research_workspace import _ds
    selected = rows[:budget['max_positions']]
    with localcontext() as context:
        # Preserve tiny cost fractions from high-precision budget simulations.
        context.prec = 400
        total_budget = Decimal(str(budget['total']))
        total_cost = sum((Decimal(row['total_cost']) for row in selected), Decimal(0))
        per_candidate = Decimal(str(budget['per_candidate'])) if 'per_candidate' in budget else None
        exceeded = [row['candidate_id'] for row in selected
                    if per_candidate is not None and Decimal(row['total_cost']) > per_candidate]
        return {'currency': 'USD', 'total_budget': _ds(total_budget), 'total_cost': _ds(total_cost),
                'unspent_budget': _ds(max(Decimal(0), total_budget-total_cost)),
                'over_budget_by': _ds(max(Decimal(0), total_cost-total_budget)),
                'within_budget': total_cost <= total_budget and not exceeded,
                'selected_candidate_ids': [row['candidate_id'] for row in selected],
                'selected_count': len(selected), 'max_positions': budget['max_positions'],
                'per_candidate': _ds(per_candidate) if per_candidate is not None else None,
                'per_candidate_exceeded': exceeded, 'actual_execution': False,
                'meaning': 'Checks the first max_positions ranked costs only; no reallocation, '
                           'profit threshold, order placement or portfolio risk optimization.'}


def calculate_quantity_ranking(state, policy, now, memory, data_root, *, check_library=True):
    from .research_workspace import _latest, _pin, _freshness, _timestamp, _hash, _ds
    from .research_costs import candidate_cost_context
    rows, skipped, dependencies, assessments = [], [], [], {}
    for identifier in sorted(state['records']['assessments']):
        row = _latest(state, 'assessments', identifier)
        if row['payload']['status'] != 'superseded':
            assessments.setdefault(row['payload']['candidate_id'], []).append(row)
        dependencies.append(_pin(state, 'assessments', identifier))
    for identifier in sorted(state['records']['candidates']):
        row = _latest(state, 'candidates', identifier)
        candidate = row['payload']
        dependencies.append(_pin(state, 'candidates', identifier))
        reasons = _freshness(state, row, now, memory=memory, data_root=data_root,
                             max_age=policy['max_evidence_age_seconds'], check_library=check_library)
        if candidate.get('contract_type') != 'binary' or candidate.get('outcome') not in {'yes', 'no'}:
            reasons.append('unsupported_contract_or_outcome')
        if candidate.get('eligibility') != 'eligible':
            reasons.append('eligibility_not_established')
        rules = candidate.get('rules', {}).get('evidence_ids', [])
        if not rules or any(_latest(state, 'evidence', ref) is None for ref in rules):
            reasons.append('missing_resolution_rules')
        cost = _latest(state, 'analyses', candidate.get('cost_id', ''))
        if cost is None:
            reasons.append('missing_quantity_cost')
        else:
            dependencies.append(_pin(state, 'analyses', cost['payload']['id']))
            value = cost['payload']
            if (value.get('analysis_type') != 'cost' or value.get('candidate_id') != identifier
                    or value.get('candidate_context_sha256') != _hash(candidate_cost_context(candidate))):
                reasons.append('cost_candidate_mismatch')
            elif not value.get('full_fill') or value.get('unit_cost') is None:
                reasons.append('insufficient_priced_quantity')
            else:
                age = (now - _timestamp(value['observed_at'])).total_seconds()
                if age < 0 or age > policy['max_price_age_seconds']:
                    reasons.append('stale_or_future_cost')
                reasons.extend(_freshness(state, cost, now, memory=memory, data_root=data_root,
                                         max_age=policy['max_evidence_age_seconds'], check_library=check_library))
        choices = assessments.get(identifier, [])
        if len(choices) != 1:
            reasons.append('missing_assessment' if not choices else 'ambiguous_assessments')
        else:
            assessment = choices[0]['payload']
            if assessment['status'] != 'assessed':
                reasons.append('assessment_skipped')
            reasons.extend(_freshness(state, choices[0], now, memory=memory, data_root=data_root,
                                     max_age=policy['max_evidence_age_seconds'], check_library=check_library))
        if reasons:
            skipped.append({'candidate_id': identifier, 'title': candidate['title'], 'reasons': sorted(set(reasons))})
            continue
        with localcontext() as context:
            context.prec = 400 if 'budget' in value else 80
            p, low, high = (Decimal(assessment[k]) for k in ('probability', 'probability_low', 'probability_high'))
            if candidate['outcome'] == 'no':
                p, low, high = 1-p, 1-high, 1-low
            quantity, total = Decimal(value['quantity']), Decimal(value['total_cost'])
            if total == 0 and 'return_on_cost' in policy['metric']:
                skipped.append({'candidate_id': identifier, 'title': candidate['title'], 'reasons': ['zero_cost_return_undefined']})
                continue
            unit = total / quantity
            expected, conservative = quantity*p-total, quantity*low-total
            rows.append({'candidate_id': identifier, 'title': candidate['title'], 'assessment_id': assessment['id'],
                         'outcome': candidate['outcome'], 'probability': _ds(p), 'probability_low': _ds(low),
                         'probability_high': _ds(high), 'probability_basis': 'selected_outcome',
                         'yes_probability': assessment['probability'], 'yes_probability_low': assessment['probability_low'],
                         'yes_probability_high': assessment['probability_high'], 'quantity': _ds(quantity),
                         'total_cost': _ds(total), 'unit_cost': _ds(unit), 'cost_id': value['id'],
                         'expected_profit': _ds(expected), 'conservative_profit': _ds(conservative),
                         'expected_value': _ds(p-unit), 'conservative_value': _ds(low-unit),
                         'optimistic_value': _ds(high-unit), 'price': value['vwap'],
                         'fee_per_contract': _ds(Decimal(value['fees'])/quantity),
                         'fee_assumptions': value['fee_policy']['assumptions'],
                         'edge': _ds(p-Decimal(value['vwap'])), 'break_even_probability': _ds(unit),
                         'return_on_cost': _ds(expected/total) if total else None,
                         'conservative_return_on_cost': _ds(conservative/total) if total else None,
                         'evidence_ids': list(dict.fromkeys([*assessment['evidence_ids'], *value['evidence_ids']])),
                         'actual_execution': False})
            if 'budget' in value:
                # Preserve historical quantity-only ranking rows for replay.
                rows[-1].update(budget=value['budget'], unspent_budget=value['unspent_budget'],
                                payout_if_won=_ds(quantity), profit_if_won=_ds(quantity-total))
    rows.sort(key=lambda row: (-Decimal(row[policy['metric']]), row['candidate_id']))
    for rank, row in enumerate(rows, 1):
        row['rank'] = rank
    count, expected_count = len(state['records']['candidates']), state['task'].get('expected_count')
    result = {'rows': rows, 'skipped': skipped, 'policy': policy, 'as_of': now.isoformat(),
            'coverage': {'candidate_count': count, 'expected_count': expected_count,
                         'requested_count_met': count >= expected_count if expected_count is not None else None,
                         'population_coverage_verified': False, 'assessment_count': len(state['records']['assessments']),
                         'ranked_count': len(rows), 'skipped_count': len(skipped), 'all_candidates_ranked': count > 0 and not skipped},
            'meaning': 'Unit binary payouts and saved simulated quantity costs; forecasts and fills are unverified. '
                       'Profit compares supplied quantities; return compares cost-normalized value. No portfolio optimization.'}
    if 'budget' in policy:
        result['budget_check'] = _budget_check(rows, policy['budget'])
    return result, dependencies
