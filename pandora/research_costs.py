"""Quantity-aware, source-pinned purchase estimates; never orders or forecasts.

The generic normalized book format is bids/offers with price and quantity.
Prices are USD amounts or decimals under an explicit book currency of USD.
The caller declares which binary outcome the book represents. Fees are a cited,
explicit calculation assumption, not a venue schedule inferred from a number.
"""
from copy import deepcopy
from bisect import bisect_left
from decimal import Decimal, ROUND_CEILING, ROUND_HALF_EVEN, ROUND_UP, localcontext
import json
import re


def request_variants():
    ident = {'type': 'string', 'pattern': r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'}
    number = {'anyOf': [{'type': 'string', 'pattern': r'^[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?$'},
                        {'type': 'number', 'minimum': 0}]}
    def obj(required, **props):
        return {'type': 'object', 'required': list(required), 'properties': props, 'additionalProperties': False}
    schema = obj(('mode', 'task_id', 'id', 'candidate_id', 'expected_revision', 'source',
                 'book_outcome', 'fees', 'max_age_seconds'),
        mode={'const': 'cost'}, task_id=ident, id=ident, candidate_id=ident,
        expected_revision={'type': 'integer', 'minimum': 0},
        source=obj(('evidence_id',), evidence_id=ident,
                   pointer={'type': 'string', 'description': 'JSON pointer into saved evidence content; defaults to /book for a captured snapshot, otherwise its root.'}),
        quantity=dict(number, description='Number of contracts/shares to purchase; not dollars invested or a profit target. Use either quantity or budget.'),
        budget=dict(number, description='Maximum all-in USD purchase spend including declared upfront fees. Requires explicit quantity_step; not a profit target.'),
        book_outcome={'enum': ['yes', 'no']},
        fees=obj(('model', 'rate', 'evidence_id', 'assumptions', 'rounding'),
                 model={'enum': ['flat_per_contract', 'binary_price_curve']}, rate=number, evidence_id=ident,
                 assumptions={'type': 'string', 'minLength': 1},
                 rounding={'enum': ['none', 'order_half_even_cent', 'order_up_cent']}),
        max_age_seconds={'type': 'integer', 'minimum': 1, 'maximum': 315360000},
        minimum_quantity=dict(number, description='Known minimum order size in contracts; never inferred from a dollar budget.'),
        quantity_step=dict(number, description='Known positive allowed contract-size increment. Required for budget sizing; do not invent venue rules.'),
        price_tick=number)
    schema['oneOf'] = [{'required': ['quantity'], 'not': {'required': ['budget']}},
                       {'required': ['budget', 'quantity_step'], 'not': {'required': ['quantity']}}]
    return [schema]


def candidate_cost_context(candidate):
    """Stable cost identity; exclude quote/cost links so attaching a cost is safe."""
    metadata = candidate.get('metadata') or {}
    return {**{key: candidate.get(key) for key in ('id', 'contract_type', 'outcome')},
            'market_identity': {key: metadata[key] for key in ('provider', 'market_id', 'slug') if key in metadata}}


def _json_source(text):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError('Cost source contains duplicate JSON fields.')
            result[key] = value
        return result
    def invalid(value):
        raise ValueError('Cost source contains a non-finite number.')
    if not isinstance(text, str):
        raise ValueError('Cost source needs saved JSON content.')
    try:
        return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError('Cost source needs complete JSON content.') from exc


def _pointer(value, pointer):
    if not isinstance(pointer, str) or len(pointer) > 2048 or (pointer and not pointer.startswith('/')):
        raise ValueError('Cost source pointer must be an RFC 6901 JSON pointer.')
    for part in pointer.split('/')[1:]:
        if re.search(r'~(?![01])', part):
            raise ValueError('Invalid cost source pointer escape.')
        part = part.replace('~1', '/').replace('~0', '~')
        if isinstance(value, dict) and part in value:
            value = value[part]
        elif isinstance(value, list) and re.fullmatch(r'0|[1-9][0-9]*', part) and int(part) < len(value):
            value = value[int(part)]
        else:
            raise ValueError('Cost source pointer does not identify a saved book.')
    return value


def build_cost(state, request, *, now, check=None):
    """Return (analysis payload, evidence dependencies), without changing state."""
    from .research_workspace import _decimal, _ds, _hash, _id, _latest, _pin, _timestamp
    from jsonschema import Draft202012Validator
    error = next(Draft202012Validator(request_variants()[0]).iter_errors(request), None)
    if error is not None:
        raise ValueError('Invalid cost request at /' + '/'.join(map(str, error.path)) + ': ' + error.message)
    checked = check or (lambda: None)
    checked()
    now = _timestamp(now) if isinstance(now, str) else now
    if now is None or now.tzinfo is None:
        raise ValueError('Cost calculation clock must have a timezone.')
    if state['task']['id'] != request['task_id']:
        raise ValueError('Cost request belongs to a different research task.')
    if state['revision'] != request['expected_revision']:
        raise ValueError('Research revision changed; supply current expected_revision.')
    candidate_row = _latest(state, 'candidates', _id(request['candidate_id']))
    if candidate_row is None:
        raise ValueError('Cost requires a saved candidate.')
    candidate = candidate_row['payload']
    if candidate.get('contract_type') != 'binary' or candidate.get('outcome') not in ('yes', 'no'):
        raise ValueError('Cost requires an explicit binary candidate and selected YES/NO outcome.')
    source_id, fee_id = request['source']['evidence_id'], request['fees']['evidence_id']
    dependencies = [_pin(state, 'evidence', key) for key in dict.fromkeys((source_id, fee_id))]
    source = _latest(state, 'evidence', source_id)['payload']
    for key in dict.fromkeys((source_id, fee_id)):
        item = _latest(state, 'evidence', key)['payload']
        observed = _timestamp(item['observed_at'])
        if observed > now or item.get('valid_until') and now > _timestamp(item['valid_until']):
            raise ValueError('Cost evidence is future-dated or expired: ' + key)
    observed = _timestamp(source['observed_at'])
    if (now - observed).total_seconds() > request['max_age_seconds']:
        raise ValueError('Cost book observation is stale.')
    document = _json_source(source.get('content'))
    pointer = request['source'].get('pointer', '/book' if isinstance(document, dict) and 'book' in document else '')
    book = _pointer(document, pointer)
    if not isinstance(book, dict):
        raise ValueError('Cost source must select a normalized book object.')
    source_time = book.get('source_transact_time')
    if source_time:
        source_date = _timestamp(source_time)
        if source_date > now or (now - source_date).total_seconds() > request['max_age_seconds']:
            raise ValueError('Cost book source timestamp is stale or future-dated.')
        observed = min(observed, source_date)
    if book.get('state') not in (None, '', 'open', 'OPEN', 'MARKET_STATE_OPEN'):
        raise ValueError('Cost source market is not open.')
    identity_checked = False
    metadata = candidate.get('metadata') or {}
    for key in ('slug', 'market_id'):
        if metadata.get(key) is not None and book.get(key) is not None:
            if str(metadata[key]) != str(book[key]):
                raise ValueError('Cost book market identity differs from the candidate.')
            identity_checked = True
    if book.get('candidate_id') is not None:
        if book['candidate_id'] != candidate['id']:
            raise ValueError('Cost book candidate identity differs.')
        identity_checked = True
    budget = _decimal(request['budget'], 'Budget') if 'budget' in request else None
    quantity = _decimal(request['quantity'], 'Quantity') if 'quantity' in request else None
    if budget is not None and budget <= 0:
        raise ValueError('Budget must be positive.')
    if quantity is not None and quantity <= 0:
        raise ValueError('Quantity must be positive.')
    minimum = _decimal(request.get('minimum_quantity', '0'), 'Minimum quantity')
    step = _decimal(request['quantity_step'], 'Quantity step') if 'quantity_step' in request else None
    tick = _decimal(request['price_tick'], 'Price tick', probability=True) if 'price_tick' in request else None
    if quantity is not None and quantity < minimum or step is not None and step <= 0 or tick is not None and tick <= 0:
        raise ValueError('Quantity is below the minimum or a supplied increment is not positive.')
    if step is not None and quantity is not None:
        with localcontext() as ctx:
            ctx.prec = 100
            if quantity % step:
                raise ValueError('Quantity does not match the supplied quantity step.')
    levels = {}
    for side in ('bids', 'offers'):
        raw = book.get(side)
        if not isinstance(raw, list):
            raise ValueError('Cost source must contain bids and offers arrays.')
        parsed = []
        for level in raw:
            checked()
            if not isinstance(level, dict) or 'price' not in level or 'quantity' not in level:
                raise ValueError('Cost source level needs price and quantity.')
            amount = level['price']
            currency = amount.get('currency') if isinstance(amount, dict) else book.get('currency')
            if currency != 'USD':
                raise ValueError('Cost requires explicit USD prices and a unit USD binary payout.')
            price = _decimal(amount.get('value') if isinstance(amount, dict) else amount, 'Book price', probability=True)
            size = _decimal(level['quantity'], 'Book quantity')
            if size <= 0:
                raise ValueError('Cost book quantities must be positive.')
            if parsed and (price > parsed[-1][0] if side == 'bids' else price < parsed[-1][0]):
                raise ValueError('Cost book levels are not ordered best first.')
            if tick is not None:
                with localcontext() as ctx:
                    ctx.prec = 100
                    if price % tick:
                        raise ValueError('Cost book price violates the supplied tick size.')
            parsed.append((price, size))
        levels[side] = parsed
    if levels['bids'] and levels['offers'] and levels['bids'][0][0] > levels['offers'][0][0]:
        raise ValueError('Cost book is crossed; obtain a consistent snapshot.')
    rate = _decimal(request['fees']['rate'], 'Fee rate')
    same = candidate['outcome'] == request['book_outcome']
    source_side = 'offers' if same else 'bids'
    with localcontext() as ctx:
        ctx.prec = 100 if budget is None else 300
        selected = [(p if same else 1-p, q) for p, q in levels[source_side]]
        if tick is not None and any(p % tick for p, _ in selected):
            raise ValueError('Selected outcome prices violate the supplied tick size.')
        sizing = status = None
        if budget is not None:
            quantity, sizing, status = _budget_quantity(selected, budget, step, minimum,
                                                       rate, request['fees'], checked)
        remaining, notional, exact_fee, used = quantity, Decimal(0), Decimal(0), 0
        for price, size in selected:
            checked()
            take = min(remaining, size)
            if take <= 0:
                break
            notional += take * price
            exact_fee += rate * take * (price * (1-price) if request['fees']['model'] == 'binary_price_curve' else 1)
            remaining -= take
            used += 1
        rounding = request['fees']['rounding']
        fees = exact_fee if rounding == 'none' else exact_fee.quantize(
            Decimal('0.01'), rounding=ROUND_HALF_EVEN if rounding == 'order_half_even_cent' else ROUND_UP)
        filled = quantity - remaining
        total = notional + fees
        if budget is not None and total > budget:
            raise ArithmeticError('Budget sizing exceeded the declared all-in cap.')
        full_fill = quantity > 0 and remaining == 0
        vwap = notional / filled if filled else None
        unit_cost = total / filled if filled else None
        spread = levels['offers'][0][0] - levels['bids'][0][0] if levels['offers'] and levels['bids'] else None
        def unit_text(value):
            return _ds(value.quantize(Decimal('0.000000000000000001'), rounding=ROUND_HALF_EVEN)) if value is not None else None
        result = {
            'id': request['id'], 'title': 'Quantity cost: ' + candidate['title'],
            'analysis_type': 'cost', 'method': 'binary_book_cost_v1', 'candidate_id': candidate['id'],
            'candidate_context_sha256': _hash(candidate_cost_context(candidate)),
            'outcome': candidate['outcome'], 'book_outcome': request['book_outcome'], 'currency': 'USD', 'payout': '1',
            'quantity': _ds(quantity), 'filled_quantity': _ds(filled), 'unfilled_quantity': _ds(remaining),
            'full_fill': full_fill, 'status': status or ('costed' if full_fill else 'insufficient_depth'),
            'notional': _ds(notional), 'fees': _ds(fees), 'unrounded_fees': _ds(exact_fee),
            'total_cost': _ds(total), 'requested_total_cost': _ds(total) if full_fill else None,
            'unit_cost': unit_text(unit_cost), 'vwap': unit_text(vwap), 'unit_precision_places': 18,
            'spread': _ds(spread) if spread is not None else None,
            'price_impact_per_unit': unit_text(vwap-selected[0][0]) if vwap is not None else None,
            'available_quantity': _ds(sum((q for _, q in selected), Decimal(0))), 'levels_used': used,
            'source_depth_truncated': bool(book.get(source_side + '_omitted', 0)),
            'observed_at': observed.isoformat(), 'as_of': now.isoformat(),
            'max_age_seconds': request['max_age_seconds'], 'source': {**request['source'], 'pointer': pointer},
            'fee_policy': deepcopy(request['fees']), 'evidence_ids': list(dict.fromkeys((source_id, fee_id))),
            'identity_checked': identity_checked, 'mapping_basis': 'caller_declared_book_outcome',
            'actual_execution': False,
            'meaning': 'Purchase simulation from a saved book and supplied fee assumptions, not a fill, fee certification or forecast. '
                       'Costs describe filled_quantity; insufficient depth cannot price the whole request. '
                       'Actual order-level fees may differ when fills or fee rules differ. Spread/price impact are already in purchase prices. '
                       'Per-unit display values are rounded to 18 places; total costs retain calculation precision.',
        }
        if budget is not None:
            result.update(budget=_ds(budget), unspent_budget=_ds(budget-total), sizing=sizing)
            result['meaning'] += (' Quantity counts contracts; payout is USD1 per winning contract, not the investment or a profit target. '
                'Budget caps purchase cost plus declared upfront fees; unused dollars remain unspent. '
                'The chosen size is the largest permitted increment affordable within the supplied book depth and minimum size.')
    return result, dependencies


def _budget_quantity(selected, budget, step, minimum, rate, fee_policy, checked):
    """Largest affordable size in observed depth; no venue increment is invented.

    Prefix sums and binary search avoid repeatedly traversing a large book. The
    caller owns a high-precision decimal context and all source validation.
    """
    from .research_workspace import _ds
    sizes, notionals, fee_totals = [], [Decimal(0)], [Decimal(0)]
    available = Decimal(0)
    for price, size in selected:
        checked()
        available += size
        sizes.append(available)
        notionals.append(notionals[-1] + size * price)
        fee_totals.append(fee_totals[-1] + rate * size *
                          (price * (1-price) if fee_policy['model'] == 'binary_price_curve' else 1))

    def total_cost(quantity):
        checked()
        index = bisect_left(sizes, quantity)
        take = quantity - (sizes[index - 1] if index else 0)
        price = selected[index][0]
        notional = notionals[index] + take * price
        exact_fee = (fee_totals[index] + rate * take *
                     (price * (1-price) if fee_policy['model'] == 'binary_price_curve' else 1))
        rounding = fee_policy['rounding']
        fees = exact_fee if rounding == 'none' else exact_fee.quantize(
            Decimal('0.01'), rounding=ROUND_HALF_EVEN if rounding == 'order_half_even_cent' else ROUND_UP)
        return notional + fees

    maximum_steps = int(available // step)
    minimum_steps = max(1, int((minimum / step).to_integral_value(rounding=ROUND_CEILING)))
    low, high = 0, maximum_steps
    while low < high:
        middle = (low + high + 1) // 2
        if total_cost(step * middle) <= budget:
            low = middle
        else:
            high = middle - 1
    quantity = step * low if low >= minimum_steps else Decimal(0)
    status = None
    if maximum_steps == 0:
        status, constraint = 'insufficient_depth', 'available_depth_below_step'
    elif maximum_steps < minimum_steps:
        status, constraint = 'minimum_quantity_unavailable', 'available_depth_below_minimum'
    elif low < minimum_steps:
        status, constraint = 'budget_too_small', 'budget_below_minimum_order'
    else:
        constraint = 'available_depth' if low == maximum_steps else 'budget_and_quantity_step'
    return quantity, {'mode': 'budget', 'quantity_step': _ds(step), 'minimum_quantity': _ds(minimum),
                      'limiting_factor': constraint}, status
