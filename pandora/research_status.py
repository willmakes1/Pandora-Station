"""Compact research status vocabulary; never supplies eligibility or forecasts."""
from copy import deepcopy
import re


REVIEW_STATES = ('unreviewed', 'in_progress', 'missing', 'blocked', 'reviewed')


def review_schema():
    return {
        'type': 'object', 'required': ['state'], 'additionalProperties': False,
        'properties': {
            'state': {'enum': list(REVIEW_STATES)},
            'reason': {'type': 'string', 'minLength': 1},
            'fields': {'type': 'array', 'maxItems': 64, 'uniqueItems': True,
                       'items': {'type': 'string', 'maxLength': 512, 'pattern': r'^(?:/.*)?$'}},
        },
        'allOf': [{'if': {'properties': {'state': {'enum': ['missing', 'blocked']}}},
                   'then': {'required': ['reason']}}],
        'description': ('Optional authored work status, separate from eligibility. '
                        'missing: required information is absent; blocked: access or another prerequisite prevents work. '
                        'Record the reason and affected JSON Pointer fields. reviewed is not approval or a forecast.'),
    }


def validate_review(value):
    from jsonschema import Draft202012Validator
    error = next(Draft202012Validator(review_schema()).iter_errors(value), None)
    if error is not None:
        raise ValueError('Candidate review: ' + error.message)
    if 'reason' in value and not value['reason'].strip():
        raise ValueError('Candidate review reason must not be blank.')
    if any(re.search(r'~(?![01])', path) for path in value.get('fields', [])):
        raise ValueError('Candidate review fields must be valid JSON Pointers.')
    return deepcopy(value)


def candidate_review_state(payload, *, source_status=None, stale_reasons=(), assessed=False):
    """Describe evidence/work state without changing an authored decision.

    A stale source outranks a prior ready/reviewed label. Access blocking is
    explicit, never inferred from prose, a null value or an omitted preview.
    """
    review = payload.get('review') or {}
    state = review.get('state') if isinstance(review, dict) else None
    if source_status not in (None, 'available', 'source_binding_changed', 'stale_source'):
        return 'blocked' if state == 'blocked' else 'missing'
    if stale_reasons or source_status in {'source_binding_changed', 'stale_source'}:
        return 'stale'
    if state in {'blocked', 'missing', 'in_progress'}:
        return state
    if source_status not in (None, 'available'):
        return 'missing'
    if state in {'unreviewed', 'reviewed'}:
        return state
    if assessed or payload.get('eligibility') in {'eligible', 'ineligible'}:
        return 'reviewed'
    return 'unreviewed'


def field_state(value):
    """Zero and false are values; only null and empty containers need a label."""
    if value is None:
        return 'null'
    if isinstance(value, (str, list, dict)) and not value:
        return 'empty'
    return None
