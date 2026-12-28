"""Detect a repeated completed rejection without changing a model's response."""
import hashlib
import json

from .structured_json import StructuredJSONError, parse_structured_json


INVALID_RESPONSE_REPEAT_THRESHOLD = 3


def _fingerprint(value):
    def binary(item):
        if isinstance(item, (bytes, bytearray)):
            return {'bytes': len(item), 'sha256': hashlib.sha256(item).hexdigest()}
        raise TypeError('Unsupported recovery state value.')
    try:
        text = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                          separators=(',', ':'), default=binary)
        return hashlib.sha256(text.encode('utf-8', errors='surrogatepass')).hexdigest()
    except (TypeError, ValueError, RecursionError):
        return None


def recovery_state(session):
    """Hash the live state locally; never expose it in a prompt or diagnostic."""
    return _fingerprint({'state': session.state, 'notes': session.notes,
                         'actions': session.total_actions, 'moves': session.moves,
                         'resets': session.resets})


def is_empty_decision_rejection(raw, validation):
    """Recognize the specific absence of an operation, without interpreting prose.

    Only consider strict responses rejected solely for empty actions. Optional
    operations, unknown fields and syntax repairs must never be treated as the
    same decision just because actions is empty.
    """
    def empty_actions(issue):
        return (isinstance(issue, dict) and issue.get('validator') == 'minItems'
                and issue.get('path') == ['actions']
                and type(issue.get('constraint')) is int and issue['constraint'] == 1)

    if (not isinstance(raw, str) or not isinstance(validation, dict)
            or validation.get('path') != ['actions'] or validation.get('more_errors')):
        return False
    if validation.get('category') == 'schema_violation':
        issues = validation.get('errors', [validation])
        if (not empty_actions(validation) or not isinstance(issues, list)
                or len(issues) != 1 or not empty_actions(issues[0])):
            return False
    elif validation.get('category') != 'missing_operation' or validation.get('errors'):
        return False
    try:
        parsed = parse_structured_json(raw)
    except StructuredJSONError:
        return False
    value = parsed.value
    if (parsed.audit['syntax_status'] != 'strict' or not isinstance(value, dict)
            or value.get('actions') != [] or not isinstance(value.get('notes'), str)
            or not isinstance(value.get('reason'), str)):
        return False
    defaults = {'recall': None, 'prediction': None, 'belief_updates': [],
                'outcome_review': None, 'next_reasoning': 'auto', 'memory_commit': 'atomic'}
    return all(key in defaults and value[key] == defaults[key]
               for key in value.keys() - {'actions', 'notes', 'reason'})


class RepeatedInvalidResponse:
    def __init__(self):
        self.reset()

    def reset(self):
        self._key = None
        self.count = 0
        self._empty_count = 0

    def observe(self, receipt, error, *, before, after):
        """Count exact retries and equivalent empty decisions separately.

        Missing receipts, incomplete generations and changed failures break the
        streak. Ordinary format correction gets two retries before a pause.
        """
        receipt = receipt if isinstance(receipt, dict) else {}
        raw = receipt.get('response_text')
        validation = receipt.get('response_validation')
        metrics = receipt.get('metrics') or {}
        if (before is None or before != after or not isinstance(raw, str) or not raw.strip()
                or not isinstance(validation, dict) or not validation
                or not isinstance(metrics, dict)
                or metrics.get('agent_provider_finish_reason') not in ('stop', 'eos', 'eos_token')):
            self.reset()
            return None
        validation_hash = _fingerprint({'validation': validation, 'error': str(error)})
        if validation_hash is None:
            self.reset()
            return None
        response_hash = hashlib.sha256(raw.encode('utf-8', errors='surrogatepass')).hexdigest()
        key = before, validation_hash, response_hash
        # Preserve the exact response hash and count even when the explanation
        # changes. The second streak uses the same state and rejection checks.
        if is_empty_decision_rejection(raw, validation):
            same_failure = self._key is not None and self._key[:2] == key[:2]
            self._empty_count = self._empty_count + 1 if same_failure else 1
        else:
            self._empty_count = 0
        self.count = self.count + 1 if key == self._key else 1
        self._key = key
        diagnostic = {'consecutive_identical': self.count, 'threshold': INVALID_RESPONSE_REPEAT_THRESHOLD,
                      'response_sha256': response_hash, 'validation_sha256': validation_hash}
        if self._empty_count:
            diagnostic['consecutive_equivalent'] = self._empty_count
        return diagnostic

    @property
    def should_pause(self):
        return max(self.count, self._empty_count) >= INVALID_RESPONSE_REPEAT_THRESHOLD
