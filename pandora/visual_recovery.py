"""Detect a repeated completed rejection without changing a model's response."""
import hashlib
import json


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


class RepeatedInvalidResponse:
    def __init__(self):
        self.reset()

    def reset(self):
        self._key = None
        self.count = 0

    def observe(self, receipt, error, *, before, after):
        """Count only exact completed public output and the same rejection/state.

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
        key = before, response_hash, validation_hash
        self.count = self.count + 1 if key == self._key else 1
        self._key = key
        return {'consecutive_identical': self.count, 'threshold': INVALID_RESPONSE_REPEAT_THRESHOLD,
                'response_sha256': response_hash, 'validation_sha256': validation_hash}

    @property
    def should_pause(self):
        return self.count >= INVALID_RESPONSE_REPEAT_THRESHOLD
