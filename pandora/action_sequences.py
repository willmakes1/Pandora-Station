"""Execute an explicitly chosen sequence; no planning, inference or replay policy."""
from __future__ import annotations


def run_action_sequence(actions, *, execute, cancel, start_index=0,
                        should_stop=None, on_result=None):
    """Run in order until complete, interrupted, failed or a checkpoint is signalled.

    There is no action-count or wall-time cutoff. Each caller supplies its own
    authorization and durable receipts. A failure never retries an action or
    substitutes another one. Indexes refer to the original sequence, zero-based.
    """
    if not isinstance(actions, (list, tuple)):
        raise ValueError('Actions must be an explicit sequence.')
    if type(start_index) is not int or not 0 <= start_index <= len(actions):
        raise ValueError('The sequence start index is invalid.')
    if not callable(execute):
        raise ValueError('An existing authorized executor is required.')
    results = []
    next_index = start_index

    def outcome(status, **details):
        return dict(status=status, next_index=next_index, results=results, **details)

    for index in range(start_index, len(actions)):
        if cancel.is_set():
            return outcome('interrupted')
        action = actions[index]
        try:
            result = execute(action, index)
        except Exception as exc:
            return outcome('error', error=str(exc), failed_index=index, failure_stage='execute')
        # From here onward this operation has executed. Never report the old
        # cursor even if logging, cancellation or a checkpoint callback fails.
        next_index = index + 1
        results.append({'index': index, 'action': action, 'result': result})
        if on_result is not None:
            try:
                on_result(index, action, result)
            except Exception as exc:
                return outcome('uncertain', error=str(exc), failed_index=index, failure_stage='record')
        if cancel.is_set():
            return outcome('interrupted')
        if should_stop is not None:
            try:
                reason = should_stop()
            except Exception as exc:
                return outcome('error', error=str(exc), failure_stage='checkpoint')
            if reason:
                return outcome('checkpoint', reason=str(reason))
    return outcome('completed')
