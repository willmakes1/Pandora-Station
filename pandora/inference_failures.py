"""Provider-neutral failure advice. Classification never executes or retries work.

Callers must separately prove that no external action was submitted before
retrying inference. A recoverable error may require a changed request; that
flag alone never authorizes repeating the same input.
"""
from __future__ import annotations

from asyncio import CancelledError as AsyncCancelledError
from concurrent.futures import CancelledError as FutureCancelledError
from dataclasses import dataclass, replace
import errno
import http.client
from urllib.error import HTTPError, URLError


CANCELLATION_ERRORS = (AsyncCancelledError, FutureCancelledError)


@dataclass(frozen=True)
class InferenceFailure:
    kind: str
    retry_same_request: bool
    operator_action: str
    finish_reason: str = ''


def _causes(error):
    seen, pending = set(), [error]
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        cause = current.__cause__
        if cause is None and not current.__suppress_context__:
            cause = current.__context__
        pending.append(cause)
        if isinstance(current, URLError):
            pending.append(current.reason)


def classify_inference_failure(error, *, cancelled=False):
    failure = _classify_inference_failure(error, cancelled=cancelled)
    if failure.kind != 'cancelled' and any(
            getattr(exc, 'failure_stage', None) == 'vision_observer' for exc in _causes(error)):
        failure = replace(failure, operator_action='Vision observer: ' + failure.operator_action)
    return failure


def _classify_inference_failure(error, *, cancelled=False):
    """Use typed provider metadata and exception causes, never message matching.

    Providers may expose failure_kind (context/output_budget/configuration),
    status_code, finish_reason and metrics.agent_context_truncated. Unknown
    service errors pause rather than repeatedly submitting an unchanged input.
    """
    chain = tuple(_causes(error))
    reasons = [getattr(exc, 'finish_reason', '') for exc in chain]
    reasons = [reason.lower() for reason in reasons if isinstance(reason, str) and reason]
    reason = reasons[0][:80] if reasons else ''
    kinds = {getattr(exc, 'failure_kind', None) for exc in chain
             if isinstance(getattr(exc, 'failure_kind', None), str)}
    if cancelled or any(isinstance(exc, CANCELLATION_ERRORS) for exc in chain) or set(reasons) & {
            'cancelled', 'canceled', 'aborted'}:
        return InferenceFailure('cancelled', False, 'Generation was cancelled.', reason)
    if 'repetition' in kinds:
        return InferenceFailure('repetition', False,
            'Generation repeated identical output without completing a valid response. '
            'No partial result was accepted. Review the selected model and generation settings before retrying.', reason)
    if 'observer_response_format' in kinds:
        return InferenceFailure('observer_response_format', False,
            'The image description did not satisfy its observation schema. No decision or action was submitted. '
            'Review the observer model and its reported validation error before retrying.', reason)
    if 'context' in kinds or set(reasons) & {
            'context_length_exceeded', 'context_window_exceeded', 'context_limit', 'context_exhausted'} or any(
            isinstance(getattr(exc, 'metrics', None), dict)
            and exc.metrics.get('agent_context_truncated') is True for exc in chain):
        return InferenceFailure('context', False,
            'The request exceeded its context. Review the request and selected context before retrying.', reason)
    if 'output_budget' in kinds or set(reasons) & {
            'length', 'max_tokens', 'max_length', 'token_limit', 'max_output_tokens', 'output_limit'}:
        return InferenceFailure('output_budget', False,
            'The response exhausted its output budget. Review the generation budget before retrying.', reason)
    if 'resource' in kinds:
        return InferenceFailure('resource', False,
            'Review the selected device and available memory before retrying; the same request was not retried automatically.', reason)
    if 'configuration' in kinds or set(reasons) & {'invalid_request', 'unsupported_schema', 'invalid_schema'}:
        return InferenceFailure('configuration', False,
            'The request or provider configuration must be corrected before retrying.', reason)
    statuses = [exc.code if isinstance(exc, HTTPError) else getattr(exc, 'status_code', None) for exc in chain]
    if any(type(status) is int and 400 <= status < 500 and status not in (408, 429) for status in statuses):
        return InferenceFailure('configuration', False,
            'The service rejected the request. Review its configuration and reported error before retrying.', reason)
    native_exit = any(isinstance(getattr(exc, 'native_runtime_diagnostic', None), dict) and (
        type(exc.native_runtime_diagnostic.get('exit_code')) is int
        or exc.native_runtime_diagnostic.get('event') == 'unexpected_exit') for exc in chain)
    network_errno = {errno.ECONNABORTED, errno.ECONNREFUSED, errno.ECONNRESET, errno.ENETDOWN,
                     errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ETIMEDOUT, errno.EPIPE}
    transport = native_exit or 'transport' in kinds or 'incomplete_stream' in reasons or any(
        isinstance(exc, (ConnectionError, TimeoutError, http.client.RemoteDisconnected, http.client.IncompleteRead))
        or isinstance(exc, OSError) and (exc.errno in network_errno
            or getattr(exc, 'winerror', None) in (10050, 10051, 10052, 10053, 10054, 10060, 10061, 10065))
        for exc in chain)
    if transport or any(type(status) is int and (status in (408, 429) or 500 <= status < 600) for status in statuses):
        return InferenceFailure('transport', True,
            'Reconnect the inference service and retry from the retained input.', reason)
    if reason:
        return InferenceFailure('generation', False,
            'Generation ended abnormally. Review the finish reason before retrying.', reason)
    return InferenceFailure('service', False,
        'The service failure is not known to be transient. Review its reported error before retrying.')
