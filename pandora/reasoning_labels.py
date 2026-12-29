"""Presentation only: workflow follow-ups are not model effort levels."""


def workflow_reasoning_label(value):
    return {'deep': 'Reconsider', 'routine': 'Routine follow-up',
            'auto': 'Automatic follow-up', 'user-setting': 'Follow user setting'}.get(value, '—')


def request_reasoning_controls(payload, metrics=None):
    """Read the final local request, without guessing from GUI defaults or output."""
    metrics = metrics or {}
    template = payload.get('chat_template_kwargs') or {}
    result = {}
    thinking = template.get('enable_thinking')
    if type(thinking) is bool:
        result['thinking'] = thinking
    effort = payload.get('reasoning_effort', template.get('reasoning_effort'))
    if effort is None:
        effort = metrics.get('agent_reasoning_effort')
    if effort in ('none', 'off', 'low', 'high', 'xhigh'):
        result['effort'] = effort
    loops = payload.get('dory_loops', metrics.get('agent_dory_loops'))
    if type(loops) is int and loops > 0:
        result['loops'] = loops
    return result


def generation_effort_label(metadata):
    """Actual host request controls; unknown stays unknown, including old runs."""
    if not isinstance(metadata, dict):
        return '—'
    metrics = metadata.get('metrics')
    metrics = metrics if isinstance(metrics, dict) else metadata
    controls = metadata.get('reasoning_controls', metrics.get('agent_request_controls'))
    controls = controls if isinstance(controls, dict) else {}
    support = metadata.get('decision_support')
    support = support if isinstance(support, dict) else {}
    effort = controls.get('effort', metrics.get('agent_reasoning_effort', support.get('requested_effort')))
    thinking = controls.get('thinking', metadata.get('thinking_enabled'))
    loops = controls.get('loops', metrics.get('agent_dory_loops'))
    if type(loops) is int and loops > 0:
        state = 'off' if thinking is False or effort in ('none', 'off') else 'on' if thinking is True else '—'
        return f'Thinking {state} · {loops} ' + ('loop' if loops == 1 else 'loops')
    if thinking is False:
        return 'Off'
    label = {'none': 'Off', 'off': 'Off', 'low': 'Low', 'high': 'High', 'xhigh': 'XHigh'}.get(effort)
    return label or ('Thinking on' if thinking is True else '—')
