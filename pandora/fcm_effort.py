"""Host-owned, model-aware effort policy for the independent local controller."""


def supported_efforts(model_id):
    # Advertise only controls consumed by the installed controller adapter.
    from .cache import QWEN4_MODEL_IDS, DORY2_MODEL_IDS
    from .qwen_reasoned_tools import QWEN_MODELS
    if model_id in QWEN4_MODEL_IDS:
        return ('off', 'low', 'high', 'xhigh')
    if model_id in QWEN_MODELS or model_id in DORY2_MODEL_IDS:
        return ('off', 'on')
    return ('off',)


def resolve_effort(model_id, mode, level, requested=None):
    """Auto starts off; explicit assignment requests cannot exceed the user ceiling."""
    if mode not in ('user', 'auto'):
        raise ValueError('FCM effort mode must be User setting only or Auto.')
    allowed = supported_efforts(model_id)
    if level not in allowed:
        raise ValueError(f'FCM model {model_id} does not support effort {level!r}; choose '
                         + ', '.join(allowed) + '.')
    if requested is None:
        return level if mode == 'user' else 'off'
    if mode != 'auto':
        raise ValueError('FCM effort requests require Auto mode; the user-selected level is fixed.')
    if requested not in allowed:
        raise ValueError('Requested FCM effort is not supported by the selected controller model.')
    if allowed.index(requested) > allowed.index(level):
        raise ValueError('Requested FCM effort exceeds the user-selected ceiling.')
    return requested
