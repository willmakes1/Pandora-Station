"""Private adapters are optional and are excluded from distributable builds."""
from pathlib import Path
from importlib import import_module

try:
    _private = import_module('.private_integrations', __package__)
except ModuleNotFoundError as exc:
    # A missing adapter is normal in public builds; no sibling-folder discovery.
    if exc.name != __package__ + '.private_integrations':
        raise
    _private = None


def private_capabilities():
    from .config import PROFILE_ID
    if _private is None or PROFILE_ID != 'legacy':
        return {'knowledge': False, 'email': False, 'knowledge_label': 'Read knowledge bridge'}
    return _private.capabilities()


def integration_capabilities():
    value = dict(private_capabilities())
    from .email_settings import setup_status
    # A saved standalone account takes precedence, even if disabled or incomplete.
    # Never silently send through another account after a configuration failure.
    status = setup_status()
    if status.get('settings_saved'):
        value['email'] = bool(status.get('can_send'))
    from .knowledge_bridge import setup_status as knowledge_status
    source = knowledge_status()
    if source.get('settings_saved'):
        value['knowledge'] = bool(source.get('available') and source.get('enabled'))
        value['knowledge_label'] = 'Read knowledge bridge'
    return value


def external_cache_path(relative, default, *, root=None):
    return _private.cache_path(relative, root=root) if _private is not None else Path(default)
