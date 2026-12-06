"""Operator-selected workspace transport, independent of optional peer inference."""
import json
from pathlib import Path


def workspace_config_path():
    from .config import DATA
    # Missing local setup must fail closed, never reactivate a parked remote VM.
    return DATA / 'local_vm/config.json'


def workspace_label():
    return 'This PC · PandoraWorkspace (WSL2)'


def collaboration_enabled(config_path=None):
    from .config import DATA
    path = Path(config_path or DATA / 'collaboration/pc_config.json')
    try:
        value = json.loads(path.read_text('utf8'))
        return value.get('collaboration_enabled', False) is True
    except (OSError, ValueError):
        return False


def require_collaboration(config):
    if config.get('collaboration_enabled', False) is not True:
        raise PermissionError('Mini collaboration is disabled. Harley works in her local VM.')
