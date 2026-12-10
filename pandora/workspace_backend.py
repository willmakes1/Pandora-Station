"""Operator-selected workspace transport, independent of optional peer inference."""
import json
from pathlib import Path
import sys


def workspace_config_path():
    from .config import DATA
    # Missing local setup must fail closed, never reactivate a parked remote VM.
    return DATA / 'local_vm/config.json'


def workspace_label():
    if sys.platform == 'darwin':
        return 'This Mac · Pandora workspace (Lima)'
    return 'This PC · PandoraWorkspace (WSL2)'


def local_operator_argv(config, command):
    """Fixed operator commands inside an owned local VM, never on the host.

    The caller must verify its installation receipt before destructive work.
    Agent-authored commands do not pass through this helper.
    """
    import os
    import re
    import shutil
    name = config.get('distro', '')
    if (config.get('location') != 'this_pc' or not isinstance(name, str)
            or re.fullmatch(r'[A-Za-z][A-Za-z0-9_-]{0,63}', name) is None):
        raise PermissionError('Invalid local workspace identity.')
    if config.get('backend') == 'lima':
        if sys.platform != 'darwin':
            raise RuntimeError('This workspace requires Lima on macOS.')
        executable = shutil.which('limactl')
        if not executable:
            for candidate in ('/opt/homebrew/bin/limactl', '/usr/local/bin/limactl'):
                if Path(candidate).is_file():
                    executable = candidate
                    break
        if not executable:
            raise FileNotFoundError('Lima is unavailable. Install it with brew install lima.')
        return [executable, 'shell', '--tty=false', '--workdir=/', '--start', name,
                '--', 'sudo', '-n', '--', *command]
    if config.get('backend') != 'wsl2':
        raise PermissionError('Only an owned local WSL2 or Lima workspace is supported.')
    executable = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'wsl.exe'
    return [str(executable), '-d', name, '-u', 'root', '--exec', *command]


def configured_local_operator_argv(command):
    """Resolve fixed operator tools against the chosen VM, not a legacy name."""
    path = workspace_config_path()
    if not path.is_file():
        raise RuntimeError('Set up the local workspace before running ARC benchmarks.')
    config = json.loads(path.read_text('utf8'))
    if config.get('executor_available') is not True:
        raise RuntimeError('The local workspace has not passed installation checks.')
    return local_operator_argv(config, command)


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
