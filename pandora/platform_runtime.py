"""Local executable discovery; never download or execute during inspection."""
from pathlib import Path
import os
import shutil
import sys


def venv_python(root, name):
    return Path(root) / name / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def native_llama_server(data):
    """Explicit override, app-local install, then macOS package-manager paths."""
    override = os.environ.get('PANDORA_LLAMA_SERVER', '').strip()
    if override:
        # Keep invalid explicit configuration visible; do not silently substitute.
        return Path(override).expanduser().absolute()
    local = Path(data) / 'runtime/llama.cpp' / ('llama-server.exe' if os.name == 'nt' else 'llama-server')
    if local.is_file() or sys.platform != 'darwin':
        return local
    candidates = [shutil.which('llama-server'), '/opt/homebrew/bin/llama-server', '/usr/local/bin/llama-server']
    return next((Path(p) for p in candidates if p and Path(p).is_file() and os.access(p, os.X_OK)), local)


def ollama_executable():
    candidates = [shutil.which('ollama')]
    if os.name == 'nt':
        local = os.environ.get('LOCALAPPDATA')
        if local:
            candidates.append(str(Path(local) / 'Programs/Ollama/ollama.exe'))
    elif sys.platform == 'darwin':
        candidates += ['/Applications/Ollama.app/Contents/Resources/ollama',
                       '/opt/homebrew/bin/ollama', '/usr/local/bin/ollama']
    return next((Path(p) for p in candidates if p and Path(p).is_file()), None)
