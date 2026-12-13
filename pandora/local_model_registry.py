"""Local GGUF discovery. Metadata is not a claim of successful inference.

Drop one model in user_data/models/custom/<name>/ (or custom/ itself).
An optional model.json can explicitly pair a projector; no model code executes,
no downloads occur, and no recursive scan of the complete model cache is made.
"""
from __future__ import annotations

from functools import lru_cache
import hashlib
import json
from pathlib import Path

from .config import DATA, SHARED_DATA

CUSTOM_ROOT = SHARED_DATA / 'models' / 'custom'
# This list is deliberately separate from each alternative engine's capabilities.
# An unknown architecture remains visible as unavailable rather than being loaded.
LLAMA_ARCHITECTURES = frozenset({
    'llama', 'qwen2', 'qwen2moe', 'qwen3', 'qwen3moe', 'qwen35', 'qwen35moe',
    'qwen3next', 'gemma', 'gemma2', 'gemma3', 'gemma4', 'gpt-oss', 'gptoss',
    'nemotron', 'nemotron_h', 'nemotron_h_moe', 'mistral3', 'deepseek2', 'phi3',
})


def _inside(root, value):
    if not isinstance(value, str) or not value:
        raise ValueError('Model filenames must be nonempty relative paths.')
    candidate = Path(value)
    if candidate.is_absolute() or '..' in candidate.parts:
        raise ValueError('Model files must stay inside their model folder.')
    target = (root / candidate).resolve(strict=True)
    if not target.is_relative_to(root.resolve()) or not target.is_file():
        raise ValueError('Model files must stay inside their model folder.')
    if target.suffix.lower() != '.gguf':
        raise ValueError('Only local GGUF model/projector files are accepted.')
    return target


@lru_cache(maxsize=128)
def _metadata(path, size, mtime_ns, ctime_ns):
    from .model_context import gguf_context_info
    return gguf_context_info(path)


def custom_model_catalog(root=None):
    root = Path(root or CUSTOM_ROOT)
    if not root.is_dir():
        return []
    root = root.resolve()
    folders = [root] + sorted(p for p in root.iterdir() if p.is_dir() and not p.is_symlink())
    rows = []
    for folder in folders:
        if not folder.resolve().is_relative_to(root):
            continue
        manifest = folder / 'model.json'
        try:
            spec = {}
            if manifest.is_file():
                if manifest.stat().st_size > 65536:
                    raise ValueError('Model manifest exceeds 64 KiB.')
                spec = json.loads(manifest.read_text(encoding='utf-8'))
                if not isinstance(spec, dict) or set(spec) - {'model', 'projector', 'name'}:
                    raise ValueError('model.json supports only model, projector and name.')
            paths = [_inside(folder, spec['model'])] if spec.get('model') else sorted(
                p.resolve() for p in folder.glob('*.gguf') if not p.is_symlink()
                and not any(part in p.name.lower() for part in ('mmproj', 'projector')))
            for path in paths:
                if not path.is_relative_to(root):
                    continue
                relative = path.relative_to(root).as_posix()
                identifier = 'local-gguf-' + hashlib.sha256(relative.encode()).hexdigest()[:16]
                stat = path.stat()
                info = _metadata(str(path), stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                architecture = info['architecture']
                if '-of-' in path.stem and not path.stem.endswith('-00001-of-' + path.stem.rsplit('-of-', 1)[-1]):
                    continue  # Only the first shard is an independently selectable model.
                projector = _inside(folder, spec['projector']) if spec.get('projector') else None
                supported = architecture in LLAMA_ARCHITECTURES
                rows.append({'id': identifier, 'name': str(spec.get('name') or path.stem),
                    'path': str(path), 'projector': str(projector) if projector else None,
                    'architecture': architecture, 'native_context': info['native_context_length'],
                    'bytes': stat.st_size, 'provider': 'llama_cached',
                    'available': supported, 'compatibility': 'metadata_only_unverified',
                    'reason': '' if supported else f'Architecture {architecture!r} has no installed adapter.'})
        except (OSError, ValueError, TypeError, KeyError) as exc:
            rows.append({'id': 'unavailable:' + folder.relative_to(root).as_posix(),
                         'name': folder.name, 'available': False, 'reason': str(exc),
                         'provider': 'llama_cached', 'compatibility': 'invalid_local_metadata'})
    return rows


def custom_model(identifier):
    return next((row for row in custom_model_catalog() if row['id'] == identifier and row['available']), None)
