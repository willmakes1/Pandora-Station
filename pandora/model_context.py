"""Read native GGUF context metadata without loading or hashing model weights."""
from functools import lru_cache
from pathlib import Path


def context_from_metadata(metadata):
    """Read architecture-specific native context from local provider metadata."""
    if not isinstance(metadata, dict):
        return None
    architecture = metadata.get('general.architecture')
    if architecture:
        candidates = [metadata.get(f'{architecture}.context_length')]
    else:
        candidates = [v for k, v in metadata.items() if k.endswith('.context_length')]
    valid = [v for v in candidates if type(v) is int and 512 <= v <= 2**31 - 1]
    return min(valid) if valid else None


def capped_context(requested, path):
    """Cap a requested window to the cached model, without reading its tensors."""
    if path is None or not Path(path).is_file():
        return requested, None
    native = native_context_length(path)
    return (min(requested, native) if native else requested), native


def _identity(stat):
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino


@lru_cache(maxsize=64)
def _read_header(path, identity):
    # Existing bounded reader skips tokenizer arrays and stops before tensors.
    # No runtime/model object, network access or full-file checksum is involved.
    from reference.persona_steering_lab.steering_lab.gguf import inspect_gguf
    info = inspect_gguf(Path(path), tensors=False)
    architecture = info.get('architecture')
    key = f'{architecture}.context_length'
    value = info.get('metadata', {}).get(key)
    native = value if type(value) is int and 512 <= value <= 2**31 - 1 else None
    return architecture, key, native


def gguf_context_info(path):
    """Return stat-bound native context evidence; malformed files raise ValueError.

    The advertised training window is not a claim that it fits available RAM,
    that a particular runtime supports it, or that extended RoPE is enabled.
    Unknown/missing metadata remains None rather than inventing model support.
    """
    path = Path(path).expanduser().resolve(strict=True)
    before = _identity(path.stat())
    architecture, key, native = _read_header(str(path), before)
    if _identity(path.stat()) != before:
        raise ValueError('GGUF changed while its native context metadata was inspected.')
    return {'source': 'pandora.gguf_context_metadata', 'path': str(path), 'size_bytes': before[0],
            'mtime_ns': before[1], 'architecture': architecture, 'metadata_key': key,
            'native_context_length': native, 'metadata_only': True, 'weights_loaded': False,
            'runtime_fit_verified': False}


def native_context_length(path):
    """Get the actual architecture's context limit, or None if absent/invalid."""
    return gguf_context_info(path)['native_context_length']
