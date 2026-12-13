"""Identity of the approved complete Omni snapshot; no acquisition on lookup."""
import hashlib
import json
from pathlib import Path

MODEL_ID = 'qwen3-omni-30b-instruct'
REPOSITORY = 'Qwen/Qwen3-Omni-30B-A3B-Instruct'
REVISION = '26291f793822fb6be9555850f06dfe95f2d7e695'
TOTAL_BYTES = 70_530_503_760
FILES = ('chat_template.json', 'config.json', 'generation_config.json', 'merges.txt',
         'model.safetensors.index.json', 'preprocessor_config.json', 'tokenizer_config.json', 'vocab.json',
         *(f'model-{i:05d}-of-00015.safetensors' for i in range(1, 16)))
MARKER = '.pandora-verified.json'
PUBLIC_MANIFEST = Path(__file__).resolve().parents[1] / 'assets/models/qwen3-omni-instruct.json'
PUBLIC_MANIFEST_SHA256 = 'fc339314afd05d478c4a48f0b093d61d5af87cf7a81f514238598e6155fb05e1'


def pinned_manifest():
    """Public file identity only, never a remembered permission to download."""
    with PUBLIC_MANIFEST.open('rb') as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError('The shipped Omni file inventory is missing or changed; restore the application files.')
    data = json.loads(raw)
    # Git may convert text line endings on Windows; pin metadata, not formatting.
    canonical = json.dumps(data, sort_keys=True, separators=(',', ':')).encode('utf8')
    if hashlib.sha256(canonical).hexdigest() != PUBLIC_MANIFEST_SHA256:
        raise ValueError('The shipped Omni file inventory is missing or changed; restore the application files.')
    assets = data.get('files', [])
    if (data.get('version') != 1 or data.get('repository') != REPOSITORY
            or data.get('revision') != REVISION or data.get('bytes') != TOTAL_BYTES
            or len(assets) != len(FILES) or {a['path'] for a in assets} != set(FILES)
            or sum(a['bytes'] for a in assets) != TOTAL_BYTES):
        raise ValueError('The shipped Omni inventory does not match the pinned snapshot.')
    return data


def validate_verified_cache(folder):
    """Check acquisition receipts and stat identity, without hashing 70 GB per turn."""
    from .storage_budget import _network_path, _reparse
    folder = Path(folder).absolute()
    if _network_path(folder):
        raise ValueError('Omni inference requires a local cache.')
    for ancestor in (folder, *folder.parents):
        if _reparse(ancestor.lstat()):
            raise ValueError('Omni cache cannot use links or junctions.')
    marker = folder / MARKER
    if _reparse(marker.lstat()) or not 0 < marker.stat().st_size < 64 * 1024:
        raise ValueError('Omni cache verification receipt is invalid.')
    receipt = json.loads(marker.read_text(encoding='utf-8'))
    if not isinstance(receipt, dict):
        raise ValueError('Invalid Omni cache verification receipt.')
    rows = receipt.get('files', [])
    if (not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows)
            or not all(type(row.get('bytes')) is int for row in rows)
            or receipt.get('model_id') != MODEL_ID or receipt.get('repository') != REPOSITORY
            or receipt.get('revision') != REVISION or receipt.get('total_bytes') != TOTAL_BYTES
            or receipt.get('local_only') is not True or len(rows) != len(FILES)
            or {r.get('path') for r in rows} != set(FILES)
            or sum(r.get('bytes', 0) for r in rows) != TOTAL_BYTES):
        raise ValueError('Omni cache does not match its approved complete snapshot.')
    for row in rows:
        path = folder / row['path']
        info = path.lstat()
        digest = row.get('sha256', '')
        if (_reparse(info) or not path.is_file() or row.get('status') != 'complete'
                or not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest)
                or (info.st_size, info.st_mtime_ns) != (row.get('bytes'), row.get('mtime_ns'))):
            raise ValueError('Verified Omni file changed or is incomplete: ' + row['path'])
    return folder
