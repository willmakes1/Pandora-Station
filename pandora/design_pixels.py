"""Exact decoded-image comparison, independent of file metadata and geometry."""
from collections import OrderedDict
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import re
import threading

ENCODING = 'exif_rgba8_color_metadata_v1'
_CACHE = OrderedDict()
_LOCK = threading.Lock()


def decoded_identity(image):
    """Include display-relevant colour metadata, but exclude PNG text/timestamps."""
    from PIL import ImageOps
    rgba = ImageOps.exif_transpose(image).convert('RGBA')
    colour = {}
    for key in ('icc_profile', 'gamma', 'srgb', 'chromaticity'):
        value = image.info.get(key)
        colour[key] = hashlib.sha256(value).hexdigest() if isinstance(value, bytes) else value
    header = {'encoding': ENCODING, 'dimensions': list(rgba.size), 'colour': colour}
    digest = hashlib.sha256(json.dumps(header, sort_keys=True, allow_nan=False, separators=(',', ':')).encode())
    # Avoid another full-size pixel allocation for a large accepted image.
    for y in range(0, rgba.height, 64):
        digest.update(rgba.crop((0, y, rgba.width, min(y + 64, rgba.height))).tobytes())
    return {'encoding': ENCODING, 'sha256': digest.hexdigest(), 'dimensions': list(rgba.size)}


def _identity(entry, image_dir):
    expected = entry.get('sha256')
    if not isinstance(expected, str) or not re.fullmatch('[a-f0-9]{64}', expected):
        return None
    stored = entry.get('pixel_identity')
    stored = stored if isinstance(stored, dict) else {}
    if (stored.get('encoding') == ENCODING and stored.get('file_sha256') == expected
            and re.fullmatch('[a-f0-9]{64}', str(stored.get('sha256', '')))
            and isinstance(stored.get('dimensions'), list) and len(stored['dimensions']) == 2
            and all(type(n) is int and n > 0 for n in stored['dimensions'])):
        return stored
    name = entry.get('file')
    if image_dir is None or not isinstance(name, str) or Path(name).name != name:
        return None
    path = Path(image_dir) / name
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 64 * 1024**2:
            return None
        body = path.read_bytes()
        if hashlib.sha256(body).hexdigest() != expected:
            return None
        with _LOCK:
            if expected in _CACHE:
                return deepcopy(_CACHE[expected])
        from PIL import Image
        with Image.open(io.BytesIO(body)) as image:
            if image.width * image.height > 64_000_000 or getattr(image, 'n_frames', 1) != 1:
                return None
            result = dict(decoded_identity(image), file_sha256=expected)
        with _LOCK:
            _CACHE[expected] = result
            if len(_CACHE) > 128:
                _CACHE.popitem(last=False)
        return deepcopy(result)
    except (OSError, ValueError, TypeError):
        return None


def compare_previous_render(board, candidate, image_dir=None):
    """Compare adjacent visual captures; never infer unchanged scene/mesh bytes."""
    if not candidate:
        return None
    previous = max((row for row in board.get('images', []) if row.get('kind') == 'render'
                    and row.get('sequence', 0) < candidate.get('sequence', 0)),
                   key=lambda row: row.get('sequence', 0), default=None)
    if not previous:
        return None
    left, right = _identity(previous, image_dir), _identity(candidate, image_dir)
    if not left or not right:
        return None
    same = left['sha256'] == right['sha256'] and left['dimensions'] == right['dimensions']
    return {'source': 'host_decoded_render_comparison', 'scope': ENCODING,
            'image_id': candidate['id'], 'image_sha256': candidate['sha256'],
            'previous_image_id': previous['id'], 'previous_image_sha256': previous['sha256'],
            'identical_display_pixels': same, 'file_bytes_identical': candidate['sha256'] == previous['sha256'],
            'geometry_compared': False, 'correctness_verified': False,
            'note': ('Decoded RGBA8 pixels, oriented dimensions and colour metadata match; this render adds no changed visual content. '
                     'This does not establish unchanged geometry or reuse a previous review.' if same else
                     'Decoded pixels, dimensions or colour metadata differ; this does not prove improvement or changed geometry.')}
