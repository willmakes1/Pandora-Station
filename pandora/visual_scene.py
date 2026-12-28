"""Lossless, task-independent presentation of simple opaque visual changes.

This represents pixels, not objects. Each packet must reconstruct both images
byte for byte. A complex frame just takes the ordinary visual observation path.
"""
from __future__ import annotations

import hashlib
import json
import numpy as np

from .visual_changes import exact_rgb_edits, _rgb


def _rectangles(a, background):
    """Merge equal horizontal runs on consecutive rows, with no overlapping boxes."""
    height, width = a.shape
    starts = np.ones_like(a, dtype=bool)
    starts[:, 1:] = a[:, 1:] != a[:, :-1]
    # Each rectangle can cover at most one run per row. Avoid enumerating
    # random textures, antialiasing or densely patterned images.
    if int(starts.sum()) > 129 * height:
        return None
    rows, cols = np.nonzero(starts)
    following = np.roll(cols, -1)
    ends = np.where(following == 0, width, following)
    keep = a[rows, cols] != background
    groups, last = {}, {}
    count = 0
    for y, x, end in zip(rows[keep].tolist(), cols[keep].tolist(), ends[keep].tolist()):
        color = int(a[y, x])
        key = color, x, end
        rect = last.get(key)
        if rect is not None and rect[1] + rect[3] == y:
            rect[3] += 1
            continue
        if count >= 64:
            return None
        count += 1
        rect = [x, y, end - x, 1]
        last[key] = rect
        groups.setdefault(_rgb(color), []).append(rect)
    return groups


def _opaque(rgb):
    return int.from_bytes(bytes.fromhex(rgb[1:]) + b'\xff', 'little')


def _roundtrip(scene, edits, before, after):
    """Independently check the actual representation sent to the reasoner."""
    restored = np.full(after.shape, _opaque(scene['base_rgb']), dtype='<u4')
    for color, boxes in scene['rgb_xywh'].items():
        value = _opaque(color)
        for x, y, w, h in boxes:
            restored[y:y+h, x:x+w] = value
    if not np.array_equal(restored, after):
        return False
    for x, y, w, h, old, new in edits:
        area = restored[y:y+h, x:x+w]
        if area.shape != (h, w) or not np.all(area == _opaque(new)):
            return False
        area[:] = _opaque(old)
    return np.array_equal(restored, before)


def measure_scene(images, metadata):
    """Pack the complete current frame plus the reversible edit from the prior frame."""
    if len(images) != 2 or images[0].size != images[1].size:
        return None
    width, height = images[1].size
    if width * height > 65536:
        return None
    arrays = []
    for image, identity in zip(images, metadata['images']):
        raw = image.tobytes()
        if (image.mode != 'RGBA' or (width, height) != (identity['width'], identity['height'])
                or hashlib.sha256(raw).hexdigest() != identity['rgba_sha256']):
            raise ValueError('Measured view differs from its original image.')
        arrays.append(np.frombuffer(raw, dtype='<u4').reshape(height, width))
    before, after = arrays
    edits = exact_rgb_edits(before, after, before != after)
    if not edits or np.any(after >> 24 != 255):
        return None
    if sum(w*h for _, _, w, h, *_ in edits) != metadata['changed_pixels']:
        return None
    colors, counts = np.unique(after, return_counts=True)
    if len(colors) > 16:
        return None
    background = int(colors[counts.argmax()])
    groups = _rectangles(after, background)
    if groups is None:
        return None
    scene = dict(image_wh=[width, height], base_rgb=_rgb(background), rgb_xywh=groups)
    if not _roundtrip(scene, edits, before, after):
        return None
    return {'current': scene, 'xywh_before_after_rgb': edits}


def _edit_text(content, packet):
    """Point to the host's spatial edits only if the complete ordered data match."""
    edits = json.dumps(packet['xywh_before_after_rgb'], separators=(',', ':'))
    text = content[0].get('text', '')
    if text.startswith('{'):
        try:
            request, _ = json.JSONDecoder().raw_decode(text)
            changes = request.get('spatial_changes')
            if (isinstance(changes, dict)
                    and changes.get('image_wh') == packet['current']['image_wh']
                    and json.dumps(changes.get('xywh_before_after_rgb'), separators=(',', ':')) == edits):
                return 'MEASURED PIXELS in spatial_changes.xywh_before_after_rgb [x,y,w,h,old RGB,new RGB].'
        except (ValueError, RecursionError):
            pass  # Other callers may supply free-form text or a different packet.
    return 'MEASURED PIXELS from reference to current [x,y,w,h,old RGB,new RGB]: ' + edits


def present_scene(content, packet):
    """Preserve task text and order. Never pass hidden metadata or a stale inventory."""
    parts, index = [], 0
    for part in content:
        if part['type'] == 'text':
            parts.append(part['text'])
        elif part['type'] == 'image_url':
            index += 1
            if index == 1:
                parts.append('Earlier model description (historical, unverified): '
                             + json.dumps(packet['anchor_description'], ensure_ascii=False))
                parts.append(_edit_text(content, packet))
            else:
                parts.append('Complete current pixels. Fill base then draw [x,y,w,h] rectangles '
                             'by color from top left. '
                             + json.dumps(packet['current'], separators=(',', ':')))
        else:
            raise ValueError('Unsupported visual content block.')
    if index != 2:
        raise ValueError('A measured comparison requires two original images.')
    return '\n'.join(parts)
