"""On-demand measurements of public PNGs. Coordinates start at the upper left.

The caller owns one workspace per attempt and serializes access. Only the
declarative requests are saved. Replaying them reads the same immutable frame
IDs, so even a very large result needs no second archive of pixels or pages.
"""
from __future__ import annotations

from copy import deepcopy
import re
import string

from .vision_messages import MAX_EDGE
from .visual_expression import COLOR_EXAMPLE, parse_measure_field


_NAME = r'^[A-Za-z][A-Za-z0-9_-]{0,31}$'
_FRAME_COUNTS = {'crop': 1, 'histogram': 1, 'components': 1, 'compare': 2}
_OPERATIONS = (*_FRAME_COUNTS, 'measure', 'reuse', 'list')
_SYMBOLS = string.digits + string.ascii_uppercase + string.ascii_lowercase + '-_'
_MAX_RECIPES = 32

INSPECTION_SCHEMA = {
    'type': 'object', 'additionalProperties': False, 'required': ['kind', 'operation'],
    'properties': {
        'kind': {'type': 'string', 'const': 'inspect'},
        'operation': {'type': 'string', 'enum': list(_OPERATIONS)},
        'ids': {'type': 'array', 'items': {'type': 'string'}, 'minItems': 1, 'maxItems': 2},
        'box': {'type': 'array', 'items': {'type': 'integer', 'minimum': 0, 'maximum': MAX_EDGE},
                'minItems': 4, 'maxItems': 4},
        'expr': {'type': 'string', 'minLength': 1, 'maxLength': 256,
                 'description': "Measure only. count|box|any|all(mask) using a,b == != '#rrggbb' or '#rrggbbaa', ~ & | ( ) shift(mask,dx,dy)."},
        'name': {'type': 'string', 'pattern': _NAME},
        'save_as': {'type': 'string', 'pattern': _NAME},
        'offset': {'type': 'integer', 'minimum': 0, 'maximum': MAX_EDGE ** 2},
        'limit': {'type': 'integer', 'minimum': 1, 'maximum': 100},
    },
}


# The flat provider schema cannot express these per-operation requirements.
# Use the same ID counts for the prompt and the runtime check below.
INSPECT_SIGNATURES = (
    'operation:' + '|'.join(op for op, n in _FRAME_COUNTS.items() if n == 1) + ' ids:[fN]. '
    + '|'.join(op for op, n in _FRAME_COUNTS.items() if n == 2) + ' ids:[fN,fM] no expr. '
    f'measure needs expr+ids:[fN] {COLOR_EXAMPLE}, 2 ids if b: count(a!=b).')


def _rgba(value):
    return '#' + int(value).to_bytes(4, 'little').hex()


def _crop(a, x, y, offset, limit):
    """A page-local palette, with at most 64 pixels per horizontal segment.

    Even an image with a different color at every pixel fits one complete
    segment. Start a new page before a segment would exhaust the palette.
    """
    h, w = a.shape
    across = (w + len(_SYMBOLS) - 1) // len(_SYMBOLS)
    total = h * across
    symbols, items = {}, []
    for index in range(offset, min(offset + limit, total)):
        row, segment = divmod(index, across)
        col = segment * len(_SYMBOLS)
        colors = a[row, col:col + len(_SYMBOLS)].tolist()
        if len(set(colors) | symbols.keys()) > len(_SYMBOLS):
            break
        for color in colors:
            if color not in symbols:
                symbols[color] = _SYMBOLS[len(symbols)]
        items.append({'x': x + col, 'y': y + row, 'grid': ''.join(symbols[c] for c in colors)})
    return {'items': items, 'total': total, 'palette': {s: _rgba(c) for c, s in symbols.items()}}


def _histogram(a, offset, limit):
    import numpy as np

    colors, counts = np.unique(a, return_counts=True)
    order = np.argsort(-counts, kind='stable')[offset:offset + limit]
    return {'total': len(colors), 'items': [
        {'rgba': _rgba(colors[i]), 'pixels': int(counts[i])} for i in order]}


def _components(a, x, y, offset, limit):
    """Label all colors in one pass. Only equal neighbors get a connecting edge."""
    import numpy as np
    from scipy.ndimage import find_objects, label

    h, w = a.shape
    joined = np.zeros((2 * h - 1, 2 * w - 1), dtype=bool)
    joined[::2, ::2] = True
    joined[::2, 1::2] = a[:, 1:] == a[:, :-1]
    joined[1::2, ::2] = a[1:, :] == a[:-1, :]
    labels, total = label(joined)  # Four-neighbor connectivity, starting at label 1.
    labels = labels[::2, ::2]
    # Keep the original pixel positions, omitting the connecting edges. Find
    # boxes only for the requested page, even for a checkerboard of singletons.
    page = np.where((labels > offset) & (labels <= offset + limit), labels - offset, 0)
    counts = np.bincount(page.ravel())
    items = []
    for index, (rows, cols) in enumerate(find_objects(page), start=1):
        # The corner of a bounding box need not belong to the component.
        col = cols.start + int((page[rows.start, cols] == index).argmax())
        items.append({'rgba': _rgba(a[rows.start, col]), 'pixels': int(counts[index]),
                      'xywh': [x + cols.start, y + rows.start,
                               cols.stop - cols.start, rows.stop - rows.start]})
    return {'total': int(total), 'items': items, 'connectivity': 4}


def _compare(before, after, x, y, offset, limit):
    """Return exact changes grouped into horizontal runs of identical edits."""
    import numpy as np
    from .visual_changes import _box

    changed = before != after
    same_pair = (before[:, 1:] == before[:, :-1]) & (after[:, 1:] == after[:, :-1])
    starts, ends = changed.copy(), changed.copy()
    starts[:, 1:] &= ~same_pair
    ends[:, :-1] &= ~same_pair
    first, last = np.flatnonzero(starts), np.flatnonzero(ends)
    items = []
    for i in range(offset, min(offset + limit, len(first))):
        row, col = divmod(int(first[i]), before.shape[1])
        items.append({'x': x + col, 'y': y + row, 'width': int(last[i] - first[i]) + 1,
                      'before': _rgba(before[row, col]), 'after': _rgba(after[row, col])})
    return {'total': len(first), 'items': items, 'changed_pixels': int(changed.sum()),
            'bounds_xywh': list(_box(changed, x, y)) if len(first) else None}


def known_frame(pixels, key):
    return type(key) is str and re.fullmatch(r'f[1-9][0-9]*', key) is not None and key in pixels


class VisualInspection:
    """Read-only queries with a separate, explicit commit for named recipes."""

    def __init__(self):
        self._recipes = {}

    def names(self):
        return list(self._recipes)

    def _resolve(self, pixels, request):
        operation = request.get('operation')
        if (request.get('kind', 'inspect') != 'inspect' or type(operation) is not str
                or operation not in _OPERATIONS or request.keys() - INSPECTION_SCHEMA['properties'].keys()):
            raise ValueError('Expected an inspect request with a supported operation and fields.')
        offset, limit = request.get('offset', 0), request.get('limit', 20)
        if type(offset) is not int or not 0 <= offset <= MAX_EDGE ** 2:
            raise ValueError('Inspection offset must be a nonnegative integer within the image page range.')
        if type(limit) is not int or not 1 <= limit <= 100:
            raise ValueError('Inspection limit must be an integer from 1 to 100.')
        for key in ('name', 'save_as'):
            if key in request and (type(request[key]) is not str or not re.fullmatch(_NAME, request[key])):
                raise ValueError('Recipe names must start with a letter and use 1-32 letters, digits, _ or -.')
        if ('expr' in request) != (operation == 'measure'):
            raise ValueError('An expr is required for measure and unavailable for other operations.')
        if operation == 'list':
            if request.keys() - {'kind', 'operation', 'offset', 'limit'}:
                raise ValueError('List accepts only optional offset and limit.')
            return None, (), None
        if operation == 'reuse':
            if 'box' in request or request.get('name') not in self._recipes:
                raise ValueError('Reuse requires a saved name, optional replacement ids and no box. List saved names first.')
            recipe = deepcopy(self._recipes[request['name']])
        else:
            if 'name' in request:
                raise ValueError('Use name only with reuse. Use save_as to name a new recipe.')
            recipe = {'operation': operation}
            if operation == 'measure':
                recipe['expr'] = request['expr']
            if 'box' in request:
                box = request['box']
                if (type(box) is not list or len(box) != 4 or any(type(v) is not int for v in box)
                        or min(box[:2]) < 0 or min(box[2:]) < 1):
                    raise ValueError('Box requires integer [x,y,width,height] with positive dimensions.')
                recipe['box'] = box.copy()
        ids = request.get('ids', recipe.get('ids'))
        plan = None
        if recipe['operation'] == 'measure':
            count, plan = parse_measure_field(recipe['expr'], ('recall', 'expr'))
        else:
            count = _FRAME_COUNTS[recipe['operation']]
        if type(ids) is not list or len(ids) != count or not all(known_frame(pixels, key) for key in ids):
            raise ValueError(f'Inspection requires {count} known public frame ID(s) in ids.')
        # Keep the decision schema import independent of image processing.
        from .visual_changes import _pixels
        recipe['ids'] = ids.copy()
        frames = [_pixels(pixels[key]) for key in ids]
        if frames[0].shape != frames[-1].shape:
            raise ValueError('Comparison requires frames with equal dimensions.')
        if 'box' in recipe:
            x, y, w, h = recipe['box']
            height, width = frames[0].shape
            if x + w > width or y + h > height:
                raise ValueError('The inspection box must fit entirely inside the frame.')
        if 'save_as' in request:
            name = request['save_as']
            if name in self._recipes:
                if self._recipes[name] != recipe:
                    raise ValueError('Saved recipe names are immutable. Use a new save_as name.')
            elif len(self._recipes) >= _MAX_RECIPES:
                raise ValueError('All 32 saved recipe names are in use. Omit save_as to inspect without saving.')
        return recipe, frames, plan

    def validate(self, pixels, **request):
        """Check the entire request without computing a page or saving anything."""
        self._resolve(pixels, request)

    def commit(self, pixels, **request):
        recipe, _, _ = self._resolve(pixels, request)
        if 'save_as' in request:
            self._recipes[request['save_as']] = recipe

    def lookup(self, pixels, **request):
        recipe, frames, plan = self._resolve(pixels, request)
        offset, limit = request.get('offset', 0), request.get('limit', 20)
        if recipe is None:
            items = [dict(name=name, **deepcopy(self._recipes[name]))
                     for name in self.names()[offset:offset + limit]]
            page = {'operation': 'list', 'total': len(self._recipes), 'items': items}
        else:
            operation = recipe['operation']
            height, width = frames[0].shape
            x, y, w, h = recipe.get('box', [0, 0, width, height])
            crops = [frame[y:y+h, x:x+w] for frame in frames]
            a = crops[0]
            if operation == 'crop':
                page = _crop(a, x, y, offset, limit)
            elif operation == 'histogram':
                page = _histogram(a, offset, limit)
            elif operation == 'components':
                page = _components(a, x, y, offset, limit)
            elif operation == 'measure':
                from .visual_expression import measure
                page = {'total': 1, 'items': [] if offset else [{'value': measure(plan, crops, x, y)}]}
            else:
                page = _compare(a, crops[1], x, y, offset, limit)
            page.update(recipe, box=[x, y, w, h])
            if 'name' in request:
                page['name'] = request['name']
        end = offset + len(page['items'])
        page.update(kind='inspect', offset=offset, next_offset=end if end < page['total'] else None)
        return page
