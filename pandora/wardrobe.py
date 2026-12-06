"""Bounded local wardrobe data; no asset paths, code, downloads or random choice."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading

BUILTIN_OUTFIT_IDS = ('storybook', 'modern')
OUTFIT_IDS = (*BUILTIN_OUTFIT_IDS, 'designed')
# Keep archived outfits usable without offering them in the GUI.
GUI_OUTFIT_IDS = ('modern', 'designed')
# Old stored palettes/selections remain readable for archived avatar revisions.
# They are not advertised or offered by the current wardrobe selectors.
RETIRED_OUTFIT_IDS = ('signature', 'office', 'harlequin', 'beach')
_STORED_OUTFIT_IDS = (*OUTFIT_IDS, *RETIRED_OUTFIT_IDS)
DEFAULT_OUTFIT = 'modern'
PIECES = ('top', 'bottom')
COLOR_SLOTS = ('primary', 'secondary')
HEX = re.compile(r'#[0-9a-fA-F]{6}\Z')
_LOCK = threading.RLock()


def selection_parts(value):
    if isinstance(value, str):
        parts = value.split(':')
        if len(parts) == 1: parts *= 2
        if len(parts) == 2 and all(part in _STORED_OUTFIT_IDS for part in parts):
            return dict(zip(PIECES, parts))
    elif isinstance(value, dict) and set(value) == set(PIECES):
        if all(isinstance(value[p], str) and value[p] in _STORED_OUTFIT_IDS for p in PIECES):
            return dict(value)
    raise ValueError('Choose one built-in top and one built-in bottom.')


def selection_token(value):
    selected = selection_parts(value)
    return selected['top'] if selected['top'] == selected['bottom'] else selected['top'] + ':' + selected['bottom']


def validate_palette(value):
    if not isinstance(value, dict) or not {'outfit', 'piece'} <= set(value):
        raise ValueError('Palette requires a built-in outfit and top or bottom.')
    if not isinstance(value['outfit'], str) or value['outfit'] not in _STORED_OUTFIT_IDS or value['piece'] not in PIECES:
        raise ValueError('Unknown wardrobe item.')
    if 'reset' in value:
        if set(value) != {'outfit', 'piece', 'reset'} or value['reset'] is not True:
            raise ValueError('Reset must be true and cannot include colors.')
        return dict(value)
    if set(value) - {'outfit', 'piece', *COLOR_SLOTS} or not any(s in value for s in COLOR_SLOTS):
        raise ValueError('Choose primary and/or secondary colors only.')
    result = {'outfit': value['outfit'], 'piece': value['piece']}
    for slot in COLOR_SLOTS:
        if slot in value:
            if not isinstance(value[slot], str) or not HEX.fullmatch(value[slot]):
                raise ValueError('Colors must be #RRGGBB, including the leading #.')
            result[slot] = value[slot].lower()
    return result


def _path(path):
    if path is not None: return Path(path)
    from .config import DATA
    return DATA / 'avatar_wardrobe.json'


def _maps(value):
    if not isinstance(value, dict): raise ValueError('Palette map must be an object.')
    result = {}
    for outfit, pieces in value.items():
        if outfit not in _STORED_OUTFIT_IDS or not isinstance(pieces, dict): raise ValueError('Unknown wardrobe item.')
        for piece, colors in pieces.items():
            if not isinstance(colors, dict) or set(colors) - set(COLOR_SLOTS): raise ValueError('Unknown color field.')
            clean = validate_palette({'outfit': outfit, 'piece': piece, **colors}) if isinstance(colors, dict) else None
            if clean is None or 'reset' in clean: raise ValueError('Invalid stored colors.')
            result.setdefault(outfit, {})[piece] = {s: clean[s] for s in COLOR_SLOTS if s in clean}
    return result


def load_wardrobe(path=None):
    default = {'version': 1, 'items': {'top': DEFAULT_OUTFIT, 'bottom': DEFAULT_OUTFIT}, 'palettes': {}, 'defaults': {}, 'recent': []}
    target = _path(path)
    try:
        if target.stat().st_size > 65536: return default
        value = json.loads(target.read_text(encoding='utf-8'))
        default['items'] = selection_parts(value['items'])
        default['palettes'] = _maps(value.get('palettes', {}))
        default['defaults'] = _maps(value.get('defaults', {}))
        for entry in value.get('recent', [])[-16:]:
            if not isinstance(entry, dict): continue
            change = validate_palette(entry['change']) if 'piece' in entry.get('change', {}) else selection_parts(entry['change'])
            default['recent'].append({'change': change, 'source': str(entry.get('source', 'user'))[:20], 'at': str(entry.get('at', ''))[:32]})
        return default
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError):
        return {'version': 1, 'items': {'top': DEFAULT_OUTFIT, 'bottom': DEFAULT_OUTFIT}, 'palettes': {}, 'defaults': {}, 'recent': []}


def _save(record, path, change=None, source='user'):
    if source not in {'user', 'reflection', 'avatar'}: raise ValueError('Invalid wardrobe source.')
    if change is not None:
        record['recent'] = (record['recent'] + [{'change': change, 'source': source, 'at': datetime.now(timezone.utc).isoformat()}])[-16:]
    from .config import atomic_json
    atomic_json(_path(path), record)
    return deepcopy(record)


def record_selection(value, path=None, source='user'):
    selected = selection_parts(value)
    with _LOCK:
        record = load_wardrobe(path)
        if record['items'] == selected: return record
        record['items'] = selected
        return _save(record, path, selected, source)


def record_palette(value, path=None, source='user'):
    clean = validate_palette(value)
    with _LOCK:
        record = load_wardrobe(path)
        previous = deepcopy(record['palettes'])
        outfit, piece = clean['outfit'], clean['piece']
        if clean.get('reset'):
            record['palettes'].get(outfit, {}).pop(piece, None)
            if not record['palettes'].get(outfit): record['palettes'].pop(outfit, None)
        else:
            record['palettes'].setdefault(outfit, {}).setdefault(piece, {}).update({s: clean[s] for s in COLOR_SLOTS if s in clean})
        if previous == record['palettes']: return record
        return _save(record, path, clean, source)


def record_defaults(value, path=None):
    clean = _maps(value)
    with _LOCK:
        record = load_wardrobe(path)
        if record['defaults'] == clean: return record
        record['defaults'] = clean
        return _save(record, path)


def wardrobe_context(path=None):
    record = load_wardrobe(path)
    current = deepcopy(record['defaults'])
    for outfit, pieces in record['palettes'].items():
        for piece, colors in pieces.items(): current.setdefault(outfit, {}).setdefault(piece, {}).update(colors)
    return {'items': record['items'], 'colors': current, 'overrides': record['palettes'], 'recent': record['recent'][-8:],
            'color_format': '#RRGGBB, full RGB gamut', 'designed_slot': 'Install via mini_task wardrobe_install; only installed pieces can be worn. Built-ins remain available.', 'choice': 'Choose from current context; keeping the current appearance or doing nothing is valid. No random choices are injected.'}
