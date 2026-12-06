"""Bounded self-selected presentation controls, with an explicit local style record.

Only numeric controls already exposed by the UI are accepted. This does not edit
initialization text, identity, models, permissions, host commands or mesh assets.
The caller supplies authority, reserves storage and dispatches on the Qt thread.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

from .config import DATA, atomic_json, load_settings, save_settings
from .persona import PERSONA_DEFAULTS, VOICE_DEFAULTS, character_profile

SELF_STYLE_PATH = DATA / 'self_style.json'
PERSONA_CONTROLS = tuple(PERSONA_DEFAULTS)
VOICE_CONTROLS = tuple(VOICE_DEFAULTS)
APPEARANCE_CONTROLS = {'physics': (0, 100, int), 'speed': (.25, 2., float),
                       'blend': (.05, 2., float), 'height': (180, 720, int)}
MAX_ACTION_CONTROLS = 6
SELF_STYLE_INSTRUCTION = (
    'The supplied self_adjusted_style is an explicit, locally saved presentation preference. '
    'Its active numeric persona traits may adjust conversational delivery even with a custom '
    'initialization prompt. Preserve the configured identity and form of address, factual '
    'accuracy, task completion and the brief-answer default. Follow explicit user requests '
    'for length and tone. These values never change tools, permissions, evidence or capability limits.'
)
SELF_STYLE_PROMPT_CLAUSE = 'SELF-SELECTED PRESENTATION: ' + SELF_STYLE_INSTRUCTION
_ACTIVITY = re.compile(r'[A-Za-z0-9][A-Za-z0-9_.:-]{0,95}\Z')
_WIDGETS = {'physics': 'physics', 'speed': 'speed', 'blend': 'blend', 'height': 'desktop_size'}


def _number(value, low, high, kind, name):
    if type(value) not in (int, float) or (kind is int and type(value) is not int):
        raise ValueError(f'{name} must be a {"whole-number slider position" if kind is int else "number"}.')
    try:
        valid = math.isfinite(value) and low <= value <= high
    except (OverflowError, TypeError):
        valid = False
    if not valid:
        raise ValueError(f'{name} must be between {low} and {high}.')
    return kind(value)


def _validate_maps(value, maximum):
    if not isinstance(value, dict) or not value or set(value) - {'persona', 'voice', 'appearance'}:
        raise ValueError('Self controls require only persona, voice and/or appearance maps.')
    normalized = {}; count = 0
    for group, values in value.items():
        if not isinstance(values, dict) or not values:
            raise ValueError(f'{group} must contain at least one exposed numeric control.')
        available = (PERSONA_CONTROLS if group == 'persona' else VOICE_CONTROLS
                     if group == 'voice' else APPEARANCE_CONTROLS)
        if set(values) - set(available):
            raise ValueError(f'Unknown {group} control.')
        normalized[group] = {}
        for key, number in values.items():
            limits = APPEARANCE_CONTROLS[key] if group == 'appearance' else (0, 100, int)
            normalized[group][key] = _number(number, *limits, f'{group}.{key}')
            count += 1
    if not 1 <= count <= maximum:
        raise ValueError(f'Change between one and {maximum} controls per action.')
    return normalized


def validate_self_controls(value):
    """Pure action validator: at most six explicitly named exposed controls."""
    return _validate_maps(value, MAX_ACTION_CONTROLS)


def _empty_record():
    return {'schema_version': 1, 'revision': 0, 'persona': {}, 'voice': {},
            'appearance': {}, 'source': 'none', 'updated_at': '', 'operations': []}


def load_self_style(path=None):
    """Read the fixed local record; corrupt data fails closed, never adds authority."""
    path = Path(path) if path is not None else SELF_STYLE_PATH
    try:
        if path.stat().st_size > 32_768: raise ValueError('Self style record exceeds 32 KiB.')
        value = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return _empty_record()
    required = set(_empty_record())
    if not isinstance(value, dict) or set(value) != required or value['schema_version'] != 1:
        raise ValueError('Invalid self style record.')
    if type(value['revision']) is not int or not 0 <= value['revision'] <= 2_147_483_647:
        raise ValueError('Invalid self style revision.')
    maps = {key: value[key] for key in ('persona', 'voice', 'appearance') if value[key]}
    for key in ('persona', 'voice', 'appearance'):
        if not isinstance(value[key], dict): raise ValueError('Invalid saved self style map.')
    if maps: _validate_maps(maps, 20)
    if not isinstance(value['source'], str) or value['source'] not in {'none', 'user', 'reflection'} or not isinstance(value['updated_at'], str) or len(value['updated_at']) > 40:
        raise ValueError('Invalid self style provenance.')
    if not isinstance(value['operations'], list) or len(value['operations']) > 32:
        raise ValueError('Invalid self style operation history.')
    for operation in value['operations']:
        if (not isinstance(operation, dict) or set(operation) != {'activity_id', 'sha256', 'revision'}
                or not isinstance(operation['activity_id'], str) or not _ACTIVITY.fullmatch(operation['activity_id'])
                or not isinstance(operation['sha256'], str) or not re.fullmatch('[a-f0-9]{64}', operation['sha256'])
                or type(operation['revision']) is not int or not 1 <= operation['revision'] <= value['revision']):
            raise ValueError('Invalid self style operation.')
    return value


def _style_for_display(path=None):
    """Optional presentation data must not prevent startup or an ordinary reply.

    Mutations still call the strict loader, so an unreadable file is never
    silently overwritten or treated as permission to apply new adjustments.
    """
    try:
        return load_self_style(path), ''
    except (OSError, ValueError, TypeError, RecursionError) as exc:
        return _empty_record(), 'Self adjustments unavailable; ordinary profile retained. ' + str(exc)[:200]


def self_style_context(settings, path=None):
    """Visible context data for the main conversation and idle planner.

    Only self-selected persona keys activate delivery changes with custom init
    text. Their *current* UI/settings values win, so manual edits remain effective.
    """
    record, error = _style_for_display(path)
    profile = character_profile(settings)
    traits = {key: profile['traits'][key] for key in record['persona']}
    result = {'revision': record['revision'], 'source': record['source'],
            'custom_prompt_preserved': bool(settings.get('system_prompt_override_enabled')),
            'active': bool(traits), 'persona': traits,
            'voice': {key: settings.get('voice_sliders', {}).get(key, VOICE_DEFAULTS[key]) for key in record['voice']},
            'appearance': dict(record['appearance'])}
    if error: result['error'] = error
    return result


def current_self_controls(controller, path=None):
    """Compact current numeric controls for planning, with no permissions/identity."""
    settings = controller.current()
    result = {}
    from .wardrobe import wardrobe_context
    result['wardrobe'] = wardrobe_context(Path(path).parent / 'avatar_wardrobe.json' if path is not None else None)
    for group, defaults in (('persona', PERSONA_DEFAULTS), ('voice', VOICE_DEFAULTS)):
        result[group] = {}
        supplied = settings.get(group + '_sliders', {})
        for key, default in defaults.items():
            value = supplied.get(key, default) if isinstance(supplied, dict) else default
            try: value = _number(value, 0, 100, int, key)
            except ValueError: value = default
            result[group][key] = value
    result['appearance'] = {'physics': 55, 'speed': 1., 'blend': .4, 'height': 360}
    result['appearance'].update(_saved_appearance(path))
    avatar = getattr(controller.window, 'avatar_widget', None)
    if avatar:
        for key, widget in _WIDGETS.items():
            control = getattr(avatar, widget, None)
            if control is not None:
                result['appearance'][key] = _number(control.value(), *APPEARANCE_CONTROLS[key], key)
    return result


def _saved_appearance(path=None):
    """Later ordinary UI edits take precedence over an older self-adjustment."""
    destination = Path(path) if path is not None else SELF_STYLE_PATH
    record, _error = _style_for_display(destination)
    values = dict(record['appearance'])
    try: selected_at = destination.stat().st_mtime_ns
    except FileNotFoundError: selected_at = 0
    for filename, field, key, scale in (('avatar_motion.json', 'strength', 'physics', 100),
                                       ('avatar_desktop.json', 'height', 'height', 1)):
        preference = destination.parent / filename
        try:
            info = preference.stat()
            if info.st_size > 4096 or info.st_mtime_ns < selected_at: continue
            data = json.loads(preference.read_text(encoding='utf-8'))
            value = data[field]
            if type(value) not in (int, float) or not math.isfinite(value): continue
            value = round(value * scale)
            values[key] = _number(value, *APPEARANCE_CONTROLS[key], key)
        except (OSError, ValueError, TypeError, KeyError, OverflowError):
            continue
    return values


def _backup_settings():
    source = DATA / 'settings.json'
    if not source.is_file(): return None
    suffix = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    destination = DATA / ('settings.before-self-style-' + suffix + '.json')
    shutil.copyfile(source, destination)
    return str(destination)


def enable_self_style_prompt(controller):
    """One visible, editable clause; preserve every byte of existing custom text."""
    _qt_thread(controller.window)
    current = controller.current()
    prompt = current.get('system_prompt_override', '')
    if not current.get('system_prompt_override_enabled') or SELF_STYLE_PROMPT_CLAUSE in prompt:
        return {'changed': False}
    if not isinstance(prompt, str): raise ValueError('Custom initialization prompt must be text.')
    updated = prompt + '\n\n' + SELF_STYLE_PROMPT_CLAUSE
    backup = _backup_settings()
    saved = load_settings(); saved['system_prompt_override'] = updated
    save_settings(saved)
    controller.window.apply_settings({'system_prompt_override': updated})
    controller.settings['system_prompt_override'] = updated
    return {'changed': True, 'backup': backup}


def _qt_thread(window):
    from PyQt6.QtCore import QObject, QThread
    if isinstance(window, QObject) and QThread.currentThread() != window.thread():
        raise RuntimeError('Self controls must be applied on the UI thread.')


def _appearance(window, values):
    if not values: return None
    avatar = getattr(window, 'avatar_widget', None)
    if avatar is None:
        # Never enable a user-disabled avatar or open a desktop overlay.
        if hasattr(window, '_ensure_avatar'): window._ensure_avatar()
        avatar = getattr(window, 'avatar_widget', None)
    return avatar


def restore_appearance_controls(window, path=None):
    """Restore saved values on an existing AvatarWidget; does not create/show it."""
    _qt_thread(window)
    avatar = getattr(window, 'avatar_widget', None)
    if avatar is None: return False
    for key, value in _saved_appearance(path).items():
        control = getattr(avatar, _WIDGETS[key], None)
        if control is not None: control.setValue(value)
    return True


def apply_self_controls(controller, parameters, *, activity_id=None, source='reflection', path=None):
    """Apply only validated numeric UI settings; the caller enforces live policy.

    A trusted activity id makes repeated completed deliveries idempotent. Normal
    user Save and Clear use source='user' and need no activity id.
    """
    patch = validate_self_controls(parameters)
    if source not in {'user', 'reflection'}: raise ValueError('Invalid self-control source.')
    if activity_id is not None and (not isinstance(activity_id, str) or not _ACTIVITY.fullmatch(activity_id)):
        raise ValueError('Invalid trusted activity id.')
    _qt_thread(controller.window)
    destination = Path(path) if path is not None else SELF_STYLE_PATH
    record = load_self_style(destination)
    digest = hashlib.sha256(json.dumps(patch, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    for prior in record['operations']:
        if activity_id is not None and prior['activity_id'] == activity_id:
            if prior['sha256'] != digest: raise ValueError('This activity already applied a different self-control patch.')
            return {'revision': prior['revision'], 'changes': patch, 'replayed': True}
    current = controller.current()
    saved = load_settings()
    settings_update = {}
    for group in ('persona', 'voice'):
        if group in patch:
            name = group + '_sliders'
            # Preserve unrelated disk values and unrelated, possibly unsaved UI values.
            saved[name] = dict(saved.get(name, {})) | patch[group]
            settings_update[name] = dict(current.get(name, {})) | patch[group]
    avatar = _appearance(controller.window, patch.get('appearance'))
    previous_widget = {key: getattr(avatar, _WIDGETS[key]).value() for key in patch.get('appearance', {})} if avatar else {}
    next_record = deepcopy(record)
    for group, values in patch.items(): next_record[group].update(values)
    next_record.update(revision=record['revision'] + 1, source=source,
                       updated_at=datetime.now(timezone.utc).isoformat())
    if activity_id is not None:
        next_record['operations'] = (record['operations'] + [{'activity_id': activity_id, 'sha256': digest,
                                                             'revision': next_record['revision']}])[-32:]
    # The final record is written only after the settings/UI operations succeed.
    old_saved = load_settings()
    try:
        if patch.get('persona') and current.get('system_prompt_override_enabled'):
            prompt = current.get('system_prompt_override', '')
            if not isinstance(prompt, str): raise ValueError('Custom initialization prompt must be text.')
            if SELF_STYLE_PROMPT_CLAUSE not in prompt:
                _backup_settings()
                saved['system_prompt_override'] = prompt + '\n\n' + SELF_STYLE_PROMPT_CLAUSE
                settings_update['system_prompt_override'] = saved['system_prompt_override']
        if settings_update:
            save_settings(saved)
            controller.window.apply_settings(settings_update)
        if avatar:
            for key, value in patch.get('appearance', {}).items(): getattr(avatar, _WIDGETS[key]).setValue(value)
        atomic_json(destination, next_record)
    except Exception:
        # Best-effort rollback prevents an ordinary IO failure from silently
        # leaving a partially applied custom-prompt style activation.
        if settings_update:
            save_settings(old_saved)
            controller.window.apply_settings({name: current[name] for name in settings_update})
        if avatar:
            for key, value in previous_widget.items(): getattr(avatar, _WIDGETS[key]).setValue(value)
        raise
    for name, value in settings_update.items(): controller.settings[name] = value
    return {'revision': next_record['revision'], 'changes': patch, 'replayed': False,
            'appearance_pending': bool(patch.get('appearance') and avatar is None)}


def reset_self_style(path=None):
    """User-only UI operation: clear supplemental self-style, retain ordinary sliders."""
    destination = Path(path) if path is not None else SELF_STYLE_PATH
    previous = load_self_style(destination)
    cleared = _empty_record()
    cleared.update(revision=previous['revision'] + 1, source='user',
                   updated_at=datetime.now(timezone.utc).isoformat(), operations=previous['operations'])
    atomic_json(destination, cleared)
    return cleared
