"""Local, model-aware perception recommendations; never load or acquire weights.

Placement is an estimate, not an allocation guarantee. Runtime fit/resource checks
still apply. Explicit per-model choices take priority and are never substituted.
"""
from copy import deepcopy
import math

GEMMA_ID = 'gemma4-e2b-huihui-qat'
GOOGLE_GEMMA_ID = 'gemma4-e2b-google-qat'
GEMMA_IDS = (GOOGLE_GEMMA_ID, GEMMA_ID)
GIB = 1024 ** 3
MIB = 1024 ** 2
OBSERVER_CONTEXT = 65536
OBSERVER_PERFORMANCE_KEYS = ('visual_observer_image_tokens', 'visual_observer_max_tokens', 'visual_observer_threads')


def observer_performance(model_id, values=None, settings=None):
    """Validated observer-only knobs; legacy settings keep their existing defaults."""
    values, settings = values or {}, settings or {}
    defaults = dict(visual_observer_image_tokens=280 if model_id in GEMMA_IDS else 0,
                    visual_observer_max_tokens=settings.get('agent_max_tokens', 0),
                    visual_observer_threads=settings.get('agent_native_threads', 8))
    if type(defaults['visual_observer_threads']) is int:
        defaults['visual_observer_threads'] = min(32, defaults['visual_observer_threads'])
    result = {key: defaults[key] if values.get(key) is None else values[key] for key in OBSERVER_PERFORMANCE_KEYS}
    image = result['visual_observer_image_tokens']
    allowed = (70, 140, 280) if model_id in GEMMA_IDS else ((0, 70, 140, 280) if not model_id else (0,))
    if type(image) is not int or image not in allowed:
        raise ValueError('Observer image detail supports 70, 140 or 280 tokens for Gemma; other models use 0 (model default).')
    for key, low, high in (('visual_observer_max_tokens', 0, 65536), ('visual_observer_threads', 1, 32)):
        value = result[key]
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'{key} must be an integer from {low} to {high}.')
    return result


def observer_temperature(model_id, value=None):
    """Separate perception sampling; never inherit the main reasoner's temperature."""
    if value is None:
        return 0.99 if model_id in GEMMA_IDS else 0.0
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 2:
        raise ValueError('Observer temperature must be a finite number from 0 to 2.')
    return float(value)


def vision_model_key(settings):
    model = str(settings.get('agent_model') or '')
    return 'ollama:' + model if settings.get('agent_provider') == 'ollama' and not model.startswith('ollama:') else model


def local_vision_catalog(settings=None, cached_ids=None):
    """Stat/manifest discovery only: no Ollama probes, hash scans or downloads."""
    from .trial_models import trial_model_catalog
    rows = trial_model_catalog(settings, include_ollama=False)
    if cached_ids is not None:
        allowed = set(cached_ids) | set(GEMMA_IDS)
        rows = [row for row in rows if row['id'] in allowed]
    return rows


def _size(row):
    files = row.get('manifest_files') or {}
    if files:
        sizes = [item.get('bytes') for item in files.values()]
    else:
        sizes = [row.get('model_file', {}).get('bytes')]
        if row.get('projector_file'):
            sizes.append(row['projector_file'].get('bytes'))
    return sum(sizes) if sizes and all(type(n) is int and n > 0 for n in sizes) else None


def _result(model='', device='cpu', context=OBSERVER_CONTEXT, description='', temperature=None,
            performance=None, settings=None):
    return dict(visual_observer_model=model, visual_observer_device=device,
                visual_observer_context=context, description=description,
                visual_observer_temperature=observer_temperature(model, temperature),
                **observer_performance(model, performance, settings))


def controller_requires_observer(settings, model_ids):
    """A separate text controller needs the current image described as evidence."""
    if settings.get('agent_fcm_enabled') is not True:
        return False
    from .config import FCM_DEFAULTS
    controller = settings.get('agent_fcm_model', FCM_DEFAULTS['agent_fcm_model'])
    ids = (model_ids,) if isinstance(model_ids, str) else tuple(model_ids or ())
    return bool(ids) and any(identifier != controller for identifier in ids)


def native_observer_is_redundant(settings, model_ids, catalog, observer):
    """One native-vision reasoner already supplies the same model's perception."""
    ids = (model_ids,) if isinstance(model_ids, str) else tuple(model_ids or ())
    if controller_requires_observer(settings, ids):
        return False
    if not observer or ids != (observer,):
        return False
    row = next((row for row in catalog if isinstance(row, dict) and row.get('id') == observer), None)
    if row is not None:
        return bool(row.get('available', True) and row.get('native_vision', False))
    if observer == vision_model_key(settings):
        from .vision_messages import provider_supports_images
        return provider_supports_images(settings.get('agent_provider'), settings.get('agent_model'))
    return False


def _without_duplicate_observer(settings, ids, catalog, selection):
    if native_observer_is_redundant(settings, ids, catalog, selection['visual_observer_model']):
        return dict(selection, visual_observer_model='', description=(
            'Use the selected model’s native vision. The observer is the same model, '
            'so no second copy is loaded. Choose a different observer to use separate perception.'))
    return selection


def resolve_vision_defaults(settings, model_ids, catalog, devices):
    """Pure recommendation using supplied inventory; manual choices win.

    Shared-GPU eligibility uses full weights plus a conservative runtime/context
    allowance. Unknown sizes/service-owned placement are not guessed. A model's
    active allocation is not counted twice by using topology rather than live free
    memory; the loader remains responsible for checking current availability.
    """
    ids = (model_ids,) if isinstance(model_ids, str) else tuple(model_ids or ())
    controller_needs_text = controller_requires_observer(settings, ids)
    overrides = settings.get('visual_observer_overrides') or {}
    for identifier in ids:
        entry = overrides.get(identifier, {})
        if isinstance(entry, dict) and entry.get('mode') == 'manual':
            return _without_duplicate_observer(settings, ids, catalog,
                _result(entry.get('visual_observer_model', ''),
                        entry.get('visual_observer_device', 'cpu'),
                        entry.get('visual_observer_context', OBSERVER_CONTEXT),
                        'Separate vision observer: manual settings for this model.' if entry.get('visual_observer_model')
                        else 'No separate observer: use the selected model’s own capabilities.',
                        temperature=entry.get('visual_observer_temperature'), performance=entry, settings=settings))
    rows = {row['id']: row for row in catalog if isinstance(row, dict) and row.get('id')}
    selected = [rows.get(identifier) for identifier in ids]
    if len(ids) == 1 and ids[0] == vision_model_key(settings) and selected[0] is None:
        # Provider-specific native suites (for example Omni) need no extra
        # observer even when their cache is outside the generic GGUF catalog.
        from .vision_messages import provider_supports_images
        if provider_supports_images(settings.get('agent_provider'), settings.get('agent_model')):
            if not controller_needs_text:
                return _result(description='Use the selected model’s native vision; no extra observer is needed.', settings=settings)
            selected = [dict(id=ids[0], native_vision=True)]
    if not selected or any(row is None or not row.get('available', True) for row in selected):
        return _result(description='Select an available model to see its recommended vision setup.', settings=settings)
    if not controller_needs_text and all(row.get('native_vision', False) for row in selected):
        return _result(description='Use the selected model’s native vision; no extra observer is needed.', settings=settings)
    candidates = [row for row in rows.values() if row.get('available', True) and row.get('native_vision', False)]
    if not candidates:
        return _result(description='No cached vision observer is available. Choose or install one before using images.', settings=settings)
    observer = min(candidates, key=lambda row: (GEMMA_IDS.index(row['id']) if row['id'] in GEMMA_IDS else len(GEMMA_IDS),
                                               _size(row) or float('inf'), row['id']))
    observer_id, observer_size = observer['id'], _size(observer)
    selector = settings.get('reasoning_gpu_device', 'auto')
    ordered = sorted(devices, key=lambda row: (row.get('total_mib', 0), row.get('uuid', '')), reverse=True)
    primary = (ordered[0] if ordered else None) if selector == 'auto' else next(
        (row for row in ordered if row.get('uuid') == selector), None)
    # Ollama owns placement independently of Pandora's explicit CUDA pinning.
    service_owned = any(identifier.startswith('ollama:') for identifier in ids) or observer_id.startswith('ollama:')
    sizes = [_size(row) for row in selected]
    context = settings.get('agent_context', 65536)
    context = context if type(context) is int and context > 0 else 65536
    # Account for the larger observer window too. This is placement headroom,
    # not a model-specific KV prediction; the loader still checks actual memory.
    observer_context_allowance = max(0, OBSERVER_CONTEXT - 8192) * 16384
    runtime_allowance = 4 * GIB + max(0, context - 98304) * 32768 + observer_context_allowance
    if (primary and not service_owned and observer_size and all(sizes)
            and max(sizes) <= 4 * GIB
            and primary.get('total_mib', 0) * MIB >= max(sizes) + observer_size + runtime_allowance):
        return _result(observer_id, primary['uuid'], description=(
            f"Recommended: {observer.get('name', observer_id)} on {primary.get('name', 'the reasoning GPU')}, "
            'alongside the small reasoner. Runtime memory checks still apply.'), settings=settings)
    if observer_size and not service_owned:
        # Leave headroom for display and the observer's runtime reserve. In
        # particular, do not auto-select a 6 GiB display GPU for 4.1 GiB Gemma.
        for device in ordered:
            if primary and device['uuid'] == primary['uuid']:
                continue
            if device.get('total_mib', 0) * MIB >= observer_size + 2.25 * GIB + observer_context_allowance:
                return _result(observer_id, device['uuid'], description=(
                    f"Recommended: {observer.get('name', observer_id)} on {device.get('name', 'a separate GPU')} "
                    'to preserve reasoning memory.'), settings=settings)
    return _result(observer_id, 'cpu', description=(
        f"Recommended: {observer.get('name', observer_id)} on CPU; shared-GPU capacity or placement is unverified. "
        'You can select another device manually.'), settings=settings)


def resolve_settings_vision(settings, model_id=None):
    """Runtime entry point for general visual work, separate from pinned trials."""
    from .gpu_devices import gpu_inventory
    model_id = model_id or vision_model_key(settings)
    catalog = local_vision_catalog(settings)
    # Preserve older explicitly configured integrations until edited in the UI.
    if not settings.get('visual_observer_overrides') and settings.get('visual_observer_model'):
        return _without_duplicate_observer(settings, (model_id,), catalog,
            _result(settings['visual_observer_model'], settings.get('visual_observer_device', 'auto'),
                    settings.get('visual_observer_context', OBSERVER_CONTEXT), 'Existing explicit observer settings.',
                    temperature=settings.get('visual_observer_temperature'), performance=settings, settings=settings))
    return resolve_vision_defaults(settings, (model_id,), catalog, gpu_inventory())


def copy_overrides(value):
    """Validate persisted selections without accepting unrelated settings keys."""
    from .gpu_devices import validate_selector
    if not isinstance(value, dict):
        raise ValueError('Vision overrides must be a per-model mapping.')
    result = {}
    for key, entry in value.items():
        if not isinstance(key, str) or not key or not isinstance(entry, dict):
            raise ValueError('Invalid per-model vision override.')
        mode = entry.get('mode', 'auto')
        if mode == 'auto':
            continue
        if mode != 'manual' or not isinstance(entry.get('visual_observer_model', ''), str):
            raise ValueError('Invalid vision observer selection.')
        device = validate_selector(entry.get('visual_observer_device', 'cpu'))
        context = entry.get('visual_observer_context', OBSERVER_CONTEXT)
        if type(context) is not int or not 2048 <= context <= 131072:
            raise ValueError('Observer context must be between 2048 and 131072 tokens.')
        result[key] = dict(mode='manual', visual_observer_model=entry.get('visual_observer_model', ''),
                           visual_observer_device=device, visual_observer_context=context,
                           visual_observer_temperature=observer_temperature(entry.get('visual_observer_model', ''),
                                                                            entry.get('visual_observer_temperature')))
        checked = observer_performance(entry.get('visual_observer_model', ''), entry)
        # Keep missing legacy fields inheriting until the user saves a choice.
        result[key].update({name: checked[name] for name in OBSERVER_PERFORMANCE_KEYS if entry.get(name) is not None})
    return deepcopy(result)
