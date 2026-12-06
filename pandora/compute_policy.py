"""GPU sharing policy; physical device discovery is cached by gpu_devices."""


def devices_share_gpu(settings, first, second):
    keys = (first + '_gpu_device', second + '_gpu_device')
    # Legacy callers without assignments retain the conservative one-card rule.
    if not any(key in settings for key in keys):
        return True
    selectors = [settings.get(key, 'auto') for key in keys]
    selectors = [settings.get('speech_gpu_device', 'auto') if role == 'studio' and value == 'auto' else value
                 for role, value in zip((first, second), selectors)]
    if 'cpu' in selectors:
        return False
    from .gpu_devices import resolve_gpu
    try:
        a, b = (resolve_gpu(selector, role='speech' if role == 'studio' else role)
                for selector, role in zip(selectors, (first, second)))
        return bool(a and b and a['uuid'] == b['uuid'])
    except (ValueError, RuntimeError, OSError):
        # Invalid assignments must not accidentally bypass a memory reservation.
        return True


def reasoning_gpu_conflict(settings, *, image_priority=False, studio_active=False):
    return ((image_priority and devices_share_gpu(settings, 'reasoning', 'image')) or
            ((studio_active or studio_uses_gpu(settings)) and devices_share_gpu(settings, 'reasoning', 'studio')
             and not share_reasoning_voice(settings)))


def share_reasoning_voice(settings):
    # Only the cached llama server has automatic offload fitting in this app.
    return settings.get('agent_provider') == 'llama_cached' and settings.get('share_reasoning_voice_gpu') is True


def studio_uses_gpu(settings, *, audition=False):
    if not settings.get('speech_models_enabled', True):
        return False
    return (audition or settings.get('live_tts_model', 'kokoro') == 'studio') and str(
        settings.get('device', 'cpu')).startswith('cuda') and settings.get('tts_model') != 'kokoro'


def native_resides_on_gpu(client):
    if client is None:
        return False
    resident = getattr(client, 'resident_gpu_layers', None)
    return (resident > 0 if type(resident) is int else
            bool(client.options.get('gpu_layers', 0)))


def native_gpu_policy(settings, *, image_priority=False, studio_active=False):
    """Keep GPU speech exclusive; a CPU live voice leaves room for the reasoner.

    The native worker still measures actual free VRAM before and after loading.
    Configured layer count is retained when a Studio audition temporarily needs
    the GPU, so returning to fast conversation restores the requested offload.
    """
    protected = reasoning_gpu_conflict(settings, image_priority=image_priority, studio_active=studio_active)
    layers = 0 if protected or settings.get('reasoning_gpu_device') == 'cpu' else settings.get('agent_gpu_layers', 0)
    return {
        'gpu_layers': layers,
        'cpu_only': layers == 0,
        'gpu_reserve_mib': 5984 if protected else 1536,
        'gpu_min_free_mib': 512,
    }
