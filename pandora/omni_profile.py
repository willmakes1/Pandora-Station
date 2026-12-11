"""Selectable local Omni trial; importing this module never loads a model."""
import re

PROVIDER = 'qwen3_omni'
MODEL_ID = 'qwen3-omni-30b-instruct'
MODEL_LABEL = 'Qwen3-Omni 30B-A3B Instruct · experimental'
PROFILE_NOTE = (
    'Experimental local Omni: Thinker handles reasoning and images; Talker produces speech. '
    'This legacy hardware profile requires an RTX 3060 for Thinker and GTX 1660 for Talker; '
    'it is not a general automatic device profile. Microphone transcription defaults to the '
    'previous cached Whisper on the speech GPU; Native Omni hearing remains selectable. '
    'Separate Kokoro and Studio voice models are not used. Their settings remain saved for switching back. '
    'Native speech uses an Omni voice, not the saved Studio voice, and plays after the text reply finishes. '
    'The local trial passed reasoning, tool output, speech, transcription and image understanding, '
    'but speed depends on hardware. This is image understanding, not image or video generation. '
    'Loading checks the local cache; selecting or saving this profile never downloads weights.'
)


def profile_overrides(devices=None):
    """Resolve the two approved cards by physical UUID, independent of order."""
    if devices is None:
        from .gpu_devices import gpu_inventory
        devices = gpu_inventory()
    from .gpu_devices import validate_selector

    def card(pattern, minimum_mib, label):
        candidates = [row for row in devices if re.search(pattern, str(row.get('name', '')), re.I)
                      and type(row.get('total_mib')) is int and row['total_mib'] >= minimum_mib]
        if len(candidates) != 1:
            raise ValueError('Omni profile needs one available ' + label + '; GPU assignments were not changed.')
        uuid = candidates[0].get('uuid')
        validate_selector(uuid)
        if not uuid.startswith('GPU-'):
            raise ValueError('Omni profile requires physical GPU identifiers.')
        return uuid

    reasoning = card(r'\bRTX\s*3060\b(?!\s*Ti\b)', 10 * 1024, 'RTX 3060 with 12 GB')
    speech = card(r'\bGTX\s*1660\b', 5 * 1024, 'GTX 1660 with 6 GB')
    if reasoning == speech:
        raise ValueError('Omni reasoning and speech require separate GPUs.')
    return {'agent_provider': PROVIDER, 'agent_model': MODEL_ID,
            'reasoning_gpu_device': reasoning, 'image_gpu_device': reasoning,
            'speech_gpu_device': speech, 'studio_gpu_device': speech,
            'share_reasoning_voice_gpu': False}
