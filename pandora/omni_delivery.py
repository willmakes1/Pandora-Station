"""Deterministic presentation hints for native Omni speech, not emotion controls."""
SPEAKERS = ('Chelsie', 'Ethan', 'Aiden')
STYLES = ('auto', 'neutral', 'warm', 'cheerful', 'calm', 'serious', 'gentle')


def speech_options(settings, state=None):
    speaker = settings.get('omni_speaker', 'Chelsie')
    requested = settings.get('omni_speech_style', 'auto')
    if speaker not in SPEAKERS or requested not in STYLES:
        raise ValueError('Choose a supported Omni speaker and delivery style.')
    if requested == 'auto':
        state = state if isinstance(state, dict) else {}
        style = {'calm': 'calm', 'bright': 'cheerful', 'playful': 'warm',
                 'focused': 'serious', 'concerned': 'gentle', 'subdued': 'gentle'}.get(state.get('mood'), 'neutral')
    else:
        style = requested
    # The voice identity stays selected by the user. Only a bounded delivery
    # hint follows the existing presentation state; no random changes/inference.
    return {'speaker': speaker, 'speech_style': style}
