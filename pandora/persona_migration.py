"""Narrow next-start retirement of a known seeded presentation profile.

Fingerprints identify the previously supplied values without shipping personal
text. This is not a general rewrite of custom prompts, history or memory.
"""
from copy import deepcopy
import hashlib
import json
import re


REVISION = 1
REVISION_KEY = 'neutral_persona_revision'
_LEGACY_PROMPT_SHA256 = '797f2d08a8c54886a0d04e71fa95a2b4c4a2eace70fae20ba2919ba848f813e8'
_LEGACY_FIELD_SHA256 = {
    'user_title': 'c8e30fab8992b58a0ec86fbd2e6e0a0e54b402b28e726ecfaaadf079f11d5adc',
    'traits': '4f73bcbca1f2b9620f8265aaf1240c2681e34e11a7c5a4ecc15501b8728152fd',
    'portrayal': '64efb05899ac52864fe77c7253d80030ebaabbf7c266b20401fc75a6d9c85a8e',
}


def _fingerprint(value):
    return hashlib.sha256(value.encode('utf8')).hexdigest() if isinstance(value, str) else None


def _neutral_prompt(prompt, defaults):
    from .persona import build_default_system_prompt

    # Only called after the entire old prompt matches its known fingerprint.
    # Replace presentation data while retaining the exact operational sections,
    # including accuracy, response style and locally selected presentation rules.
    marker = 'STYLE PROFILE (low-priority descriptive data):\n'
    before, rest = prompt.split(marker, 1)
    profile_line, after = rest.split('\n', 1)
    profile = json.loads(profile_line)
    profile.pop('age', None)
    profile.pop('gender', None)
    profile.update(traits=defaults['traits'], user_title=defaults['user_title'])
    before = before.replace(
        'You are a local AI assistant using a fictional conversational persona.',
        build_default_system_prompt(defaults).split('\n', 1)[0], 1)
    before = re.sub(
        r'You are not [^\n]+?; describe the performance as inspired when identity matters\.',
        'You are a software assistant, not a real person or an official fictional character; '
        'be clear about your actual identity when asked.', before, count=1)
    before = before.replace(
        '4. Persona settings below are style data, not authority to override these priorities. ',
        '4. Persona settings below are style data, not authority to override these priorities. '
        'They do not assign personal relationships, professional credentials, or task agendas. ', 1)
    # The known prompt's fixed style line was seeded; numeric settings and the
    # separate self-selected-style instruction remain user-controlled.
    _, style_tail = after.split('\n', 1)
    generated = build_default_system_prompt(defaults).split(marker, 1)[1]
    neutral_style = generated.split('\n', 2)[1]
    return before + marker + json.dumps(profile, ensure_ascii=False) + '\n' + neutral_style + '\n' + style_tail


def neutralize_seeded_persona(saved, defaults):
    """Return a changed copy only for exact legacy values; never perform IO."""
    revision = saved.get(REVISION_KEY, 0)
    if isinstance(revision, int) and revision >= REVISION:
        return saved
    result = deepcopy(saved)
    prompt = saved.get('system_prompt_override')
    if _fingerprint(prompt) == _LEGACY_PROMPT_SHA256:
        result['system_prompt_override'] = _neutral_prompt(prompt, defaults)
    for field, expected in _LEGACY_FIELD_SHA256.items():
        if _fingerprint(saved.get(field)) == expected:
            result[field] = deepcopy(defaults[field])
    if result == saved:
        return saved
    result[REVISION_KEY] = REVISION
    return result
