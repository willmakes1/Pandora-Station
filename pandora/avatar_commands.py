"""Bounded presentation commands. Model output never becomes executable code."""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from .wardrobe import OUTFIT_IDS

CLIPS = ("idle", "walk", "wave", "talk")
# Retired bundled demos must not reappear through an old GLB or manifest.
# Newly authored clips with their own names remain supported.
RETIRED_BUILTIN_CLIPS = frozenset((
    "hip_sway", "shoulder_shimmy",
    "playful_strut", "step_touch", "body_sway", "jazz_turn", "hair_flick",
    "confident_pose", "side_groove", "playful_spin", "twerk",
))
OUTFITS = OUTFIT_IDS
WARDROBE_TOOL_CONTRACT = (
    'Current wardrobe command schema: <avatar>{"outfit":"ID"}</avatar>. '
    'Allowed IDs: ' + ', '.join(OUTFITS) + '. '
    'This current list supersedes older wardrobe lists in the editable character instruction. '
    'A change uses the built-in offscreen change and return sequence.'
    ' Mix items with <avatar>{"wardrobe":{"top":"storybook","bottom":"modern"}}</avatar>. '
    'Recolor one item with <avatar>{"palette":{"outfit":"modern","piece":"top","primary":"#4169e1","secondary":"#ff3366"}}</avatar>; '
    'use any #RRGGBB colors in available primary/secondary slots, or {"outfit":"modern","piece":"top","reset":true} to restore authored colors. '
    'Preserve patterns and choose from context; keeping current colors or doing nothing is valid.'
)
DEFAULT_AVATAR_INSTRUCTION = (
    "You may accompany a response with one optional character animation, using exactly "
    '<avatar>{"clip":"wave","duration":3,"blend":0.4,"speed":1}</avatar>. '
    "Place the tag after the spoken answer so speech can begin without waiting for animation metadata. "
    "Use the current authored clips listed in tool context; avatar_behaviors discovers new motions and expressions. "
    "Choose a gesture only when it suits the conversation or the user asks for movement. "
    "For walking, include x and z target coordinates between -2 and 2, for example "
    '<avatar>{"clip":"walk","x":-1,"z":0,"duration":4}</avatar>. '
    "Duration is at least 0.25 seconds (full-length custom dances are supported), speed 0.25–2, and blend 0.05–2 seconds. "
    "These are presentation requests only; they cannot run code or perform system actions. "
    'To change the built-in wardrobe, use <avatar>{"outfit":"modern"}</avatar> or '
    '<avatar>{"outfit":"storybook"}</avatar>. Built-in outfit IDs are storybook and modern; designed requires a compatible wardrobe install; '
    'the character walks offscreen before changing and returns. '
    "Do not speak the tag or claim that an animation proves a real emotion. "
    "Keep your answer accurate and useful; the character performance must not change facts."
)


def current_wardrobe_instruction():
    # Keep startup small. Detailed schemas, implementation facts and current
    # palette/history are topic-retrieved local knowledge, not an always-on dump.
    return ('Current wardrobe IDs: '+', '.join(OUTFITS)+'. '
            'Top/bottom mixing and clothing colors are available. Discover editable motions, expressions and emotion presets with avatar_behaviors; choose from conversation/state. Relevant local context supplies detailed schemas.')


def available_clips(manifest: Path | None = None) -> tuple[str, ...]:
    """Explicit local manifest is the extension point for additional authored clips."""
    if manifest is None:
        from .avatar_behaviors import clip_names
        try: return clip_names()
        except (OSError, ValueError, TypeError): return CLIPS
    path = manifest or Path(__file__).resolve().parents[1] / "assets/avatar/harley/animation_manifest.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        entries = data.get("animations", data.get("clips", []))
        names = entries.keys() if isinstance(entries, dict) else (
            item if isinstance(item, str) else item.get("id", item.get("name", ""))
            for item in entries
        )
        extra = [name for name in names if isinstance(name, str) and name not in RETIRED_BUILTIN_CLIPS
                 and re.fullmatch(r"[a-z][a-z0-9_]{0,63}", name)]
        return tuple(dict.fromkeys((*CLIPS, *extra[:100])))
    except (OSError, ValueError, TypeError, AttributeError):
        return CLIPS


def validate_command(value: object, clips: tuple[str, ...] | None = None) -> dict | None:
    if isinstance(value, dict) and set(value) in ({'wardrobe'}, {'palette'}):
        from .wardrobe import selection_parts, validate_palette
        try:
            return {'wardrobe': selection_parts(value['wardrobe'])} if 'wardrobe' in value else {'palette': validate_palette(value['palette'])}
        except (ValueError, TypeError): return None
    if isinstance(value, dict) and set(value) == {"outfit"}:
        return {"outfit": value["outfit"]} if isinstance(value["outfit"], str) and value["outfit"] in OUTFITS else None
    if isinstance(value,dict) and 'expression' in value:
        from .avatar_behaviors import validate
        try: validate({k:v for k,v in value.items() if k not in {'x','z'}})
        except (ValueError, TypeError, KeyError): return None
        base={k:v for k,v in value.items() if k!='expression'}
        if 'clip' not in base: base['clip']='idle'
        clean=validate_command(base, clips)
        if clean is not None:
            clean['expression']=value['expression']
            if 'clip' not in value: clean.pop('clip')
        return clean
    if not isinstance(value, dict) or set(value) - {"clip", "duration", "blend", "speed", "x", "z", "loop"}:
        return None
    if (not isinstance(value.get("clip"), str) or value["clip"] in RETIRED_BUILTIN_CLIPS
            or value["clip"] not in (clips or available_clips())):
        return None
    result = {"clip": value["clip"]}
    if 'loop' in value:
        if type(value['loop']) is not bool: return None
        result['loop']=value['loop']
    for name, default, low, high in (
        ("duration", 4.0, .25, 2**31-1), ("blend", .4, .05, 2.0),
        ("speed", 1.0, .25, 2.0), ("x", None, -2.0, 2.0), ("z", None, -2.0, 2.0),
    ):
        number = value.get(name, default)
        if number is None and name not in value:
            continue
        if isinstance(number, bool) or not isinstance(number, (int, float)):
            return None
        try:
            number = float(number)
        except (ValueError, OverflowError):
            return None
        if not math.isfinite(number):
            return None
        result[name] = min(high, max(low, number))
    return result


class AvatarStreamFilter:
    """Remove command markup before text reaches either the transcript or TTS.

    Handles arbitrary token boundaries. Malformed/incomplete tags are discarded,
    with a bounded buffer even when a model never closes a tag.
    """
    OPEN = "<avatar>"
    CLOSE = "</avatar>"

    def __init__(self, enabled: bool = True, max_commands: int = 4):
        self.enabled = enabled
        self.max_commands = max(0, min(4, max_commands))
        self.clips = available_clips()
        self.pending = ""
        self.inside = False
        self.payload = ""
        self.overflow = False
        self.count = 0

    @staticmethod
    def _prefix_tail(text: str, marker: str) -> int:
        for size in range(min(len(text), len(marker) - 1), 0, -1):
            if text.endswith(marker[:size]):
                return size
        return 0

    def feed(self, text: str) -> tuple[str, list[dict]]:
        self.pending += str(text)
        visible, commands = [], []
        while self.pending:
            marker = self.CLOSE if self.inside else self.OPEN
            index = self.pending.find(marker)
            if not self.inside:
                closing = self.pending.find(self.CLOSE)
                if closing >= 0 and (index < 0 or closing < index):
                    visible.append(self.pending[:closing])
                    self.pending = self.pending[closing + len(self.CLOSE):]
                    continue
            if index < 0:
                keep = self._prefix_tail(self.pending, marker)
                if not self.inside:
                    keep = max(keep, self._prefix_tail(self.pending, self.CLOSE))
                part = self.pending[:-keep] if keep else self.pending
                self.pending = self.pending[-keep:] if keep else ""
            else:
                part, self.pending = self.pending[:index], self.pending[index + len(marker):]
            if self.inside:
                if not self.overflow:
                    self.payload += part
                    if len(self.payload) > 2048:
                        self.payload, self.overflow = "", True
            else:
                visible.append(part)
            if index < 0:
                break
            if self.inside:
                if self.enabled and not self.overflow and self.count < self.max_commands:
                    try:
                        command = validate_command(json.loads(self.payload), self.clips)
                    except (ValueError, RecursionError):
                        command = None
                    if command:
                        commands.append(command)
                        self.count += 1
                self.payload, self.overflow, self.inside = "", False, False
            else:
                self.inside = True
        return "".join(visible), commands

    def finish(self) -> tuple[str, list[dict]]:
        # A dangling opening-prefix is also hidden; ordinary comparisons still pass.
        visible = "" if self.inside or self.OPEN.startswith(self.pending) or self.CLOSE.startswith(self.pending) else self.pending
        self.pending, self.payload, self.inside, self.overflow = "", "", False, False
        return visible, []
