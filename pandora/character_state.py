"""Deterministic presentation state; no feelings, factual beliefs, or model calls."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import threading

from .config import DATA, atomic_json

STATE_PATH = DATA / "memory/character_state.json"
MOODS = ("calm", "bright", "playful", "focused", "concerned", "subdued")
EVENTS = frozenset({"user_message", "assistant_reply", "success", "error", "idle",
                    "listening", "thinking", "speaking"})
NUMERIC_FIELDS = ("valence", "arousal", "energy", "engagement", "curiosity",
                  "confidence", "frustration", "affinity", "patience")
DEFAULT_STATE = {"schema_version": 2, "mood": "calm", "valence": .2,
                 "arousal": .35, "energy": .65, "engagement": .6,
                 "curiosity": .6, "confidence": .55, "frustration": .1,
                 "affinity": .5, "patience": .7,
                 "frozen": False, "last_event": "idle", "updated_at": None}
_LOCKS = {}
_LOCKS_LOCK = threading.RLock()


class CharacterStateError(RuntimeError):
    pass


def _number(name, value):
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number.")
    try:
        numeric = float(value)
    except OverflowError as exc:
        raise ValueError(f"{name} must be a finite number.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be a finite number.")
    low = -1.0 if name == "valence" else 0.0
    return round(max(low, min(1.0, numeric)), 6)


class CharacterState:
    """Small atomic local state file. Construction and default reads do not write."""
    def __init__(self, path=None):
        self.path = Path(path or STATE_PATH).expanduser().resolve()
        key = os.path.normcase(str(self.path))
        with _LOCKS_LOCK:
            self._lock = _LOCKS.setdefault(key, threading.RLock())

    def _read(self):
        if not self.path.exists():
            return dict(DEFAULT_STATE)
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(value, dict) or value.get("schema_version") not in (1, 2):
                raise ValueError("Unsupported character-state file.")
            state = dict(DEFAULT_STATE)
            for name in NUMERIC_FIELDS:
                state[name] = _number(name, value.get(name, state[name]))
            if value.get("mood", "calm") not in MOODS or type(value.get("frozen", False)) is not bool:
                raise ValueError("Invalid mood or frozen flag.")
            if value.get("last_event", "idle") not in EVENTS | {"manual", "reset", "reflection", "decay"}:
                raise ValueError("Invalid state event.")
            state.update(mood=value.get("mood", "calm"), frozen=value.get("frozen", False),
                         last_event=value.get("last_event", "idle"), updated_at=value.get("updated_at"))
            return state
        except (OSError, ValueError, TypeError) as exc:
            raise CharacterStateError("Local character state could not be read; reset it explicitly to replace it.") from exc

    @staticmethod
    def _view(state):
        expressions = {"calm": "relaxed", "bright": "smile", "playful": "playful_smile",
                       "focused": "attentive", "concerned": "soft_concern", "subdued": "gentle"}
        return dict(state, simulated=True, influence="presentation_only",
                    style_hint={"tone": state["mood"], "delivery_energy": state["energy"],
                                "engagement": state["engagement"], "curiosity": state["curiosity"],
                                "presentation_confidence": state["confidence"],
                                "patience": state["patience"]},
                    animation_hints={"expression": expressions[state["mood"]],
                                     "motion_energy": state["arousal"],
                                     "attention": state["engagement"], "activity": state["last_event"]})

    def snapshot(self):
        with self._lock:
            return self._view(self._read())

    def _write(self, state):
        state["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="microseconds")
        atomic_json(self.path, state)
        return self._view(state)

    def set_values(self, **values):
        if set(values) - {"mood", *NUMERIC_FIELDS}:
            raise ValueError("Only presentation mood and numeric state fields can be adjusted.")
        checked = {name: _number(name, value) for name, value in values.items() if name != "mood"}
        if "mood" in values:
            if values["mood"] not in MOODS:
                raise ValueError("Unknown presentation mood.")
            checked["mood"] = values["mood"]
        with self._lock:
            state = self._read() | checked
            state["last_event"] = "manual"
            return self._write(state)

    def set_frozen(self, frozen):
        if type(frozen) is not bool:
            raise ValueError("Frozen must be true or false.")
        with self._lock:
            state = self._read()
            state["frozen"] = frozen
            return self._write(state)

    def reset(self):
        with self._lock:
            return self._write(dict(DEFAULT_STATE, last_event="reset"))

    def decay(self, elapsed_seconds):
        """Explicit time advancement; snapshots never write or silently advance state."""
        if type(elapsed_seconds) not in (int, float) or not math.isfinite(elapsed_seconds) or elapsed_seconds < 0:
            raise ValueError("Elapsed seconds must be finite and nonnegative.")
        with self._lock:
            state = self._read()
            if state["frozen"] or elapsed_seconds == 0:
                return self._view(state)
            keep = math.exp(-min(elapsed_seconds, 86400) / 1800)
            for name in NUMERIC_FIELDS:
                state[name] = _number(name, DEFAULT_STATE[name] + (state[name] - DEFAULT_STATE[name]) * keep)
            if elapsed_seconds >= 1800:
                state["mood"] = "calm"
            state["last_event"] = "decay"
            return self._write(state)

    def appraise(self, deltas):
        """Apply a small simulated appraisal, never factual certainty or a user belief."""
        if not isinstance(deltas, dict) or set(deltas) - set(NUMERIC_FIELDS):
            raise ValueError("Appraisal contains unknown state fields.")
        for name, value in deltas.items():
            if type(value) not in (int, float) or not math.isfinite(value) or not -.08 <= value <= .08:
                raise ValueError("Appraisal changes must be finite numbers between -.08 and .08.")
        with self._lock:
            state = self._read()
            if state["frozen"] or not deltas:
                return self._view(state)
            for name, value in deltas.items():
                state[name] = _number(name, state[name] + value)
            state["last_event"] = "reflection"
            return self._write(state)

    def update(self, event, text=""):
        if event not in EVENTS:
            raise ValueError("Unknown character-state event.")
        if not isinstance(text, str):
            raise ValueError("Tone input must be text.")
        # Tone detection is deliberately modest and inspectable. Text is never persisted here.
        words = set(re.findall(r"[^\W_]+", text[:8192].casefold()))
        with self._lock:
            state = self._read()
            if state["frozen"]:
                return self._view(state)
            for name in NUMERIC_FIELDS:
                state[name] = state[name] * .94 + DEFAULT_STATE[name] * .06
            if event == "user_message":
                state["engagement"] += .08
                state["curiosity"] += .035
                state["affinity"] += .01
                if words & {"sad", "upset", "frustrated", "angry", "worried", "sorry"}:
                    state.update(mood="concerned", valence=state["valence"] - .12,
                                 arousal=state["arousal"] - .04)
                elif words & {"thanks", "thank", "great", "excellent", "happy", "wonderful"}:
                    state.update(mood="bright", valence=state["valence"] + .12,
                                 energy=state["energy"] + .04)
                elif words & {"joke", "funny", "playful", "laugh"}:
                    state.update(mood="playful", valence=state["valence"] + .06,
                                 arousal=state["arousal"] + .08)
                elif words & {"calculate", "verify", "accurate", "carefully", "serious", "debug"}:
                    state.update(mood="focused", arousal=state["arousal"] - .03)
            elif event == "success":
                state.update(mood="bright", valence=state["valence"] + .08)
                state["confidence"] += .04
                state["frustration"] -= .035
            elif event == "error":
                state.update(mood="focused", arousal=state["arousal"] - .05)
                state["confidence"] -= .035
                state["frustration"] += .04
                state["patience"] += .015
            elif event in {"thinking", "listening"}:
                state.update(mood="focused", engagement=state["engagement"] + .04)
            elif event == "idle":
                state.update(mood="calm", arousal=state["arousal"] - .04,
                             engagement=state["engagement"] - .03)
            elif event in {"speaking", "assistant_reply"}:
                state["arousal"] += .03
                state["energy"] -= .015
            for name in NUMERIC_FIELDS:
                state[name] = _number(name, state[name])
            state["last_event"] = event
            return self._write(state)
