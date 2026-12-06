"""Explicit local session commands, shared by the controller and its controls."""
from __future__ import annotations

import re


_DEACTIVATE = re.compile(r"\s*harley[\s,;:.!?\-\u2013\u2014]+deactivate[.!?]*\s*", re.IGNORECASE)
_CREATE_IMAGE = re.compile(r"\s*harley[\s,;:.!?\-\u2013\u2014]+create\s+an\s+image[.!?]*\s*", re.IGNORECASE)
_CONTROL_START = re.compile(r"\s*harley[\s,;:.!?\-\u2013\u2014]+(?:take\s+control|control\s+the\s+browser)[.!?]*\s*", re.IGNORECASE)
_CONTROL_STOP = re.compile(r"\s*(?:harley[\s,;:.!?\-\u2013\u2014]+)?(?:stop\s+(?:browser\s+)?control|release\s+control|stop\s+controlling)[.!?]*\s*", re.IGNORECASE)


def is_deactivate_command(text: object) -> bool:
    """Match only the complete command, never a quotation or embedded request."""
    return isinstance(text, str) and _DEACTIVATE.fullmatch(text) is not None


def is_create_image_command(text: object) -> bool:
    return isinstance(text, str) and _CREATE_IMAGE.fullmatch(text) is not None


def desktop_control_command(text: object) -> str:
    if not isinstance(text, str):
        return ''
    if _CONTROL_START.fullmatch(text):
        return 'start'
    if _CONTROL_STOP.fullmatch(text):
        return 'stop'
    return ''
