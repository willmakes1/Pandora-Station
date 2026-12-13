"""Agenda storage bounds, separate from concise writing and prompt budgets."""
from .limits_policy import limit_value

PREFERRED_AGENDA_CHARS = 2000
MAX_AGENDA_CHARS = 65_536
# JSON can spell one Unicode character as a surrogate pair (12 ASCII bytes).
# Leave room for the short reason, evidence IDs and framing as well.
MAX_GOAL_DECISION_JSON_CHARS = 12 * MAX_AGENDA_CHARS + 8192
MAX_GOAL_ASSESSMENT_JSON_CHARS = 2 * MAX_GOAL_DECISION_JSON_CHARS + 8192


def validate_agenda_text(value):
    """Accept the complete text or reject it; never truncate requirements."""
    maximum = limit_value('agenda_chars')
    if not isinstance(value, str) or maximum is not None and len(value) > maximum:
        raise ValueError(f'Agenda must be text within its configured character limit ({maximum}).')
    if any(ord(char) < 32 and char not in '\n\r\t' for char in value):
        raise ValueError('Agenda contains an invalid control character.')
    return value
