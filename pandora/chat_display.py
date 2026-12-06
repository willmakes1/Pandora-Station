"""Presentation budgets only. Never apply these to model context or stored work."""
MAX_VISIBLE_MESSAGES = 60
MAX_VISIBLE_CHARACTERS = 8000


def preview(text):
    text = str(text)
    if len(text) <= MAX_VISIBLE_CHARACTERS:
        return text
    marker = '\n\n… [display shortened] …\n\n'
    tail = 2000
    head = MAX_VISIBLE_CHARACTERS - len(marker) - tail
    return text[:head] + marker + text[-tail:]
