"""Foreground edits of Harley's canonical local websites."""
import re


SITE_PATH = 'harley-site/index.html'

_EDIT = re.compile(
    r"^(?:(?:please|just)\s+)*(?:(?:could|can|would)\s+you\s+|how about you\s+|"
    r"i(?:['’]d like| would like| want) you to\s+)?"
    r"(?:update|improve|revise|edit|redesign|polish|remove|change|take out|"
    r"focus on (?:improving|updating)|make (?:\w+\s+){0,3}(?:improvements|changes))\b", re.I)
_TARGET = re.compile(
    r"\b(?:your|harley['’]s|the local|the existing)\s+(?:local\s+)?(?:website|site)\b"
    r"|\bharley-site/index\.html\b|\bharley-ai\.com\b", re.I)
_NO_WRITE = re.compile(
    r"\b(?:only|just)\s+(?:plan|suggest|describe|review|explain)\b"
    r"|\b(?:without|do not|don't|don’t|never)\s+(?:actually\s+)?"
    r"(?:edit(?:ing)?|writ(?:e|ing)|sav(?:e|ing)|chang(?:e|ing)|modify(?:ing)?)\s+"
    r"(?:any files|index\.html|(?:the|this)\s+(?:file|html|page|website)\b(?!\s+content))", re.I)


def is_website_edit_request(request):
    text = ' '.join(request.split())
    return bool(_EDIT.match(text) and _TARGET.search(text) and not _NO_WRITE.search(text))


def website_task_context(request):
    if not is_website_edit_request(request):
        return ''
    from .website_catalog import context
    return context() + '\n' + (
        'Local website work: use the normal tools to inspect, create, edit and verify actual files. '
        'The previously used entry is /work/harley-site/index.html; list/read to confirm its current contents. '
        'Keep existing useful content. For a portfolio, build useful work first: source, a render or screenshot, '
        'an editable artifact where relevant, and actual verification evidence. Relative local assets and CSS '
        'can be separate files. For binary images/models, build a self-contained project folder under /data '
        'with its own index.html and relative image links, viewable through VM Files > Data > Open site preview. '
        'Use paged reads and targeted edits for large projects instead of rewriting or shortening the entire site. '
        'Read back edited files and check referenced assets exist. A successful save is not a quality review. '
        'Describe what was checked and any unfinished work. Local preview does not publish a website.'
    )

