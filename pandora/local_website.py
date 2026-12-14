"""Explicit presentation requests for generated project sites and legacy HTML."""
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
        'For generated website content, edit the project’s website-outbox manifest and preserve its stable id. '
        'For a portfolio, create useful work first: source, a render or screenshot where relevant, editable artifacts '
        'and actual verification evidence. Read back the manifest and check linked files exist. '
        'Only edit legacy HTML when the user explicitly targets that file or a separately authored website. '
        'A successful save is not a quality review. Describe unfinished work honestly; no public site is created.'
    )

