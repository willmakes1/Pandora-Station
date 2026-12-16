"""Deterministic local websites from saved data, without model or network calls.

The publisher owns collection, explicit artifact staging and atomic writes. All
saved text is escaped; only known theme values become CSS or executable markup.
"""
from collections.abc import Mapping
from datetime import datetime, timezone
from html import escape
import json
import math
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

from .website_themes import DEFAULT_WEBSITE_THEME, WEBSITE_THEMES, normalize_website_theme

_ASSETS = Path(__file__).with_name('website_assets')
_COMPLETE = {'completed', 'complete', 'done', 'verified'}
_PARKED = {'archived', 'parked', 'abandoned', 'cancelled', 'canceled'}
_STATUS = {'in_progress': 'In progress', 'active': 'In progress', 'running': 'In progress',
           'queued': 'Queued', 'pending': 'Pending', 'planned': 'Planned',
           'blocked': 'Needs attention', 'failed': 'Needs attention', 'waiting': 'Waiting',
           'completed': 'Completed', 'complete': 'Completed', 'done': 'Completed',
           'verified': 'Checks recorded', 'archived': 'Archived', 'parked': 'Parked'}
_IMAGE = {'.png', '.jpg', '.jpeg', '.webp', '.gif', '.avif'}
_VIDEO = {'.mp4', '.webm', '.ogv'}
_AUDIO = {'.mp3', '.wav', '.ogg', '.m4a', '.flac'}


def _text(value):
    if value is None:
        return ''
    if isinstance(value, bool):
        return 'Yes' if value else 'No'
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'))
    return str(value)


def _e(value):
    return escape(_text(value), quote=True)


def _rows(value):
    return [item for item in value if isinstance(item, Mapping)] if isinstance(value, list) else []


def _safe_href(value, *, remote=True):
    """Reject executable URLs, credentials, traversal and nonlocal media."""
    if not isinstance(value, str) or not value or any(ord(c) < 32 or ord(c) == 127 for c in value):
        return None
    if value != value.strip() or '\\' in value:
        return None
    try:
        parsed = urlsplit(value)
        if parsed.scheme:
            if (not remote or parsed.scheme.lower() not in {'http', 'https'} or not parsed.hostname
                    or parsed.username is not None or parsed.password is not None):
                return None
            return value
    except ValueError:
        return None
    if parsed.netloc or parsed.path.startswith('/'):
        return None
    decoded = parsed.path
    for _ in range(4):
        next_value = unquote(decoded)
        if next_value == decoded:
            break
        decoded = next_value
    if '\\' in decoded or decoded.startswith('/') or any(ord(c) < 32 for c in decoded):
        return None
    if any(part in {'..', '.'} for part in decoded.split('/')):
        return None
    if ':' in decoded or not parsed.path:
        return None
    return value


def _date(value):
    if isinstance(value, (int, float)) and math.isfinite(value):
        try:
            value = datetime.fromtimestamp(value, timezone.utc).isoformat()
        except (ValueError, OSError, OverflowError):
            return ''
    if not isinstance(value, str):
        return ''
    try:
        stamp = datetime.fromisoformat(value.replace('Z', '+00:00'))
        return stamp.strftime('%d %b %Y · %H:%M') + (' UTC' if stamp.utcoffset() is not None and stamp.utcoffset().total_seconds() == 0 else '')
    except ValueError:
        return value


def _theme(theme):
    if isinstance(theme, Mapping):
        theme = theme.get('id') or theme.get('website_theme')
    key = normalize_website_theme(theme or DEFAULT_WEBSITE_THEME)
    return key, WEBSITE_THEMES[key]


def _status(project):
    return _text(project.get('status')).lower().replace(' ', '_')


def _featured(project):
    verification = project.get('verification')
    return (project.get('featured') is True and isinstance(verification, Mapping)
            and verification.get('ready') is True and _status(project) in _COMPLETE)


def _metrics(items):
    rows = _rows(items)
    if not rows:
        return ''
    return '<dl class="metrics">' + ''.join(
        '<div><dt>' + _e(row.get('label', 'Saved value')) + '</dt><dd>' + _e(row.get('value', '—'))
        + '</dd>' + ('<small>' + _e(row['detail']) + '</small>' if row.get('detail') else '') + '</div>'
        for row in rows) + '</dl>'


def _table(table, identity):
    columns = [col for col in _rows(table.get('columns')) if isinstance(col.get('key'), str)]
    rows = _rows(table.get('rows'))
    if not columns:
        return ''
    title = table.get('title') or 'Saved records'
    head = ''.join('<th scope="col" data-key="' + _e(col['key']) + '"><button type="button" class="sort" data-column="' + str(i)
                   + '" aria-label="Sort by ' + _e(col.get('label', col['key'])) + '">'
                   + _e(col.get('label', col['key'])) + '<span aria-hidden="true"> ↕</span></button></th>'
                   for i, col in enumerate(columns))
    body = []
    for row in rows:
        cells = []
        for col in columns:
            value = row.get(col['key'])
            scalar = value.get('value') if isinstance(value, Mapping) and 'value' in value else value
            numeric = isinstance(scalar, (int, float)) and not isinstance(scalar, bool) and math.isfinite(scalar)
            sort_key = str(scalar) if numeric else _text(scalar).casefold()
            display = format(scalar, '.6g') if numeric and isinstance(scalar, float) else scalar
            content = _e(display) if scalar is not None else '<span class="muted">—</span>'
            if isinstance(value, Mapping) and value.get('href'):
                href = _safe_href(value['href'])
                if href:
                    content = '<a href="' + _e(href) + '" target="_blank" rel="noopener noreferrer">' + _e(value.get('label') or scalar or 'Source') + '</a>'
            cells.append('<td data-order="' + _e(sort_key) + '" data-number="' + ('true' if numeric else 'false')
                         + ('" title="Saved value: ' + _e(scalar) if numeric else '') + '">' + content + '</td>')
        body.append('<tr>' + ''.join(cells) + '</tr>')
    description = '<p class="muted">' + _e(table['description']) + '</p>' if table.get('description') else ''
    source_note = '<p class="dataset-note">' + _e(table['note']) + '</p>' if table.get('note') else ''
    empty = '<p class="empty-table">No saved rows yet.</p>' if not rows else ''
    return ('<section class="record-table" data-table><div class="table-heading"><div><h3>' + _e(title)
            + '</h3>' + description + '</div><label class="filter">Filter records<input type="search" '
              'placeholder="Search this table" aria-controls="' + identity + '"></label></div>'
            '<div class="table-scroll"><table id="' + identity + '"><thead><tr>' + head + '</tr></thead><tbody>'
            + ''.join(body) + '</tbody></table></div>' + empty + source_note
            + '<div class="table-controls"><span data-table-count aria-live="polite">' + str(len(rows))
            + ' saved rows</span><div><button type="button" data-prev>Previous</button><button type="button" data-next>Next</button></div></div></section>')


def _artifacts(project):
    media, files, documents = [], [], []
    for row in _rows(project.get('artifacts')):
        href = _safe_href(row.get('href'), remote=False)
        label = row.get('label') or row.get('path') or 'Saved artifact'
        if not href:
            files.append('<li><span>' + _e(label) + '</span><small>Preview unavailable</small></li>')
            continue
        suffix = Path(urlsplit(href).path).suffix.lower()
        caption = _e(label) + ('<small>' + _e(row['caption']) + '</small>' if row.get('caption') else '')
        if suffix in _IMAGE:
            media.append('<figure><a href="' + _e(href) + '" target="_blank" rel="noopener noreferrer"><img loading="lazy" src="'
                         + _e(href) + '" alt="' + _e(label) + '"></a><figcaption>' + caption + '</figcaption></figure>')
        elif suffix in _VIDEO:
            media.append('<figure><video controls preload="none" src="' + _e(href) + '" aria-label="' + _e(label)
                         + '"></video><figcaption>' + caption + '</figcaption></figure>')
        elif suffix in _AUDIO:
            media.append('<figure><audio controls preload="none" src="' + _e(href) + '" aria-label="' + _e(label)
                         + '"></audio><figcaption>' + caption + '</figcaption></figure>')
        elif suffix == '.glb':
            viewer = 'viewer.html?asset=' + quote(href, safe='')
            media.append('<figure class="model"><iframe loading="lazy" src="' + _e(viewer) + '" title="3D view: '
                         + _e(label) + '"></iframe><figcaption>' + caption + '</figcaption></figure>')
        elif suffix in {'.pdf', '.docx', '.pptx', '.xlsx', '.csv', '.ods', '.odt', '.odp'}:
            format_label = {'.pdf': 'PDF', '.docx': 'Document', '.pptx': 'Slides', '.xlsx': 'Workbook',
                            '.csv': 'Dataset', '.ods': 'Workbook', '.odt': 'Document', '.odp': 'Slides'}[suffix]
            documents.append('<a class="document-card" href="' + _e(href) + '" download><span class="document-format">'
                + _e(format_label) + '</span><strong>' + _e(label) + '</strong><small>'
                + ('Recorded check · ' if row.get('verified') else '') + 'Open saved file ↗</small></a>')
        if isinstance(row.get('preview_text'), str):
            media.append('<details class="source-preview"><summary>' + _e(label) + ' · saved text'
                         + (' excerpt' if row.get('preview_excerpt') else '') + '</summary><pre><code>'
                         + _e(row['preview_text']) + '</code></pre><p class="muted">Read-only preview; code is never executed.</p></details>')
        files.append('<li><a href="' + _e(href) + '" download>' + _e(label) + '</a><small>'
                     + _e(row.get('kind') or suffix.lstrip('.') or 'File')
                     + (' · recorded check' if row.get('verified') is True else '') + '</small></li>')
    return (('<div class="media-grid">' + ''.join(media) + '</div>') if media else '') + (
        '<div class="document-grid">' + ''.join(documents) + '</div>' if documents else '') + (
        '<details class="files"><summary>Saved files <span>' + str(len(files)) + '</span></summary><ul>'
        + ''.join(files) + '</ul></details>' if files else '')


def _sources(project):
    links = []
    for row in _rows(project.get('sources')):
        href = _safe_href(row.get('href'))
        label = row.get('label') or row.get('title') or href or 'Source record'
        content = ('<a href="' + _e(href) + '" target="_blank" rel="noopener noreferrer">' + _e(label) + '</a>') if href else _e(label)
        links.append('<li>' + content + ('<small>' + _e(_date(row['updated_at'])) + '</small>' if row.get('updated_at') else '') + '</li>')
    return '<details><summary>Evidence sources <span>' + str(len(links)) + '</span></summary><ul class="sources">' + ''.join(links) + '</ul></details>' if links else ''


def _project(project, index):
    state = _status(project)
    summary = '<p class="project-summary">' + _e(project['summary']) + '</p>' if project.get('summary') else ''
    verification = project.get('verification') if isinstance(project.get('verification'), Mapping) else {}
    checks = _text(verification.get('summary') or verification.get('detail'))
    if not checks:
        checks = 'Recorded checks passed for the saved revision.' if verification.get('ready') is True else 'Completion has not been verified for this saved revision.'
    notes = project.get('notes') if isinstance(project.get('notes'), list) else []
    notes = [note for note in notes if isinstance(note, str) and note.strip()]
    body = _metrics(project.get('metrics')) + _artifacts(project)
    body += ''.join(_table(table, f'project-{index}-table-{n}') for n, table in enumerate(_rows(project.get('tables'))))
    if notes:
        body += '<section class="notes"><h3>Notes &amp; open questions</h3><ul>' + ''.join('<li>' + _e(note) + '</li>' for note in notes) + '</ul></section>'
    body += _sources(project)
    updated = _date(project.get('updated_at'))
    return ('<article class="project" id="project-' + str(index) + '"><div class="project-top"><div><p class="eyebrow">'
            + _e(_text(project.get('kind') or 'Project').replace('_', ' ')) + '</p><h2>' + _e(project.get('title') or 'Untitled saved work')
            + '</h2></div><span class="status">' + _e(_STATUS.get(state, 'Saved work')) + '</span></div>' + summary
            + '<div class="project-meta">' + ('<span>Updated ' + _e(updated) + '</span>' if updated else '')
            + ('<span>' + _e(project['source']) + '</span>' if project.get('source') else '') + '</div>'
            + body + '<div class="verification"><b>Recorded verification</b><p>' + _e(checks) + '</p></div></article>')


def _source_status(snapshot):
    rows = _rows(snapshot.get('source_status'))
    return '<details class="source-status"><summary>Update sources <span>' + str(len(rows)) + '</span></summary><ul>' + ''.join(
        '<li><div><b>' + _e(row.get('label', 'Saved source')) + '</b><span>' + _e(row.get('status', 'Unknown')) + '</span></div>'
        + ('<p>' + _e(row['detail']) + '</p>' if row.get('detail') else '') + '</li>' for row in rows) + '</ul></details>' if rows else ''


def _activity(snapshot):
    rows = _rows(snapshot.get('activity'))
    return '<section class="activity"><h2>Recent saved updates</h2><ol>' + ''.join(
        '<li><time>' + _e(_date(row.get('time'))) + '</time><div><h3>' + _e(row.get('title', 'Saved update'))
        + '</h3>' + ('<p>' + _e(row['detail']) + '</p>' if row.get('detail') else '') + '</div></li>' for row in rows) + '</ol></section>' if rows else ''


def _page(snapshot, projects, theme_id, theme, profile):
    agent = _text(snapshot.get('agent_name') or 'Agent')
    name = 'Profile' if profile else 'Progress'
    status_href, profile_href = '../harley-status/index.html', '../harley-site/index.html'
    site_links = snapshot.get('site_links')
    if isinstance(site_links, Mapping):
        status_href = _safe_href(site_links.get('status')) or status_href
        profile_href = _safe_href(site_links.get('portfolio')) or profile_href
    stamp = _date(snapshot.get('updated_at') or snapshot.get('generated_at'))
    palette = ';'.join('--' + name + ':' + value for name, value in
                      [('surface', theme['surface']), ('panel', theme['panel']), ('text', theme['text']),
                       ('muted', theme['muted']), ('accent', theme['accent']), ('display', theme['font'])])
    css = _ASSETS.joinpath('sites.css').read_text('utf8')
    script = _ASSETS.joinpath('sites.js').read_text('utf8')
    if profile:
        visible = [p for p in projects if _featured(p)]
        title, intro = 'Selected work.', 'Completed projects, supporting evidence and files to explore.'
        empty = ('<div class="empty"><p class="eyebrow">BUILDING THE COLLECTION</p><h2>Good work takes evidence.</h2>'
                 '<p>No completed, checked project has been selected for this profile yet. Ongoing work remains on the Progress site.</p>'
                 '<a class="button" href="' + _e(status_href) + '">View progress</a></div>')
    else:
        visible = [p for p in projects if _status(p) not in _PARKED]
        title, intro = 'Work in progress.', 'Saved milestones, useful findings and the questions still open.'
        empty = ('<div class="empty"><p class="eyebrow">READY FOR SAVED WORK</p><h2>The next project starts here.</h2>'
                 '<p>Project records and artifacts appear as they are saved. No model turn is needed to maintain this page.</p></div>')
    count = str(len(visible)) + (' project' if len(visible) == 1 else ' projects')
    parts = [
        '<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">',
        '<meta name="referrer" content="no-referrer"><meta name="pandora-generated-site" content="1"><meta name="robots" content="noindex,nofollow">',
        '<title>', _e(agent), ' · ', name, '</title><style>:root{', palette, '}</style><style>', css,
        '</style></head><body data-theme="', _e(theme_id), '"><a class="skip" href="#work">Skip to projects</a><div class="shell">',
        '<header class="mast"><a class="brand" href="', _e(status_href), '"><span aria-hidden="true">◆</span>', _e(agent), '<small>WORK STUDIO</small></a>',
        '<nav aria-label="Project websites"><a href="', _e(status_href), '"', ' aria-current="page"' if not profile else '', '>Progress</a>',
        '<a href="', _e(profile_href), '"', ' aria-current="page"' if profile else '', '>Profile</a></nav></header>',
        '<div class="edition"><span>', _e(theme['label']), ' / ', name, '</span><span>Local workspace</span></div>',
        '<section class="hero"><div><p class="eyebrow">', _e(agent), ' / ', 'SELECTED PROJECTS' if profile else 'CURRENT PROJECTS', '</p><h1>', title,
        '</h1><p class="intro">', intro, '</p></div><div class="snapshot"><span>SAVED SNAPSHOT</span><strong>', count,
        '</strong><small>', _e(stamp or 'Awaiting source timestamp'), '</small><div class="refresh-controls"><button type="button" id="refresh">Refresh</button>',
        '<label><input type="checkbox" id="auto-refresh" checked> Auto refresh</label></div></div></section>',
        '<main id="work">', ''.join(_project(project, i) for i, project in enumerate(visible)) or empty,
        _activity(snapshot) if not profile else '', _source_status(snapshot), '</main>',
        '<footer><span>◆ ', _e(agent), ' / ', _e(theme['label']), '</span><span>Updated from saved work · no extra model turns</span>',
        '<span>Private local preview</span></footer></div><script>', script, '</script></body></html>',
    ]
    return ''.join(parts)


def render_sites(snapshot, theme=None):
    """Return canonical pages from a compact, already-sanitized saved-work snapshot."""
    if not isinstance(snapshot, Mapping):
        raise TypeError('Website snapshot must be a mapping.')
    theme_id, palette = _theme(theme)
    projects = _rows(snapshot.get('projects'))
    return {'harley-status/index.html': _page(snapshot, projects, theme_id, palette, False),
            'harley-site/index.html': _page(snapshot, projects, theme_id, palette, True)}
