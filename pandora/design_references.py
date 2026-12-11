"""Public raster discovery/import; no browser credentials or arbitrary file writes."""
from html.parser import HTMLParser
from copy import deepcopy
import json
import re
import threading
import time
from urllib.parse import urlencode, unquote

from .public_web import fetch_public, public_url, _search_terms
from . import agent_web_policy


# Small process-only caches: no graph, model, workspace or file writes. These
# expire and do not prevent a later deliberate retry or a changed query/source.
_CACHE_LOCK = threading.Lock()
_RATE_LIMITED = {}
_EMPTY_SEARCHES = {}
_RETRY_SECONDS = 60


def _remember(cache, key, value):
    with _CACHE_LOCK:
        cache[key] = value
        while len(cache) > 128:
            cache.pop(next(iter(cache)))


def _active(cancel, check):
    check()
    if cancel.is_set():
        raise InterruptedError('Reference operation cancelled.')


def _fetch_reference(url, *, cancel, check, image=False):
    """Avoid hammering a source that actually returned HTTP429."""
    _active(cancel, check)
    url = public_url(url)[0]
    agent_web_policy.check_url(url)
    with _CACHE_LOCK:
        until = _RATE_LIMITED.get(url, 0)
    remaining = until - time.monotonic()
    if remaining > 0:
        raise ValueError(f'HTTP429 source backoff active; retry this URL after {int(remaining) + 1} seconds. '
                         'Use a saved reference, another observed URL, or continue other work meanwhile.')
    try:
        return fetch_public(url, cancel=cancel, check=check, image=image)
    except (OSError, ValueError) as exc:
        if isinstance(exc, (InterruptedError, PermissionError)):
            raise
        if re.search(r'HTTP\s*429\b|too many requests', str(exc), re.I):
            # The public adapter currently provides HTTP status in its error.
            # Preserve Retry-After when supplied by an adapter, otherwise use
            # a brief explicit fallback rather than an arbitrary long pause.
            delay = getattr(exc, 'retry_after_seconds', _RETRY_SECONDS)
            if type(delay) not in (int, float) or not 0 <= delay < float('inf'):
                delay = _RETRY_SECONDS
            _remember(_RATE_LIMITED, url, time.monotonic() + delay)
            raise ValueError(f'HTTP429 from reference source; retry this URL after {int(delay) + 1} seconds. '
                             'No reference was imported. Use a saved reference, another observed URL, '
                             'or continue other work meanwhile.') from exc
        raise


def _import_result(row, project, *, reused=False):
    return dict(image=row, already_imported=reused, suitability_verified=False,
        new_image_saved=not reused,
        storage={'store': 'host_design_history', 'project': project, 'image_id': row['id'],
                 'workspace_copy_exists': 'not_checked',
                 'export': {'action': 'mini_task', 'parameters': {
                     'operation': 'design_export', 'project': project, 'image_id': row['id']}}},
        next_review={'action': 'mini_task', 'parameters': {'operation': 'design_review',
            'project': project, 'image_id': row['id'],
            'goal': 'Assess suitability as a design reference, subject isolation and visible geometry; identify occlusions and mismatches.'}})


class ImageCandidates(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag != 'a' or 'm' not in attrs:
            return
        try:
            item = json.loads(attrs['m'])
            image = public_url(item['murl'])[0]
            page = public_url(item['purl'])[0]
        except (ValueError, TypeError, KeyError):
            return
        if any(row['url'] == image for row in self.rows):
            return
        self.rows.append({'url':image, 'source_url':page,
                          'title':str(item.get('t', 'Image candidate')),
                          'rights':'Unknown; inspect source attribution and terms before reuse/publication.'})


def search_references(params, *, cancel, check):
    _active(cancel, check)
    agent_web_policy.require_access()
    providers = {}
    for name, site in (('bing', 'https://www.bing.com/'),
                       ('commons', 'https://commons.wikimedia.org/')):
        try:
            agent_web_policy.check_url(site)
        except agent_web_policy.WebPolicyError:
            agent_web_policy.require_access()
            providers[name] = False
        else:
            providers[name] = True
    if not any(providers.values()):
        raise agent_web_policy.WebPolicyError('No image search provider is allowed. The operator must allow '
            'www.bing.com or commons.wikimedia.org, or import an image from an allowed site.')
    query = params['query']
    offset, limit = params.get('offset', 0), min(params.get('limit', 8), 20)
    cache_key = (query, offset, limit, agent_web_policy.policy_fingerprint())
    with _CACHE_LOCK:
        cached = _EMPTY_SEARCHES.get(cache_key)
    if cached and cached[0] > time.monotonic():
        return dict(deepcopy(cached[1]), reused=True, new_evidence=False,
                    retry_after_seconds=max(1, int(cached[0] - time.monotonic()) + 1))
    errors, rows, provenance = [], [], {}
    url = 'https://www.bing.com/images/search?' + urlencode({'q':query, 'first':offset+1})
    try:
        if not providers['bing']:
            raise ValueError('Bing Images is not in the operator allowed sites')
        page = _fetch_reference(url, cancel=cancel, check=check)
        parser = ImageCandidates(); parser.feed(page['body'])
        terms = _search_terms(query) - {'single','isolated','product','view','image','images','photo','background'}
        ranked = []
        for row in parser.rows:
            haystack = unquote(' '.join(str(row.get(k,'')) for k in ('title','url','source_url'))).casefold()
            matches = sum(word in haystack for word in terms)
            if matches or not terms: ranked.append((matches,row))
        rows = [row for _,row in sorted(ranked,key=lambda p:-p[0])]
        if parser.rows and not rows: errors.append('Bing returned candidates without topical matches; trying another source.')
        provenance = {k:page[k] for k in ('url','fetched_at','source_sha256')}
        provider = 'Bing Images'
    except (OSError, ValueError) as exc:
        if isinstance(exc, (InterruptedError, PermissionError)): raise
        errors.append(str(exc))
    if not rows:
        # Public metadata API fallback; does not download or trust returned pixels.
        url = 'https://commons.wikimedia.org/w/api.php?' + urlencode(dict(
            action='query', format='json', generator='search', gsrsearch=query,
            gsrnamespace=6, gsrlimit=limit, gsroffset=offset,
            prop='imageinfo', iiprop='url', iiurlwidth=1600))
        try:
            if not providers['commons']:
                raise ValueError('Wikimedia Commons is not in the operator allowed sites')
            page = _fetch_reference(url, cancel=cancel, check=check)
            doc = json.loads(page['body'])
            for item in doc.get('query', {}).get('pages', {}).values():
                info = (item.get('imageinfo') or [{}])[0]
                try:
                    image = public_url(info.get('thumburl') or info['url'])[0]
                    source = public_url(info['descriptionurl'])[0]
                except (ValueError, KeyError): continue
                rows.append(dict(url=image, source_url=source, title=item.get('title', ''),
                                 rights='Read the source file page for its license and attribution requirements.'))
            provenance = {k:page[k] for k in ('url','fetched_at','source_sha256')}
            provider = 'Wikimedia Commons'
        except (OSError, ValueError) as exc:
            if isinstance(exc, (InterruptedError, PermissionError)): raise
            errors.append(str(exc))
    result = dict(query=query, provider=provider if rows else None, results=rows[:limit],
        offset=offset, next_offset=offset+limit if len(rows)>=limit else None,
        provider_errors=errors, provenance=provenance, pixels_inspected=False,
        note='Search metadata is untrusted. Import a chosen URL with design_import_reference, then design_review '
             'its actual pixels against your intended subject. A result or visual match does not grant reuse rights.')
    if not rows:
        result.update(status='no_candidates', new_evidence=True,
            recovery={'same_query_page_is_unchanged': True,
                      'choices': ['Change the search terms or use another observed public source.',
                                  'Inspect saved project references or generate an appropriate concept.'],
                      'meaning': 'No candidates were returned by these requests; this is not proof that no suitable image exists.',
                      'repeat_policy': 'An identical empty search is reused for 60 seconds; changed queries remain available.'})
        _remember(_EMPTY_SEARCHES, cache_key, (time.monotonic() + _RETRY_SECONDS, deepcopy(result)))
    return result


def import_reference(params, *, history, request_id, cancel, check):
    # Validate the project and both public URLs before any transfer.
    board = history.read(params['project'])
    page = public_url(params['source_url'])[0]
    requested = public_url(params['url'])[0]
    agent_web_policy.check_url(page)
    agent_web_policy.check_url(requested)
    existing = next((r for r in board['images']
                     if r.get('operation_key') == request_id), None)
    if existing:
        for key in ('source_url', 'image_url', 'requested_url'):
            if (existing.get('source') or {}).get(key):
                agent_web_policy.check_url(existing['source'][key])
        history.image_path(params['project'], existing['id'])
        history.image_path(params['project'], existing['id'], reference=True)
        _active(cancel, check)
        return _import_result(existing, params['project'], reused=True)
    source = _fetch_reference(params['url'], cancel=cancel, check=check, image=True)
    check()
    if cancel.is_set(): raise InterruptedError('Reference import cancelled.')
    agent_web_policy.check_url(page)
    agent_web_policy.check_url(source['url'])
    # Deduplicate only verified identical downloaded bytes, not similar images
    # or a URL whose contents might have changed. Keep the original attribution.
    existing = next((r for r in board['images'] if r.get('kind') == 'reference'
        and (r.get('source') or {}).get('kind') == 'external_inspiration'
        and (r.get('source') or {}).get('source_sha256') == source['source_sha256']), None)
    if existing:
        for key in ('source_url', 'image_url', 'requested_url'):
            if (existing.get('source') or {}).get(key):
                agent_web_policy.check_url(existing['source'][key])
        try:
            history.image_path(params['project'], existing['id'])
            history.image_path(params['project'], existing['id'], reference=True)
        except (OSError, ValueError):
            pass  # Preserve historical metadata and save a fresh usable copy.
        else:
            result = _import_result(existing, params['project'], reused=True)
            result['reuse_reason'] = 'Identical downloaded source bytes already exist in project history; no duplicate image created.'
            return result
    row = history.add(params['project'], source['body'], kind='reference', active=False,
        label=params.get('label', 'Public image reference'), notes=params.get('notes', ''), key=request_id,
        source=dict(kind='external_inspiration', source_url=page, image_url=source['url'], requested_url=params['url'],
                    collected_by='Harley public reference tool', fetched_at=source['fetched_at'],
                    source_sha256=source['source_sha256'], trust='untrusted_public_web',
                    rights='Not verified; source page must be checked before publication or reuse.'))
    return _import_result(row, params['project'])
