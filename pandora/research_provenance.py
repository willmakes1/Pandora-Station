"""Preserve source identity independently of an agent's changing judgments.

Recovery uses retained revisions and saved source objects only. It does not fetch
sources, infer a source from a title, or revise any authored conclusion.
"""
from copy import deepcopy
from datetime import datetime, timezone
import json


BINDING_FIELDS = ('source_evidence_id', 'source_locator', 'source_sha256')


def _identity_descriptor(value):
    if (not isinstance(value, dict) or set(value) != {'namespace', 'pointer', 'value'}
            or not isinstance(value['namespace'], str) or not 1 <= len(value['namespace']) <= 120
            or not isinstance(value['pointer'], str) or not value['pointer'].startswith('/')
            or type(value['value']) not in (str, int) or value['value'] == ''):
        raise ValueError('Source identity needs a namespace, relative JSON Pointer and exact string/integer value.')
    return value


def _identity_matches(state, payload, descriptor, cache):
    """Check the pinned object and uniqueness in its source collection."""
    from .research_views import _source_json
    metadata = payload.get('metadata') or {}
    rows = state['records']['evidence'].get(metadata.get('source_evidence_id'), [])
    digest = metadata.get('source_sha256')
    if not digest:
        return False
    source = next((row for row in reversed(rows) if row['payload'].get('source_sha256') == digest), None)
    if source is None:
        return False
    key = (metadata['source_evidence_id'], source['revision'], source['sha256'])
    if key not in cache:
        cache[key] = _source_json(source['payload'].get('content', ''))
    return located_identity_matches(cache[key], metadata.get('source_locator', ''), descriptor, cache, key)


def located_identity_matches(document, locator, descriptor, cache, key):
    """Check the exact located item, never search for a substitute row."""
    from .research_views import _pointer
    descriptor = _identity_descriptor(descriptor)
    item = _pointer(document, locator)
    identity = _pointer(item, descriptor['pointer'])
    if type(identity) is not type(descriptor['value']) or identity != descriptor['value']:
        return False
    parent_path = locator.rsplit('/', 1)[0] if '/' in locator else ''
    collection = _pointer(document, parent_path)
    if not isinstance(collection, list):
        # A single explicitly located source object has no array ambiguity.
        return True
    index_key = ('identities', key, parent_path, descriptor['namespace'], descriptor['pointer'])
    if index_key not in cache:
        counts = {}
        for row in collection:
            try:
                found = _pointer(row, descriptor['pointer'])
            except (KeyError, IndexError, ValueError, TypeError):
                continue
            if type(found) in (str, int):
                encoded = json.dumps(found, ensure_ascii=False)
                counts[encoded] = counts.get(encoded, 0) + 1
        cache[index_key] = counts
    return cache[index_key].get(json.dumps(identity, ensure_ascii=False)) == 1


def refresh_candidate_binding(state, previous, incoming, *, source_cache=None):
    """Refresh only observed provenance after an exact, unique identity match.

    Neither source contents nor authored decisions are merged. Dependencies of
    authored claims stay pinned to their original evidence revisions. A failed
    match leaves the old pin intact, visibly stale, rather than choosing a row.
    """
    cache = source_cache if source_cache is not None else {}
    old_meta, new_meta = previous.get('metadata') or {}, incoming.get('metadata') or {}
    old_binding, new_binding = source_binding(previous), source_binding(incoming)
    if old_binding == new_binding:
        return None, 'unchanged'
    try:
        descriptor = _identity_descriptor(new_meta.get('source_identity'))
        old_descriptor = old_meta.get('source_identity')
        if old_descriptor is not None and _identity_descriptor(old_descriptor) != descriptor:
            return None, 'identity_changed'
        if old_meta.get('provider') != new_meta.get('provider'):
            return None, 'source_namespace_changed'
        if (old_descriptor is None and not old_meta.get('provider')
                and old_binding.get('source_evidence_id') != new_binding.get('source_evidence_id')):
            return None, 'previous_source_namespace_unknown'
        _validate_binding(state, new_binding, cache)
        if not _identity_matches(state, previous, descriptor, cache):
            return None, 'previous_identity_unavailable_or_ambiguous'
        if not _identity_matches(state, incoming, descriptor, cache):
            return None, 'new_identity_unavailable_or_ambiguous'
    except (ValueError, KeyError, IndexError, TypeError, RecursionError):
        return None, 'identity_unavailable_or_ambiguous'
    value = deepcopy(previous)
    metadata = value.setdefault('metadata', {})
    metadata.update(new_binding)
    metadata['source_identity'] = deepcopy(descriptor)
    if 'observed_at' in new_meta:
        metadata['observed_at'] = new_meta['observed_at']
    return value, 'refreshed'


def merge_candidate_update(previous, incoming):
    """Explicit shallow field patch, merging metadata keys; omission keeps data.

    Structured claims such as price/rules replace as whole validated fields.
    Callers use replace mode to intentionally remove fields; null is not a
    deletion instruction and does not bypass ordinary field validation.
    """
    result = deepcopy(previous or {})
    result.update(deepcopy(incoming))
    if isinstance(incoming.get('metadata'), dict):
        result['metadata'] = dict((previous or {}).get('metadata') or {}, **deepcopy(incoming['metadata']))
    return result


def refresh_evidence_bindings(state, evidence_ids, now, *, check=None):
    """Follow declared stable identities after generic evidence upserts.

    Search only the explicitly bound collection. Missing/duplicate identities
    and legacy records without an identity descriptor remain stale, never
    resolved by title similarity or by keeping an old array index blindly.
    """
    from .research_views import _pointer, _source_json
    from .research_workspace import _append
    cache, skipped, refreshed = {}, {}, 0
    for revisions in state['records']['candidates'].values():
        if check:
            check()
        previous = revisions[-1]
        metadata = previous['payload'].get('metadata') or {}
        identifier = metadata.get('source_evidence_id')
        if identifier not in evidence_ids:
            continue
        source = state['records']['evidence'][identifier][-1]
        source_hash = source['payload'].get('source_sha256')
        if not source_hash or source_hash == metadata.get('source_sha256'):
            continue
        try:
            descriptor = _identity_descriptor(metadata.get('source_identity'))
            key = (identifier, source['revision'], source['sha256'])
            if key not in cache:
                cache[key] = _source_json(source['payload'].get('content', ''))
            document = cache[key]
            locator = metadata.get('source_locator', '')
            parent = locator.rsplit('/', 1)[0] if '/' in locator else ''
            collection = _pointer(document, parent)
            if isinstance(collection, list):
                index_key = ('locations', key, parent, descriptor['namespace'], descriptor['pointer'])
                if index_key not in cache:
                    positions = {}
                    for index, item in enumerate(collection):
                        try:
                            value = _pointer(item, descriptor['pointer'])
                        except (ValueError, KeyError, IndexError, TypeError):
                            continue
                        if type(value) in (str, int):
                            positions.setdefault(json.dumps(value, ensure_ascii=False), []).append(index)
                    cache[index_key] = positions
                matches = cache[index_key].get(json.dumps(descriptor['value'], ensure_ascii=False), [])
                if len(matches) != 1:
                    status = 'identity_missing' if not matches else 'identity_ambiguous'
                    skipped[status] = skipped.get(status, 0) + 1
                    continue
                locator = parent + '/' + str(matches[0])
            incoming = deepcopy(previous['payload'])
            incoming['metadata'].update(source_locator=locator, source_sha256=source_hash,
                                        observed_at=source['payload']['observed_at'])
            updated, status = refresh_candidate_binding(state, previous['payload'], incoming, source_cache=cache)
            if updated is not None:
                _append(state, 'candidates', updated, deepcopy(previous['dependencies']), now)
                refreshed += 1
            elif status != 'unchanged':
                skipped[status] = skipped.get(status, 0) + 1
        except (ValueError, KeyError, IndexError, TypeError, RecursionError):
            skipped['identity_unavailable_or_ambiguous'] = skipped.get('identity_unavailable_or_ambiguous', 0) + 1
    return {'refreshed_candidate_count': refreshed, 'source_refresh_skipped': skipped}


def source_binding(payload):
    metadata = payload.get('metadata') or {}
    return {key: deepcopy(metadata[key]) for key in BINDING_FIELDS if key in metadata}


def _validate_binding(state, binding, cache=None):
    from .research_views import _pointer, _source_json
    from .research_workspace import _id
    if not {'source_evidence_id', 'source_locator'} <= binding.keys():
        raise ValueError('Source binding needs source_evidence_id and source_locator together.')
    identifier = _id(binding['source_evidence_id'])
    revisions = state['records']['evidence'].get(identifier)
    if not revisions:
        raise ValueError('Source binding must reference saved evidence.')
    source = revisions[-1]['payload']
    if 'source_sha256' in binding and (not isinstance(binding['source_sha256'], str)
            or binding['source_sha256'] != source.get('source_sha256')):
        raise ValueError('Source binding hash does not match the saved evidence.')
    try:
        key = (identifier, revisions[-1]['revision'], revisions[-1]['sha256'])
        if cache is None:
            document = _source_json(source.get('content', ''))
        else:
            if key not in cache:
                cache[key] = _source_json(source.get('content', ''))
            document = cache[key]
        _pointer(document, binding['source_locator'])
    except (ValueError, KeyError, IndexError, TypeError, RecursionError) as exc:
        raise ValueError('Source binding locator must resolve in the saved evidence JSON.') from exc


def preserve_candidate_provenance(state, value, previous=None, *, source_cache=None):
    """Merge only provenance; other candidate fields keep their upsert semantics.

Omission never erases a source link. Repeating part of the existing binding is
safe, but changing it requires a complete checked replacement. Existing stale
links remain visible as stale rather than blocking unrelated judgment updates.
"""
    value = deepcopy(value)
    old = source_binding(previous or {})
    incoming = source_binding(value)
    if old and all(key in old and old[key] == item for key, item in incoming.items()):
        value.setdefault('metadata', {}).update(old)
    elif incoming:
        required = {'source_evidence_id', 'source_locator'} | ({'source_sha256'} if 'source_sha256' in old else set())
        if not required <= incoming.keys():
            raise ValueError('Changing source binding needs the complete source_evidence_id, source_locator '
                             'and any existing source_sha256 pin together.')
        _validate_binding(state, incoming, source_cache)
    return value


def recover_candidate_provenance(task_id, expected_revision, *, memory=None, data_root=None,
                                 dry_run=True, budget=None, cancel=None, check=None, now=None):
    """Explicit, append-only recovery of unambiguous missing provenance.

Defaults to a read-only plan. A caller committing recovery must hold the normal
workspace write boundary (e.g. the app is closed during operator maintenance).
The same revision guard, atomic file write and optional graph projection as
ordinary research operations apply. No complete current binding is overwritten.
"""
    from .research_workspace import (_LOCK, _append, _load, _path, _project, _receipt,
                                      _save, _timestamp, research_root)
    if type(dry_run) is not bool:
        raise ValueError('dry_run must be a boolean.')

    def checked():
        if cancel is not None and (cancel.is_set() if hasattr(cancel, 'is_set') else cancel()):
            raise InterruptedError('Research provenance recovery cancelled.')
        if check is not None:
            check()

    checked()
    current = _timestamp(now) if isinstance(now, str) else now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        raise ValueError('Research clock must have a timezone.')
    path = _path(research_root(memory, data_root), task_id)
    repairs, skipped, source_cache = [], [], {}
    with _LOCK:
        state = _load(path)
        if type(expected_revision) is not int or expected_revision != state['revision']:
            raise ValueError('Research revision changed; supply current expected_revision.')
        for identifier, revisions in state['records']['candidates'].items():
            checked()
            latest = revisions[-1]
            existing = source_binding(latest['payload'])
            if set(BINDING_FIELDS) <= existing.keys():
                continue
            options = []
            for record in revisions[:-1]:
                binding = source_binding(record['payload'])
                if not {'source_evidence_id', 'source_locator'} <= binding.keys():
                    continue
                if any(binding.get(key) != value for key, value in existing.items()):
                    continue
                if not any(option[0] == binding for option in options):
                    options.append((binding, record['revision']))
            if len(options) != 1:
                if options or len(revisions) > 1:
                    skipped.append({'id': identifier, 'reason': 'ambiguous_history' if options else 'no_matching_source_history'})
                continue
            binding, historical_revision = options[0]
            try:
                _validate_binding(state, binding, source_cache)
            except ValueError as exc:
                skipped.append({'id': identifier, 'reason': 'historical_source_unavailable', 'detail': str(exc)})
                continue
            missing = {key: value for key, value in binding.items() if key not in existing}
            if not missing:
                continue
            value = deepcopy(latest['payload'])
            value.setdefault('metadata', {}).update(missing)
            repair = {'id': identifier, 'from_revision': latest['revision'],
                      'historical_revision': historical_revision, 'restored_fields': sorted(missing),
                      'source_binding': binding}
            if not dry_run:
                row = _append(state, 'candidates', value, deepcopy(latest['dependencies']), current.isoformat())
                repair['new_revision'] = row['revision']
            repairs.append(repair)
        if repairs and not dry_run:
            state['revision'] += 1
            state['updated_at'] = current.isoformat()
            _save(path, state, budget=budget, check=checked)
        result = dict(_receipt(state), dry_run=dry_run, recovered_count=0 if dry_run else len(repairs),
                      recoverable_count=len(repairs), repairs=repairs, skipped=skipped)
    if repairs and not dry_run:
        result.update(_project(memory, state, path))
    return result
