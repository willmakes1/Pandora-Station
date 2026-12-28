"""Source-bound, versioned system guidance and JSON contract customizations.

No code is evaluated. Overrides never rewrite user messages or observations.
Provider requests freeze a snapshot; benchmark sessions can freeze one for their
whole run. Schema edits may narrow a contract, never weaken host validation.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import datetime, timezone
from functools import lru_cache, wraps
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import threading
import uuid

ROOT = Path(__file__).resolve().parents[1]
from .agent_profiles import startup_paths
STORE = startup_paths(ROOT)[0] / 'harness_templates'
_scope = ContextVar('harness_template_snapshot', default=None)
_request_depth = ContextVar('harness_template_request_depth', default=0)
_lock = threading.RLock()
_runtime_schemas = {}
_runtime_messages = {}
_NAME = re.compile(r'PROMPT|INSTRUCTION|GUIDE|PROTOCOL|SCHEMA|TEMPLATE', re.I)
_ANNOTATIONS = {'title', 'description', 'examples', 'default', '$comment'}
_ASSEMBLY_BOUND = frozenset({'visual_decision:SYSTEM_PROMPT', 'visual_predictions:PREDICTION_PROTOCOL',
                           'visual_workflow:COMPACT_SYSTEM_PROMPT', 'visual_workflow:COMPACT_EVIDENCE_PROMPT',
                           'working_record:TASK_STATE_PROMPT', 'working_record:REASSESS_PROMPT',
                           'observer_comparison:PAIR_CONTINUATION_PROMPT',
                           'observer_comparison:PAIR_INCREMENTAL_PROMPT'})


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _json_equal(left, right):
    """Python considers True == 1; JSON contracts must preserve that distinction."""
    if left is right:
        return True
    return _hash(left) == _hash(right)


def _json_contains(values, item):
    return any(_json_equal(value, item) for value in values)


def _record(identifier, value, source, *, editable, reason='', kind=None):
    return dict(id=identifier, title=identifier.split(':', 1)[-1].replace('_', ' '),
                kind=kind or ('prompt' if isinstance(value, str) else 'schema'), source=source,
                source_hash=_hash(value), editable=editable, reason=reason,
                original=deepcopy(value), value=deepcopy(value), override_revision=0)


@lru_cache(maxsize=1)
def _source_inventory(signature):
    records, bindings, locations, imports, functions, seeds = [], {}, {}, {}, {}, []
    sources = {}
    def visit(module, node, scope=''):
        locations[id(node)] = (module, scope)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            functions[(module, scope, node.name)] = node
            scope += node.name + '.'
        if isinstance(node, ast.ImportFrom) and node.module:
            target = node.module.split('.')[-1]
            for alias in node.names:
                imports[(module, scope, alias.asname or alias.name)] = (target, '', alias.name)
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            names = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in names:
                if not isinstance(target, ast.Name):
                    continue
                key = (module, scope, target.id)
                bindings.setdefault(key, []).append(node.value)
                if _NAME.search(target.id) or 'system' in target.id.lower():
                    records.append((key, node.value, node.lineno, False))
                if 'system' in target.id.lower() and ('prompt' in target.id.lower() or target.id.lower() == 'system'):
                    seeds.append(node.value)
        if isinstance(node, ast.Dict):
            fields = {key.value: value for key, value in zip(node.keys, node.values)
                      if isinstance(key, ast.Constant) and isinstance(key.value, str)}
            role = fields.get('role')
            if isinstance(role, ast.Constant) and role.value in ('system', 'developer') and 'content' in fields:
                content = fields['content']
                seeds.append(content)
                # A variable already has its own stable named inventory entry.
                if not isinstance(content, ast.Name):
                    records.append(((module, scope, f'inline_{role.value}_L{node.lineno}'), content, node.lineno, True))
        for child in ast.iter_child_nodes(node):
            visit(module, child, scope)
    for path_text, *_ in signature:
        path = Path(path_text)
        text = path.read_text(encoding='utf-8-sig')
        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue
        sources[path.stem] = (path, text)
        visit(path.stem, tree)
    def resolve(module, scope, name):
        while True:
            key = (module, scope, name)
            if key in bindings or key in functions or key in imports:
                return key
            if not scope:
                return key
            scope = scope.rstrip('.').rsplit('.', 1)[0] + '.' if '.' in scope.rstrip('.') else ''
    reached, visited, pending = set(), set(), list(seeds)
    while pending:
        node = pending.pop()
        if not isinstance(node, ast.AST):
            continue
        if id(node) in visited:
            continue
        visited.add(id(node))
        module, scope = locations.get(id(node), ('', ''))
        keys = []
        if isinstance(node, ast.Name):
            keys.append(resolve(module, scope, node.id))
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in ('self', 'cls'):
            keys.append(resolve(module, scope, node.attr))
        for key in keys:
            reached.add(key)
            linked = imports.get(key, key)
            reached.add(linked)
            pending.extend(bindings.get(linked, []))
            if linked in functions:
                pending.extend(functions[linked].body)
        pending.extend(ast.iter_child_nodes(node))
    recorded_keys = {key for key, *_ in records}
    for node in seeds:
        if isinstance(node, ast.Name):
            module, scope = locations[id(node)]
            key = resolve(module, scope, node.id)
            if key not in recorded_keys:
                records.extend((key, value, value.lineno, True) for value in bindings.get(key, []))
                recorded_keys.add(key)
    for key, function in functions.items():
        if key not in reached or isinstance(function, ast.ClassDef):
            continue
        for node in ast.walk(function):
            if isinstance(node, ast.Return) and isinstance(node.value, (ast.Constant, ast.JoinedStr, ast.BinOp)):
                records.append(((key[0], key[1] + key[2] + '.', f'system_return_L{node.lineno}'),
                                node.value, node.lineno, True))
    rows, seen = [], set()
    for key, expression, line, direct in records:
        module, scope, name = key
        path, text = sources[module]
        identifier = module + ':' + scope + name
        if identifier in seen:
            identifier += '@' + str(line)
        seen.add(identifier)
        source = str(path) + ':' + str(line)
        try:
            value = ast.literal_eval(expression)
        except (ValueError, TypeError, SyntaxError, RecursionError):
            rows.append(_record(identifier, ast.get_source_segment(text, expression) or '', source,
                editable=False, kind='dynamic', reason='Computed template. Its inputs are edited in settings or the registered static blocks; executable Python is read-only.'))
            continue
        if isinstance(value, str) and (len(value) >= 40 or direct):
            storage = bool(re.match(r'\s*(?:CREATE|ALTER|DROP)\s', value, re.I))
            # Explicit assembly bindings resolve these system instructions at
            # their call site, even when AST tracing cannot follow dynamic helpers.
            editable = not storage and (identifier in _ASSEMBLY_BOUND or direct or key in reached or 'system' in name.lower())
            reason = ('Database structure is managed by migrations.' if storage else
                'Applied only to this exact registered system/developer block. User text and evidence are never rewritten.' if editable else
                'A guidance or data block with no confirmed system-message path. It is searchable here; tool-result/user evidence is not rewritten by prompt overrides.')
            rows.append(_record(identifier, value, source, editable=editable,
                                kind='dynamic' if storage else 'prompt', reason=reason))
        elif isinstance(value, dict):
            if set(value) & {'type', 'properties', 'oneOf', 'anyOf', 'allOf', '$schema'}:
                rows.append(_record(identifier, value, source, editable=True,
                    reason='Annotations and stricter constraints only; host validation remains authoritative.'))
            else:
                rows.append(_record(identifier, value, source, editable=False, kind='dynamic',
                    reason='Template catalog; individual typed contracts appear when used by the runtime.'))
    return tuple(rows)


def _baselines():
    # Source metadata only; never import arbitrary project modules to discover guidance.
    signature = tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in sorted((ROOT / 'pandora').glob('*.py'))
                      if p.name != 'harness_templates.py')
    rows = list(deepcopy(_source_inventory(signature)))
    known = {row['source_hash'] for row in rows if row['kind'] == 'schema'}
    with _lock:
        rows.extend(deepcopy(row) for row in _runtime_schemas.values() if row['source_hash'] not in known)
        rows.extend(deepcopy(row) for row in _runtime_messages.values())
    identifiers = {row['id'] for row in rows}
    for identifier, entry in _read_store()['entries'].items():
        if identifier.startswith('runtime:') and identifier not in identifiers and _hash(entry.get('original')) == entry.get('source_hash'):
            rows.append(_record(identifier, entry['original'], 'Previously observed provider JSON contract', editable=True,
                reason='Applies only when the provider receives this exact original contract again.'))
    return {row['id']: row for row in rows}


def _read_store():
    path = STORE / 'overrides.json'
    if not path.is_file():
        return {'revision': 0, 'entries': {}}
    value = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(value, dict) or not isinstance(value.get('entries'), dict):
        raise ValueError('Invalid harness template override store.')
    return value


def inventory():
    """Searchable source inventory plus locally encountered runtime contracts."""
    baselines, saved = _baselines(), _read_store()
    for identifier, row in baselines.items():
        entry = saved['entries'].get(identifier)
        if entry:
            row['override_revision'] = entry['revision']
            if entry['source_hash'] == row['source_hash']:
                row['value'] = deepcopy(entry['value'])
                row['override_active'] = True
            else:
                row['override_active'] = False
                row['reason'] += ' Saved customization is inactive because the source changed; review and save again.'
        elif row['kind'] in ('prompt', 'schema'):
            shared = next((item for item in saved['entries'].values() if item['kind'] == row['kind']
                           and item['source_hash'] == row['source_hash'] and item['id'] not in _ASSEMBLY_BOUND), None)
            if shared:
                row.update(value=deepcopy(shared['value']), editable=False, override_active=True,
                           reason='This exact block shares the customization at ' + shared['id'] + '. Edit or reset that entry.')
    return sorted(baselines.values(), key=lambda row: (row['source'].lower(), row['id']))


def _narrow(base, edited, path='$'):
    if _json_equal(base, edited):
        return
    if not isinstance(base, dict) or not isinstance(edited, dict):
        raise ValueError(f'{path}: this schema structure must stay unchanged.')
    if (set(base) - set(edited)) - _ANNOTATIONS:
        raise ValueError(f'{path}: existing execution constraints cannot be removed.')
    for key, value in edited.items():
        old = base.get(key)
        here = path + '/' + key
        if key in _ANNOTATIONS or _json_equal(old, value):
            continue
        if key in {'$ref', '$dynamicRef', '$id'}:
            raise ValueError(f'{here}: schema references cannot be changed.')
        if key == 'required':
            if not isinstance(value, list) or not set(old or []).issubset(value) or not set(value).issubset(base.get('properties', {})):
                raise ValueError(f'{here}: required fields may only be added from existing properties.')
        elif key == 'enum':
            if not isinstance(value, list) or not value or old is None or any(not _json_contains(old, item) for item in value):
                raise ValueError(f'{here}: enum must be a nonempty subset of existing choices.')
        elif key == 'const':
            if 'enum' not in base or not _json_contains(base['enum'], value):
                raise ValueError(f'{here}: const must select an existing enum value.')
        elif key in {'minLength', 'minItems', 'minProperties', 'minimum', 'exclusiveMinimum'}:
            if type(value) not in (int, float) or old is not None and value < old:
                raise ValueError(f'{here}: lower bounds may only increase.')
        elif key in {'maxLength', 'maxItems', 'maxProperties', 'maximum', 'exclusiveMaximum'}:
            if type(value) not in (int, float) or old is not None and value > old:
                raise ValueError(f'{here}: upper bounds may only decrease.')
        elif key == 'additionalProperties' and value is False:
            pass
        elif key == 'properties':
            if not isinstance(value, dict) or set(value) != set(old or {}):
                raise ValueError(f'{here}: fields cannot be added, renamed or removed.')
            for name in value:
                _narrow(old[name], value[name], here + '/' + name)
        elif key in {'items', 'additionalProperties'} and isinstance(old, dict):
            _narrow(old, value, here)
        elif key in {'oneOf', 'anyOf', 'allOf', 'prefixItems'} and isinstance(old, list) and isinstance(value, list) and len(old) == len(value):
            # Narrowing oneOf branches can make previously overlapping inputs valid.
            if key == 'oneOf':
                raise ValueError(f'{here}: oneOf branches must stay unchanged; edit the concrete runtime schema instead.')
            for index, (left, right) in enumerate(zip(old, value)):
                _narrow(left, right, here + '/' + str(index))
        else:
            raise ValueError(f'{here}: this execution constraint must stay unchanged.')


def _validate(row, value):
    if not row['editable']:
        raise ValueError(row['reason'])
    if row['kind'] == 'prompt':
        if not isinstance(value, str) or not value.strip() or '\x00' in value:
            raise ValueError('A guidance block must contain nonempty text without NUL characters.')
    else:
        from jsonschema import Draft202012Validator
        Draft202012Validator.check_schema(value)
        _narrow(row['original'], value)


def save_override(identifier, value, source_hash, *, expected_revision=0):
    with _lock:
        row = _baselines().get(identifier)
        if row is None or source_hash != row['source_hash']:
            raise ValueError('The source changed. Reload the template before saving.')
        _validate(row, value)
        saved = _read_store()
        for key, other in saved['entries'].items():
            if key != identifier and other['kind'] == row['kind'] and other['source_hash'] == source_hash:
                raise ValueError('This exact block already has a customization at ' + key + '. Edit or reset that entry.')
        previous = saved['entries'].get(identifier, {})
        if previous.get('revision', 0) != expected_revision:
            raise ValueError('The customization changed in another editor. Reload before saving.')
        revision = saved['revision'] + 1
        entry = dict(id=identifier, kind=row['kind'], original=row['original'], source_hash=source_hash,
                     value=deepcopy(value), revision=revision, saved_at=datetime.now(timezone.utc).isoformat(), operation='save')
        saved['revision'] = revision
        saved['entries'][identifier] = entry
        _persist(saved, entry)
        return next(item for item in inventory() if item['id'] == identifier)


def _append_history(event):
    history = STORE / 'versions.jsonl'
    with history.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(event, ensure_ascii=False, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def _persist(saved, event):
    from .config import atomic_json
    STORE.mkdir(parents=True, exist_ok=True)
    transaction = uuid.uuid4().hex
    _append_history(dict(event, transaction_id=transaction, commit_status='prepared'))
    # This ledger is committed atomically with the active overrides. It also
    # resolves a crash after rename but before the optional history commit marker.
    saved.setdefault('committed_versions', {})[str(event['revision'])] = transaction
    atomic_json(STORE / 'overrides.json', saved, durable=True)
    try:
        _append_history({'id': event['id'], 'revision': event['revision'],
                         'transaction_id': transaction, 'commit_status': 'committed'})
    except OSError:
        pass  # The durable primary ledger confirms the full prepared history row.


def remove_override(identifier, source_hash, *, expected_revision=0):
    with _lock:
        row = _baselines().get(identifier)
        if row is None or row['source_hash'] != source_hash:
            raise ValueError('The source changed. Reload before resetting.')
        saved = _read_store()
        entry = saved['entries'].get(identifier)
        if (entry or {}).get('revision', 0) != expected_revision:
            raise ValueError('The customization changed in another editor. Reload before resetting.')
        if entry:
            saved['entries'].pop(identifier)
            saved['revision'] += 1
            _persist(saved, dict(entry, revision=saved['revision'], operation='reset',
                                 saved_at=datetime.now(timezone.utc).isoformat()))
        return row


def versions(identifier, *, include_attempts=False):
    path = STORE / 'versions.jsonl'
    if not path.is_file():
        return []
    committed = _read_store().get('committed_versions', {})
    results = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue  # A partial history write never becomes a successful revision.
        if row.get('id') != identifier or 'value' not in row:
            continue
        transaction = row.get('transaction_id')
        confirmed = bool(transaction) and committed.get(str(row['revision'])) == transaction
        row['commit_status'] = 'committed' if confirmed else 'uncommitted_attempt'
        if confirmed or include_attempts:
            results.append(row)
    return results


def load_snapshot():
    saved = _read_store()
    if not saved['entries']:
        return {'revision': saved['revision'], 'sha256': _hash([]), 'entries': []}
    baselines, entries = _baselines(), []
    for identifier, entry in saved['entries'].items():
        row = baselines.get(identifier)
        if row and row['source_hash'] == entry['source_hash']:
            _validate(row, entry['value'])
            entries.append(deepcopy(entry))
    return {'revision': saved['revision'], 'sha256': _hash(entries), 'entries': entries}


@contextmanager
def snapshot_scope(snapshot):
    token = _scope.set(snapshot)
    try:
        yield
    finally:
        _scope.reset(token)


@contextmanager
def _request_scope(snapshot):
    token = _request_depth.set(_request_depth.get() + 1)
    try:
        with snapshot_scope(snapshot):
            yield
    finally:
        _request_depth.reset(token)


def _snapshot(snapshot):
    return snapshot if snapshot is not None else (_scope.get() if _scope.get() is not None else load_snapshot())


@contextmanager
def current_template_scope():
    """Use the same template revision for cache checks, provider calls and corrections."""
    with snapshot_scope(_snapshot(None)):
        yield


def has_schema_overrides():
    """A new shortcut cannot assume that it inherits a customized full plan."""
    return any(entry['kind'] == 'schema' for entry in _snapshot(None)['entries'])


def compile_messages(messages, snapshot=None):
    entries = [item for item in _snapshot(snapshot)['entries'] if item['kind'] == 'prompt' and item['id'] not in _ASSEMBLY_BOUND]
    if not entries:
        return messages
    # Longest source blocks first, one substitution pass: replacements are never
    # recursively interpreted as other templates. Repeated user content is untouched.
    by_text = {item['original']: item['value'] for item in entries}
    pattern = re.compile('|'.join(re.escape(value) for value in sorted(by_text, key=len, reverse=True)))
    result = deepcopy(messages)
    for row in result:
        if row.get('role') not in ('system', 'developer'):
            continue
        if isinstance(row.get('content'), str):
            row['content'] = pattern.sub(lambda match: by_text[match.group()], row['content'])
        elif isinstance(row.get('content'), list):
            for part in row['content']:
                if isinstance(part, dict) and part.get('type') in ('text', 'input_text') and isinstance(part.get('text'), str):
                    part['text'] = pattern.sub(lambda match: by_text[match.group()], part['text'])
    return result


def resolve_prompt(identifier, original, snapshot=None):
    """Explicit compiler binding for blocks transformed during prompt assembly."""
    for entry in _snapshot(snapshot)['entries']:
        if entry['id'] == identifier and entry['kind'] == 'prompt' and entry['source_hash'] == _hash(original):
            return entry['value']
    return original


def register_runtime_schema(schema, source):
    if isinstance(schema, dict):
        digest = _hash(schema)
        with _lock:
            # Grounded enums can change on every request. Keep the latest per
            # provider boundary rather than every past observation indefinitely.
            # Saved exact-hash customizations remain available from the durable store.
            current = _runtime_schemas.get(source)
            if current is None or current['source_hash'] != digest:
                _runtime_schemas[source] = _record('runtime:' + digest[:20], schema, source, editable=True,
                    reason='Latest observed contract at this provider boundary. Saved customizations remain available; narrowing applies only to the exact original contract hash.')


def _register_runtime_messages(messages, source):
    # One latest assembly per provider/role/position, not a growing log or a
    # history of user conversations. Only host system messages enter this view.
    with _lock:
        for index, message in enumerate(messages):
            if message.get('role') not in ('system', 'developer'):
                continue
            content = message.get('content', '')
            if not isinstance(content, str):
                continue
            key = source + ':' + message['role'] + ':' + str(index)
            _runtime_messages[key] = _record('assembled:' + key, content, source,
                editable=False, kind='dynamic', reason='Latest assembled system message. Read-only because it combines settings, registered guidance and changing context; edit its source blocks or settings instead. Not persisted.')


def compile_schema(schema, snapshot=None):
    if schema is None:
        return None
    changes = {item['source_hash']: item['value'] for item in _snapshot(snapshot)['entries'] if item['kind'] == 'schema'}
    if not changes:
        return schema
    def walk(value):
        if isinstance(value, dict):
            replacement = changes.get(_hash(value))
            if replacement is not None:
                return deepcopy(replacement)
            # Only schema-bearing positions; enums/defaults/examples are data.
            result = deepcopy(value)
            for key in ('properties', '$defs', 'definitions', 'patternProperties'):
                if isinstance(result.get(key), dict):
                    result[key] = {name: walk(child) for name, child in result[key].items()}
            for key in ('items', 'additionalProperties', 'contains', 'not', 'if', 'then', 'else'):
                if isinstance(result.get(key), dict):
                    result[key] = walk(result[key])
            for key in ('oneOf', 'anyOf', 'allOf', 'prefixItems'):
                if isinstance(result.get(key), list):
                    result[key] = [walk(child) for child in result[key]]
            return result
        return value
    result = walk(schema)
    _narrow(schema, result)
    return result


def _check_response(raw, schema, client=None):
    from .conversation import LocalServiceError
    from .structured_json import parse_structured_json
    from .structured_response import public_response_diagnostic, schema_diagnostics
    try:
        parsed = parse_structured_json(raw) if isinstance(raw, str) else None
        value = parsed.value if parsed else raw
        if parsed and client is not None and isinstance(getattr(client, 'last_metrics', None), dict):
            client.last_metrics['agent_template_schema_json'] = deepcopy(parsed.audit)
        diagnostic = schema_diagnostics(value, schema)
    except ValueError:
        diagnostic = public_response_diagnostic(raw, schema)
    if diagnostic:
        error = LocalServiceError('Response did not match the customized schema; no action was emitted.', failure_kind='response_format')
        error.public_response = raw if isinstance(raw, str) else json.dumps(raw)
        error.response_validation = diagnostic
        raise error
    return value


def compile_provider_request(schema_keyword):
    """Wrap provider inputs, preserving the same narrowed schema on both sides."""
    def decorate(method):
        signature = inspect.signature(method)
        def prepare(args, kwargs):
            bound = signature.bind(*args, **kwargs)
            bound.apply_defaults()
            snapshot = _snapshot(None)
            if _request_depth.get():
                return bound, snapshot, False
            bound.arguments['messages'] = compile_messages(bound.arguments['messages'], snapshot)
            _register_runtime_messages(bound.arguments['messages'], method.__module__ + ':' + method.__qualname__)
            before = bound.arguments.get(schema_keyword)
            if before is not None:
                register_runtime_schema(before, method.__module__ + ':' + method.__qualname__)
                bound.arguments[schema_keyword] = compile_schema(before, snapshot)
            return bound, snapshot, not _json_equal(before, bound.arguments.get(schema_keyword))
        def metadata(client, snapshot):
            if isinstance(getattr(client, 'last_metrics', None), dict):
                client.last_metrics.update(agent_template_snapshot_sha256=snapshot['sha256'],
                    agent_template_snapshot_revision=snapshot['revision'], agent_template_customized=bool(snapshot['entries']))
        if inspect.isgeneratorfunction(method):
            @wraps(method)
            def generated(*args, **kwargs):
                bound, snapshot, changed = prepare(args, kwargs)
                with _request_scope(snapshot):
                    try:
                        upstream = method(*bound.args, **bound.kwargs)
                        if not changed:
                            yield from upstream
                        else:
                            raw = ''.join(upstream)
                            if not bound.arguments['cancel'].is_set():
                                value = _check_response(raw, bound.arguments[schema_keyword], args[0])
                                yield json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                    finally:
                        metadata(args[0], snapshot)
            return generated
        @wraps(method)
        def completed(*args, **kwargs):
            bound, snapshot, changed = prepare(args, kwargs)
            with _request_scope(snapshot):
                try:
                    value = method(*bound.args, **bound.kwargs)
                    if changed and value is not None and not bound.arguments['cancel'].is_set():
                        _check_response(value, bound.arguments[schema_keyword], args[0])
                    return value
                finally:
                    metadata(args[0], snapshot)
        return completed
    return decorate
