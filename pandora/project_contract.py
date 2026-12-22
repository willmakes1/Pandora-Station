"""Finite shared-project commands; no caller-supplied shell or host paths."""
from __future__ import annotations

import re
import uuid

try:
    from .contract_validation import ArgumentValidationError
except ImportError:
    from contract_validation import ArgumentValidationError

PROFILES = ('web', 'python', 'pygame', 'node', 'godot', 'cpp', 'cmake', 'editor')
MODES = ('capabilities', 'list', 'inspect', 'save', 'launch', 'status', 'logs', 'stop', 'changes', 'apply',
         'observe', 'interact', 'test', 'replay')
TEST_MODES = ('test', 'replay')
MAX_TEST_STEPS = 3600
MAX_SOURCE_BYTES = 16 * 1024**2
MAX_LOG_PAGE = 65536


class ProjectSourceMissing(FileNotFoundError):
    """Observed absent project source; preserves failed-read semantics."""

    def __init__(self, project_path, path, project_revision):
        super().__init__('Project source file does not exist.')
        self.file_state = {'source': 'pandora.project_runtime', 'exists': False,
                           'project_path': project_path, 'path': path,
                           'sha256': None, 'project_revision': project_revision}


def relative_path(value, *, root=False):
    if root and value == '':
        return value
    if (not isinstance(value, str) or not 1 <= len(value) <= 1024 or value.startswith('/')
            or '\\' in value or ':' in value or any(ord(c) < 32 for c in value)
            or any(p in ('', '.', '..') for p in value.split('/'))):
        raise ValueError('Project paths must be relative without traversal; use an empty project_path for /work.')
    value.encode('utf8')
    return value


def project_path(value):
    """Canonical source folder; explicit virtual /work is never a host path."""
    if value in ('', '/work', '/work/'):
        return ''
    if isinstance(value, str) and value.startswith('/work/'):
        value = value[len('/work/'):]
    return relative_path(value)


def identifier(value):
    if not isinstance(value, str):
        raise ValueError('Expected a canonical UUID.')
    if str(uuid.UUID(value)) != value:
        raise ValueError('Expected a canonical UUID.')
    return value


def controller_options(options):
    """Shared, file-only controller contract. Source and command strings are never arguments."""
    if not isinstance(options, dict) or set(options) - {'path', 'expected_sha256', 'seed', 'fps', 'steps'}:
        raise ValueError('Expected a saved controller path, hash and optional seed, fps and steps.')
    result = dict(options)
    path = _field(relative_path, result.get('path'), 'path')
    if not path.endswith('.py') or path.rsplit('/', 1)[-1] == '.py':
        raise ValueError('Use a saved Python controller relative to the working folder.')
    _field(_hash, result.get('expected_sha256'), 'expected_sha256')
    for field, default, low, high in (('steps', 120, 1, MAX_TEST_STEPS), ('seed', 0, 0, 2**32-1),
                                      ('fps', 15, 1, 30)):
        value = result.setdefault(field, default)
        if type(value) is not int or not low <= value <= high:
            raise ArgumentValidationError(f'{field} must be an integer in {low}..{high}.',
                validator='project_request', path='parameters.payload.' + field)
    return result


def _hash(value, *, new=False):
    if new and value == 'new':
        return value
    if not isinstance(value, str) or re.fullmatch('[0-9a-f]{64}', value) is None:
        raise ValueError('Expected a lowercase SHA-256 hash.')
    return value


def validate_project(payload):
    try:
        return _validate_project(payload)
    except ArgumentValidationError:
        raise
    except ValueError as exc:
        raise ArgumentValidationError(str(exc), validator='project_request') from exc


def _field(check, value, name, **kwargs):
    try:
        return check(value, **kwargs)
    except ValueError as exc:
        raise ArgumentValidationError(str(exc), validator='project_request',
                                      path='parameters.payload.' + name) from exc


def _validate_project(payload):
    if not isinstance(payload, dict):
        raise ValueError('Expected a project payload object.')
    result = dict(payload)
    if result.pop('operation', 'project') != 'project':
        raise ValueError('Expected project operation.')
    mode = result.get('mode')
    if mode not in MODES:
        raise ArgumentValidationError('Unknown project mode.', validator='project_request', path='parameters.payload.mode')
    common = {'mode'}
    fields = {
        'capabilities': set(), 'list': {'project_path'},
        'inspect': {'project_path', 'path', 'offset', 'limit'},
        'save': {'project_path', 'path', 'content', 'expected_sha256'},
        'launch': {'project_path', 'runtime', 'entry', 'args', 'expected_revision', 'native', 'max_seconds', 'assets'},
        'status': {'run_id'}, 'logs': {'run_id', 'offset', 'limit'}, 'stop': {'run_id'},
        'changes': {'run_id'}, 'apply': {'run_id', 'paths', 'expected_changes_revision'},
        'observe': {'run_id'}, 'interact': {'run_id', 'actions'},
        'test': {'run_id', 'path', 'expected_sha256', 'steps', 'seed', 'fps'},
        'replay': {'run_id', 'from_run_id', 'test_id'},
    }
    unknown = set(result) - common - fields[mode]
    if unknown:
        raise ValueError('Unknown project fields: ' + ', '.join(sorted(unknown)))
    if mode in ('list', 'inspect', 'save', 'launch'):
        result['project_path'] = _field(project_path, result.get('project_path', ''), 'project_path')
    if mode in ('inspect', 'save'):
        result['path'] = _field(relative_path, result.get('path'), 'path')
    if mode == 'save':
        content = result.get('content')
        if not isinstance(content, str) or len(content.encode('utf8')) > MAX_SOURCE_BYTES:
            raise ValueError('Project source must be text within the workspace limit.')
        _field(_hash, result.get('expected_sha256'), 'expected_sha256', new=True)
    if mode == 'launch':
        if result.get('runtime') not in PROFILES:
            raise ValueError('Unknown project runtime.')
        _field(_hash, result.get('expected_revision'), 'expected_revision')
        if 'entry' in result:
            _field(relative_path, result['entry'], 'entry')
        args = result.setdefault('args', [])
        if (not isinstance(args, list) or len(args) > 32
                or any(not isinstance(arg, str) or len(arg) > 2048 or '\0' in arg for arg in args)):
            raise ValueError('Runtime args must be at most 32 bounded strings.')
        native = result.setdefault('native', result['runtime'] in ('pygame', 'godot'))
        if type(native) is not bool or (native and result['runtime'] in ('web', 'node', 'editor')):
            raise ValueError('This runtime does not support the requested native display.')
        seconds = result.setdefault('max_seconds', 0)
        if type(seconds) is not int or seconds < 0:
            raise ValueError('Legacy max_seconds must be a nonnegative integer; runs continue until exit or Stop.')
        assets = result.setdefault('assets', [])
        if not isinstance(assets, list) or len(assets) > 64:
            raise ValueError('Select at most 64 inspected data assets.')
        targets = set()
        for index, asset in enumerate(assets):
            if not isinstance(asset, dict) or set(asset) != {'path', 'target', 'expected_sha256'}:
                raise ValueError('Each asset requires path, target and expected_sha256.')
            prefix = f'assets[{index}].'
            _field(relative_path, asset['path'], prefix + 'path')
            _field(relative_path, asset['target'], prefix + 'target')
            _field(_hash, asset['expected_sha256'], prefix + 'expected_sha256')
            if asset['target'] in targets:
                raise ValueError('Asset targets must be distinct.')
            targets.add(asset['target'])
    if mode in ('status', 'logs', 'stop', 'changes', 'apply', 'observe', 'interact', *TEST_MODES):
        _field(identifier, result.get('run_id'), 'run_id')
    if mode == 'test':
        result.update(controller_options({k:v for k,v in result.items() if k not in ('run_id','mode')}))
    if mode == 'replay':
        for field in ('from_run_id', 'test_id'):
            _field(identifier, result.get(field), field)
    if mode == 'interact':
        if __package__:
            from .project_display import validate_actions
        else:
            from project_display import validate_actions
        if not result.get('actions'):
            raise ValueError('Use observe for a frame without input.')
        _field(validate_actions, result['actions'], 'actions')
    if mode == 'apply':
        paths = result.get('paths')
        if not isinstance(paths, list) or not 1 <= len(paths) <= 1000 or len(set(paths)) != len(paths):
            raise ValueError('Select between one and 1000 distinct changed paths.')
        for index, path in enumerate(paths):
            _field(relative_path, path, f'paths[{index}]')
        _field(_hash, result.get('expected_changes_revision'), 'expected_changes_revision')
    if mode in ('inspect', 'logs'):
        offset, limit = result.setdefault('offset', 0), result.setdefault('limit', MAX_LOG_PAGE)
        if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MAX_LOG_PAGE:
            raise ValueError('Invalid project page offset or limit.')
    return result


def schema():
    # Keep the wire contract as strict as the shared path/hash validator. The
    # project folder alone accepts an explicit virtual root; child names do not.
    segment = r'(?!\.{1,2}(?:/|$))[^/\\:\u0000-\u001f]+'
    path_pattern = segment + '(?:/' + segment + ')*'
    end = r'$(?!\n)'
    relative = {'type': 'string', 'minLength': 1, 'maxLength': 1024,
                'pattern': '^' + path_pattern + end}
    digest = {'type': 'string', 'pattern': '^[0-9a-f]{64}$', 'minLength': 64, 'maxLength': 64}
    properties = {'mode': {'enum': list(MODES)},
                'project_path': {'type': 'string', 'anyOf': [relative,
                    {'enum': ['', '/work', '/work/']},
                    {'type': 'string', 'maxLength': 1030, 'pattern': '^/work/' + path_pattern + end}],
                    'description': 'Source folder relative to /work, or its explicit /work/... path. '
                                   'Omit or use an empty string for /work. No traversal, host paths or /data.'},
                'path': {**relative, 'description': 'File path relative to project_path. Do not repeat /work or the project folder.'},
                'content': {'type': 'string', 'description': 'Complete source text, at most 16 MiB UTF-8. Empty text intentionally creates or clears an empty file.'},
                'expected_sha256': {'type': 'string', 'pattern': '^(?:new|[0-9a-f]{64})' + end,
                    'minLength': 3, 'maxLength': 64,
                    'description': 'Observed hash of this exact saved file; use literal new only if that file does not exist. '
                                   'An existing empty file has a real hash. Never use a project revision here.'},
                'expected_revision': {**digest, 'description': 'Observed project revision from list/inspect, covering its source tree. '
                    'Not a file hash; never new or a guessed value. Launch preserves this exact revision.'},
                'runtime': {'enum': [name for name in PROFILES if name != 'editor']},
                'entry': {**relative, 'description': 'Relative entry file. For CMake use the built executable relative to the build directory (default app). Omit for the runtime default.'},
                'args': {'type': 'array', 'items': {'type': 'string', 'maxLength': 2048, 'pattern': '^[^\u0000]*$'}, 'maxItems': 32},
                'native': {'type': 'boolean'}, 'max_seconds': {'type': 'integer', 'minimum': 0,
                    'description': 'Legacy compatibility field, ignored. Omit: runs continue until exit or explicit Stop, with no duration cutoff.'},
                'run_id': {'type': 'string', 'pattern': '^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
                           'minLength': 36, 'maxLength': 36, 'description': 'Exact saved run ID returned by launch/status.'},
                'offset': {'type': 'integer', 'minimum': 0},
                'limit': {'type': 'integer', 'minimum': 1, 'maximum': MAX_LOG_PAGE},
                'paths': {'type': 'array', 'items': relative, 'minItems': 1, 'maxItems': 1000, 'uniqueItems': True,
                          'description': 'Exact changed paths relative to the run project root, selected from changes.'},
                'expected_changes_revision': {**digest, 'description': 'Observed changes_revision returned by changes; not the source-tree revision or a file hash.'}}
    properties['assets'] = {'type': 'array', 'maxItems': 64, 'items': {'type': 'object',
        'additionalProperties': False, 'required': ['path', 'target', 'expected_sha256'],
        'properties': {
            'path': {**relative, 'description': 'Inspected asset path relative to /data; do not include the /data prefix.'},
            'target': {**relative, 'description': 'Destination relative to the isolated project root; never an absolute path.'},
            'expected_sha256': {**digest, 'description': 'Observed hash of the /data asset; new is invalid for an imported asset.'}}}}
    properties.update(
        steps={'type': 'integer', 'minimum': 1, 'maximum': MAX_TEST_STEPS, 'default': 120},
        fps={'type': 'integer', 'minimum': 1, 'maximum': 30, 'default': 15},
        seed={'type': 'integer', 'minimum': 0, 'maximum': 2**32-1, 'default': 0},
        from_run_id={**properties['run_id'], 'description': 'Original recorded run in this project.'},
        test_id={**properties['run_id'], 'description': 'Original test.id. Replay requires comparable starting state.'})
    point = {'x': {'type': 'integer', 'minimum': 0, 'maximum': 1279},
             'y': {'type': 'integer', 'minimum': 0, 'maximum': 799}}
    duration = {'type': 'integer', 'minimum': 0, 'maximum': 6000}
    button = {'type': 'integer', 'minimum': 1, 'maximum': 3}
    def action(kind, required, **fields):
        return {'type': 'object', 'additionalProperties': False, 'required': ['type', *required],
                'properties': {'type': {'const': kind}, **fields}}
    properties['actions'] = {'type': 'array', 'minItems': 1, 'maxItems': 32,
        'description': 'Native window only. Up to 6000 ms per batch. Returns the resulting PNG path. Observe before retrying uncertain input.',
        'items': {'oneOf': [
            action('key', ['key'], key={'type':'string','description':'Key or chord, e.g. ctrl+s'}, duration_ms=duration),
            action('move', ['x','y'], **point),
            action('click', ['x','y'], **point, button=button, duration_ms=duration),
            action('drag', ['x','y','to_x','to_y'], **point, to_x=point['x'], to_y=point['y'],
                   button=button, duration_ms=duration),
            action('scroll', ['delta'], **point, delta={'type':'integer','minimum':-10,'maximum':10,'not':{'const':0}}),
            action('wait', ['duration_ms'], duration_ms=duration)]}}
    modes = {'capabilities': ([], []), 'list': ([], ['project_path']),
        'inspect': (['path'], ['project_path', 'offset', 'limit']),
        'save': (['path', 'content', 'expected_sha256'], ['project_path']),
        'launch': (['runtime', 'expected_revision'], ['project_path', 'entry', 'args', 'native', 'max_seconds', 'assets']),
        'status': (['run_id'], []), 'logs': (['run_id'], ['offset', 'limit']),
        'observe': (['run_id'], []), 'interact': (['run_id','actions'], []),
        'test': (['run_id', 'path', 'expected_sha256'], ['steps', 'seed', 'fps']),
        'replay': (['run_id', 'from_run_id', 'test_id'], []),
        'stop': (['run_id'], []), 'changes': (['run_id'], []),
        'apply': (['run_id', 'paths', 'expected_changes_revision'], [])}
    test_fields = {
        'path': {**relative, 'pattern': '^' + path_pattern + r'\.py' + end,
                 'description': 'Saved .py in the run project. Define step(frame,state) returning actions or stop. See cv.live_test.'},
        'expected_sha256': {**digest, 'description': 'Saved controller file.sha256, never the target build revision.'}}
    return {'oneOf': [{'type': 'object', 'additionalProperties': False, 'required': ['mode', *required],
        'properties': {'mode': {'const': mode}, **{key: test_fields.get(key, properties[key]) if mode == 'test'
                                                    else properties[key] for key in required + optional}}}
        for mode, (required, optional) in modes.items()]}


PROJECT_SCHEMA = schema()
