"""Finite VM workspace operations, shared by the PC and the guest executor."""
from pathlib import PurePosixPath
import re

try:
    from .workspace_registry import WORKSPACE_REGISTRY, MAX_TEXT_CHARS, MAX_READ_LINES, MAX_FILE_READ_CHARS, operation_schema
except ImportError:  # Root-owned guest installation has flat modules.
    from workspace_registry import WORKSPACE_REGISTRY, MAX_TEXT_CHARS, MAX_READ_LINES, MAX_FILE_READ_CHARS, operation_schema
MAX_READ_CHARS = 5000
COMBINED_RUN_OPERATIONS = frozenset({'execute_code', 'replace_lines_and_run'})
RUN_OPERATIONS = frozenset({'run_python', 'run_blender', 'run_script'}) | COMBINED_RUN_OPERATIONS
REQUIRED_FIELDS = {k: row['required'] for k, row in WORKSPACE_REGISTRY.items()}
OPTIONAL_FIELDS = {k: row['optional'] for k, row in WORKSPACE_REGISTRY.items()}
OPERATIONS = frozenset(WORKSPACE_REGISTRY)
HOST_ONLY_OPERATIONS = frozenset(k for k, row in WORKSPACE_REGISTRY.items() if row['host_only'])
WORKSPACE_OPERATIONS = OPERATIONS - HOST_ONLY_OPERATIONS


def relative_path(value):
    if isinstance(value, str) and (value == '/result' or value.startswith('/result/')):
        raise ValueError('An activity JSON pointer is not a VM path. Use read_self section=activities '
                         'with the observed activity id and pointer=' + repr(value)[:160] + '.')
    if isinstance(value, str) and value.startswith('research:'):
        raise ValueError('research:<task_id> identifies saved research, not a VM path. '
                         'Use mini_task operation=research with a JSON payload containing '
                         'mode=read and the exact task_id after research:, plus the desired kind; '
                         'use tool_help id=research mode=read for its schema.')
    if (not isinstance(value, str) or not 1 <= len(value) <= 4096 or '\\' in value or ':' in value
            or any(ord(char) < 32 for char in value) or value.startswith('/')
            or any(part in {'', '.', '..'} for part in value.split('/'))
            or PurePosixPath(value).as_posix() != value):
        raise ValueError('Workspace path must be relative without traversal. Received '+repr(value)[:160]+'. For list_artifacts omit path for the root; otherwise use a /data-relative folder such as clothing.')
    value.encode('utf8')
    return value


def source_workspace_path(value):
    """Normalize only known source aliases, never guess host paths or folders."""
    if isinstance(value, str):
        if not value.startswith('\\') and ':' not in value:
            value = value.replace('\\', '/')
        while value.startswith('./'):
            value = value[2:]
        if value.startswith('/work/'):
            value = value[len('/work/'):]
    return relative_path(value)


def workspace_file_location(area, path):
    """Name an already selected virtual area without resolving or granting access."""
    if area not in {'work', 'data'}:
        raise ValueError('Expected a workspace file area.')
    path = relative_path(path)
    return {'area': '/' + area, 'path': path, 'canonical_path': '/' + area + '/' + path,
            'read_operation': 'read' if area == 'work' else 'inspect_artifact'}


def installed_helper_documentation(path):
    """Known library names are documentation targets, never host file aliases."""
    document_topics = {'harley_documents.py': 'python', 'document_publications.py': 'pdf',
                       'document_spreadsheets.py': 'xlsx', 'document_office.py': 'verification'}
    if path in document_topics:
        return {'source': 'pandora.installed_helper_documentation', 'module': path[:-3],
                'scope': 'Installed document helper guide; not a saved /work script.',
                'next_read': {'action': 'mini_task', 'parameters': {
                    'operation': 'document_help', 'topic': document_topics[path]}},
                'code_executed': False, 'artifact_created': False}
    if path != 'harley_blender.py':
        return None
    return {'source': 'pandora.installed_helper_documentation', 'module': 'harley_blender',
            'scope': 'Installed Blender helper documentation; not a saved /work script.',
            'next_read': {'action': 'mini_task', 'parameters': {'operation': 'blender_help'}},
            'api_read': {'action': 'mini_task', 'parameters': {
                'operation': 'blender_api', 'symbol': 'harley_blender'}},
            'code_executed': False, 'artifact_created': False}


def validate_mini_task(params):
    return _validate_mini_task(params)


def validate_recorded_mini_task(params):
    """Validate historical receipt shape, never authorize a new execution.

    Older runners accepted scene options in argv without applying them. Keep
    those recorded calls readable as they actually ran; do not reinterpret argv.
    """
    try:
        from .limits_policy import limit_scope, policy_settings
    except ImportError:
        from limits_policy import limit_scope, policy_settings
    settings = policy_settings()
    # A later operator page preference cannot invalidate a saved receipt.
    # Types, accepted fields, paths, hashes and references remain validated.
    settings['character_limits'].update({key: 0 for key in
        ('workspace_read_chars', 'guide_read_chars', 'web_read_chars', 'browser_read_chars')})
    with limit_scope(settings):
        return _validate_mini_task(params, recorded=True)


def _validate_mini_task(params, *, recorded=False):
    if isinstance(params, dict) and params.get('operation') == 'read' and set(params) <= {'operation', 'path', 'offset', 'limit'} and params.get('path') in {'/work', '/work/', '/data', '/data/'}:
        params = {'operation': 'list' if params['path'].startswith('/work') else 'list_artifacts',
                  **{k: v for k, v in params.items() if k in {'offset', 'limit'}}}
        if type(params.get('limit')) is int: params['limit'] = min(params['limit'], 100)
    # Historical tool IDs are documentation addresses, never filesystem paths.
    # Normalize only the exact known read-only namespace; arbitrary aliases and
    # write/execute requests keep the ordinary path validation.
    if isinstance(params, dict):
        match = re.fullmatch(r'(?:self:tools[:/]|tools[:/]|pandora/tools/|read_self://tools/)([a-z_]+)(?:\.(?:json|md))?', str(params.get('path', '')))
        if match and match[1] in WORKSPACE_REGISTRY:
            if params.get('operation') not in {'read', 'read_lines'}:
                raise ValueError('Registered tool documentation addresses are read-only; use tool_help to inspect the schema.')
            if not set(params) <= {'operation', 'path', 'offset', 'limit'}:
                raise ValueError('Tool documentation reads accept only path, offset and limit.')
            if params['operation'] == 'read_lines':
                # This is generated schema documentation, not a Markdown file.
                # Start its first page and return tool_help's exact continuation;
                # never reinterpret a line offset/limit as a character offset.
                if type(params.get('offset', 1)) is not int or params.get('offset', 1) not in {0, 1}:
                    raise ValueError('Tool documentation uses character pages: use tool_help id=' + match[1] +
                                     ' and its next_call; read_lines aliases start at line 1 only.')
                if 'limit' in params and (type(params['limit']) is not int or not 1 <= params['limit'] <= MAX_READ_LINES):
                    raise ValueError('Documentation read_lines limit must be 1..' + str(MAX_READ_LINES) + '.')
                params = {'operation': 'tool_help', 'id': match[1], 'offset': 0}
            else:
                params = {'operation': 'tool_help', 'id': match[1],
                          **{k: params[k] for k in ('offset', 'limit') if k in params}}
    if (not isinstance(params, dict) or not isinstance(params.get('operation'), str)
            or params['operation'] not in OPERATIONS):
        raise ValueError('mini_task needs a supported workspace operation.')
    operation = params['operation']
    required = {'operation', *REQUIRED_FIELDS[operation]}
    allowed = required | set(OPTIONAL_FIELDS.get(operation, ()))
    if not required <= set(params) <= allowed:
        raise ValueError('mini_task accepts only fields for its selected workspace operation.')
    params = dict(params)
    if operation == 'project':
        import json
        try:
            from .project_contract import validate_project
        except ImportError:
            from project_contract import validate_project
        if not isinstance(params['payload'], str):
            raise ValueError('Project payload must be a JSON object encoded as text.')
        project = validate_project(json.loads(params['payload']))
        if project.get('runtime') == 'editor':
            raise ValueError('The optional editor is launched by the operator in VM Apps. Use shared project tools.')
        return params
    if operation in {'connector_list', 'connector_call'}:
        try:
            from .contract_validation import validate_contract
        except ImportError:
            from contract_validation import validate_contract
        validate_contract(params, operation_schema(operation))
        return params
    if operation == 'lesson':
        try:
            from .lesson_contract import parse_request
        except ImportError:
            from lesson_contract import parse_request
        parse_request(params['payload'])
        return params
    if operation in {'research', 'market_research'}:
        from .research_tools import parse_request
        parse_request(operation, params['payload'])
        return params
    if operation in {'browser_open', 'browser_observe', 'browser_action', 'browser_close', 'browser_login'}:
        try:
            from .contract_validation import validate_contract
        except ImportError:
            from contract_validation import validate_contract
        validate_contract(params, operation_schema(operation))
        if operation == 'browser_action':
            kind = params['kind']
            if kind in {'click', 'fill', 'select', 'upload', 'press', 'controller'} and not params.get('element_id'):
                raise ValueError('This browser action requires a current observed element_id.')
            if (kind == 'controller') != ('controller' in params) or (kind == 'controller' and 'value' in params):
                raise ValueError('Use controller with kind=controller and a current element_id only.')
            if kind == 'controller':
                from .project_contract import controller_options
                controller_options(params['controller'])
            if kind in {'fill', 'select', 'press', 'scroll'} and 'value' not in params:
                raise ValueError('This browser action requires value; use tool_help browser_action.')
            if (kind == 'upload') != ('files' in params):
                raise ValueError('Only upload accepts files, and upload requires files with their inspected hashes.')
            for item in params.get('files', []):
                relative_path(item['path'])
        return params
    if operation.startswith('document_'):
        try:
            from .document_contract import validate_document_request
        except ImportError:
            from document_contract import validate_document_request
        return validate_document_request(operation, params)
    if operation == 'benchmark_report':
        import json
        if not isinstance(params['payload'], str) or not isinstance(json.loads(params['payload']), dict):
            raise ValueError('Benchmark report payload must be a JSON object encoded as text.')
        return params
    if operation == 'controller_task':
        from .controller_job_contract import validate_request
        if not isinstance(params['payload'], str):
            raise ValueError('Controller payload must be a JSON object encoded as text.')
        validate_request(params['payload'])
        return params
    if operation == 'harness':
        import json
        from .harness_workflows import validate_request
        if not isinstance(params['payload'], str):
            raise ValueError('Harness payload must be a JSON object encoded as text.')
        validate_request(json.loads(params['payload']))
        return params
    if operation == 'action_sequence':
        from .workspace_sequences import validate_sequence_payload
        if not isinstance(params['payload'], str):
            raise ValueError('action_sequence payload must be a JSON object encoded as text.')
        validate_sequence_payload(params['payload'])
        return params
    if operation == 'visual_interact':
        try:
            from .contract_validation import validate_contract
        except ImportError:
            from contract_validation import validate_contract
        validate_contract(params, operation_schema(operation))
        command = params['command']
        required = {'operation','command'} | ({'environment'} if command == 'start' else
                    {'interaction_id'} if command in {'step','status','close'} else set())
        allowed = required | ({'goal'} if command == 'start' else set())
        if not required <= set(params) <= allowed:
            raise ValueError('visual_interact catalog needs no extra fields; start needs environment and optional goal; step/status/close need interaction_id.')
        return params
    if operation in {'library', 'slicer_profiles', 'slice_model', 'validate_gcode'}:
        try:
            from .contract_validation import validate_contract
        except ImportError:
            from contract_validation import validate_contract
        validate_contract(params, operation_schema(operation))
        if operation == 'library':
            import json
            if not isinstance(json.loads(params['payload']), dict):
                raise ValueError('Library payload must encode a JSON object.')
        for key in ('path', 'output_dir'):
            if key in params:
                value = params[key]
                params[key] = relative_path(value[6:] if value.startswith('/data/') else value)
        for key in ('machine', 'machine_profile', 'filament_profile', 'process_profile'):
            if key in params:
                relative_path(params[key])
        return params
    if operation == 'tool_help':
        try:
            from .contract_validation import validate_contract
            from .limits_policy import request_limit
        except ImportError:
            from contract_validation import validate_contract
            from limits_policy import request_limit
        if type(params.get('limit')) is int and params['limit'] > 0:
            params['limit'] = request_limit('guide_read_chars', params['limit'], maximum=24000)
        validate_contract(params, operation_schema(operation))
        if 'mode' in params and not __package__:
            raise ValueError('Mode-specific tool documentation is available through the Pandora host; the guest cannot filter modes. Omit mode for the complete guest guide.')
        # Resolve only exact registry route aliases, before choosing page limits.
        if params['id'].startswith('vm_') and params['id'][3:] in WORKSPACE_REGISTRY:
            params['id'] = params['id'][3:]
        host_documentation = False
        if __package__:
            from .tool_documentation import uses_host_documentation
            host_documentation = uses_host_documentation(params['id'], params.get('mode'))
        if not host_documentation and type(params.get('limit')) is int:
            params['limit'] = request_limit('guide_read_chars', params['limit'], maximum=24000)
        if params['id'] not in WORKSPACE_REGISTRY:
            if __package__:
                # Flat VM installs remain workspace-only: no host policy imports.
                from .tool_documentation import registered_action_id
                if registered_action_id(params['id']):
                    return params
            raise ValueError('Unknown tool documentation id ' + repr(params['id']) +
                '. tool_help accepts exact registered workspace operation IDs (or vm_ routes); '
                'the Pandora host also accepts top-level action IDs. Use read_self section=tools '
                'with the exact observed id; workflow guide IDs belong to section=workflows.')
        return params
    if operation in {'blender_inspect', 'blender_edit', 'blender_preview'}:
        try:
            from .blender_scene_contract import validate
        except ImportError:
            from blender_scene_contract import validate
        return validate(params)
    if operation.startswith('improvement_'):
        try:
            from .contract_validation import validate_contract
        except ImportError:
            from contract_validation import validate_contract
        validate_contract(params, operation_schema(operation))
        if operation == 'improvement_begin':
            params['baseline_path'] = source_workspace_path(params['baseline_path'])
            params['candidate_path'] = source_workspace_path(params['candidate_path'])
            params['tests'] = [dict(item, path=source_workspace_path(item['path'])) for item in params['tests']]
        return params
    if operation.startswith('design_'):
        from .contract_validation import validate_contract
        validate_contract(params, operation_schema(operation))
        if 'criteria' in params:
            from .design_quality import clean_criteria
            params['criteria'] = clean_criteria(params['criteria'])
        if 'artifact_paths' in params:
            params['artifact_paths'] = [relative_path(p[6:] if p.startswith('/data/') else p)
                                      for p in params['artifact_paths']]
    if operation in {'avatar_behavior_save','avatar_behavior_remove','avatar_perform'}:
        if not isinstance(params.get('id'),str) or re.fullmatch(r'[a-z][a-z0-9_]{0,63}',params['id']) is None:
            raise ValueError('Use an observed or intended lowercase avatar behavior ID, up to 64 characters.')
        if operation=='avatar_behavior_save':
            import json
            from .avatar_behaviors import validate
            if not isinstance(params['content'],str) or len(params['content'])>16000:
                raise ValueError('Behavior content must be a JSON string up to 16000 characters.')
            validate(json.loads(params['content']))
    path = params.get('path')
    if path is None and operation in {'list_artifacts', 'audit_project'}:
        params.pop('path', None)
    if isinstance(path, str):
        if not path.startswith('\\') and ':' not in path:
            path = path.replace('\\', '/')
        # A current-directory prefix is unambiguous. Interior dot segments,
        # traversal, Windows paths and duplicate separators remain invalid.
        while path.startswith('./'):
            path = path[2:]
        if operation in {'list_artifacts', 'audit_project'}:
            area = 'data' if operation == 'list_artifacts' else params.get('area', 'work')
            roots = {'', '.', '/', '/' + area, '/' + area + '/'}
            if path in roots:
                params.pop('path', None)
                path = None
            elif path in {'/work', '/work/', '/data', '/data/'} and operation == 'audit_project':
                inferred = path.strip('/')
                if 'area' in params and params['area'] != inferred:
                    raise ValueError('The path prefix conflicts with the selected workspace area.')
                params['area'] = inferred
                params.pop('path', None)
                path = None
            elif path.endswith('/') and not path.endswith('//'):
                path = path[:-1]
        if path is not None:
            params['path'] = path
    interactive = operation == 'verify_project' and params.get('kind') == 'interactive'
    if interactive and path in ('/work', '/work/'):
        params['path'] = '/work'
    elif isinstance(path, str) and (path.startswith('/work/') or path.startswith('/data/')):
        # These are virtual roots shown in the GUI and documentation, never host
        # paths. Normalize only explicit roots; a relative "work/foo" remains
        # an actual folder named work, rather than guessing a different target.
        area, relative = path[1:].split('/', 1)
        if operation in {'audit_project', 'browser_test', 'verify_project'}:
            if 'area' in params and params['area'] != area:
                raise ValueError('The path prefix conflicts with the selected workspace area.')
            params['area'] = area
        else:
            expected = 'data' if operation in {'list_artifacts','inspect_artifact','review_artifact','geometry_check','wardrobe_install','avatar_stage','design_add_render','design_add_views'} else 'work'
            if area != expected:
                hint = ''
                if operation in {'read', 'read_lines'} and area == 'data':
                    hint = ' Use inspect_artifact for /data files, including JSON/text; list_artifacts lists outputs. Start at offset 0; its cursor counts bytes.'
                elif operation == 'inspect_artifact' and area == 'work':
                    hint = ' Use read for /work text/source. Start at offset 0; its cursor counts characters.'
                raise ValueError('This operation uses /' + expected + ', not /' + area + '.' + hint)
        params['path'] = relative_path(relative)
    if 'path' in params and not (interactive and params['path'] == '/work'):
        relative_path(params['path'])
        if operation in RUN_OPERATIONS and not params['path'].endswith('.py'):
            raise ValueError('Python and Blender require a saved workspace .py file.')
    if operation == 'avatar_activate':
        if not isinstance(params['id'], str) or (params['id'] != 'original' and re.fullmatch(r'[0-9a-f]{64}', params['id']) is None):
            raise ValueError('Avatar activation requires an observed revision hash or original.')
    if operation in {'wardrobe_install', 'avatar_stage'}:
        if not params['path'].lower().endswith('.glb') or re.fullmatch(r'[0-9a-f]{64}', str(params['expected_sha256'])) is None:
            raise ValueError('Install requires a GLB path and its observed SHA256.')
    if operation == 'audit_project':
        if params.get('area', 'work') not in ('work', 'data') or params.get('kind', 'auto') not in ('auto', 'web', 'portfolio', 'python', 'cad'):
            raise ValueError('Project audits use work/data and auto/web/portfolio/python/cad only.')
    if operation in {'browser_test','geometry_check','verify_project'}:
        try:
            from .contract_validation import validate_contract
        except ImportError:
            from contract_validation import validate_contract
        validate_contract(params, operation_schema(operation))
        if operation == 'browser_test' and not params['path'].lower().endswith(('.html','.htm')):
            raise ValueError('Browser testing requires a saved HTML entry file.')
        if operation == 'browser_test':
            if 'replay' in params:
                relative_path(params['replay']['path'])
                if 'controller' in params:
                    raise ValueError('Choose a controller or a saved local replay.')
            if 'controller' in params:
                from .project_contract import controller_options
                controller_options(params['controller'])
        if operation == 'geometry_check' and not params['path'].lower().endswith(('.step','.stp','.stl')):
            raise ValueError('Geometry checks support actual STEP/STL artifacts in /data.')
        if interactive and params.get('area', 'work') != 'work':
            raise ValueError('Interactive verification takes a /work source folder. Linked /data assets are checked automatically.')
        for name in params.get('required_files', []): relative_path(name)
    for field in ('content', 'old', 'new', 'replacement'):
        if field in params:
            content = params[field]
            if not isinstance(content, str) or len(content) > MAX_TEXT_CHARS or '\x00' in content:
                raise ValueError(f'Mini {field} must be text of at most {MAX_TEXT_CHARS} characters per call; use append for larger files.')
            content.encode('utf8')
    if operation == 'edit' and not params['old']:
        raise ValueError('Mini edit needs a nonempty exact old string that occurs once.')
    for field in ('start_line', 'end_line'):
        if field in params and (type(params[field]) is not int or not 1 <= params[field] <= 2**63 - 1):
            raise ValueError('Source line numbers must be positive integers, starting at one.')
    if operation in {'replace_lines', 'replace_lines_and_run'}:
        if params['end_line'] < params['start_line']:
            raise ValueError('The inclusive last line cannot precede the first line.')
        if not isinstance(params['expected_sha256'], str) or re.fullmatch(r'[0-9a-f]{64}', params['expected_sha256']) is None:
            raise ValueError('Line replacement requires the observed full-source SHA256.')
    if operation == 'execute_code' and (not isinstance(params['expected_sha256'], str)
            or re.fullmatch(r'(?:new|[0-9a-f]{64})', params['expected_sha256']) is None):
        raise ValueError('Code execution needs the observed source SHA256, or new for a path that does not exist.')
    if operation in {'cad_api', 'blender_api'}:
        symbol = params['symbol']
        if (not isinstance(symbol, str) or len(symbol) > 160
                or re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z][A-Za-z0-9_]*)*', symbol) is None):
            raise ValueError('API inspection requires a public dotted symbol name of at most 160 characters.')
    if operation == 'review_artifact':
        if 'before_path' in params:
            before = params['before_path']
            if not isinstance(before, str):
                raise ValueError('Expected a saved VM frame path.')
            params['before_path'] = relative_path(before.removeprefix('/data/'))
            if not all(re.fullmatch(r'preview-frames/[a-f0-9]{64}[.]png', params[k]) for k in ('path','before_path')):
                raise ValueError('Use two observed native frame paths for before/after review.')
        goal = params['goal']
        if not isinstance(goal, str) or not goal.strip() or len(goal) > 16000 or '\x00' in goal:
            raise ValueError('Visual review needs a nonempty goal within the 16000-character vision context.')
        goal.encode('utf8')
    if operation == 'import_asset':
        source, identifier = params['source'], params['id']
        pattern = (r'ref-[0-9a-f]{16}-[0-9a-f]{64}' if source == 'reference' else
                   r'v[0-9]{4,}-[0-9a-f]{12}' if source == 'design' else r'[0-9]{8}T[0-9]{6}-[a-f0-9]{10}')
        if not isinstance(source, str) or source not in {'reference', 'image', 'design'} or not isinstance(identifier, str) or re.fullmatch(pattern, identifier) is None:
            raise ValueError('Import needs an observed reference/image ID. A v0001-... design ID uses source=design and its observed project; it is not a reference-document ID.')
        if source == 'design':
            if not isinstance(params.get('project'), str) or re.fullmatch(r'[a-z][a-z0-9_-]{0,63}', params['project']) is None:
                raise ValueError('Design imports require the observed project ID.')
        elif 'project' in params:
            raise ValueError('project is only used for a design image import.')
    if operation in {'web_search', 'read_web'}:
        value = params['query' if operation == 'web_search' else 'url']
        if not isinstance(value, str) or not value.strip() or len(value) > MAX_TEXT_CHARS or '\x00' in value:
            raise ValueError('Public web research needs a nonempty text query or HTTPS URL')
        value.encode('utf8')
    if operation == 'read_web':
        snapshot = params.get('snapshot_id')
        if 'snapshot_id' in params and (not isinstance(snapshot, str) or not re.fullmatch(r'[a-f0-9]{64}', snapshot)):
            raise ValueError('Web snapshot_id must be an observed 64-character hexadecimal ID.')
        if 'refresh' in params and type(params['refresh']) is not bool:
            raise ValueError('Web refresh must be boolean.')
        if snapshot is not None and params.get('refresh'):
            raise ValueError('Web refresh cannot be combined with snapshot_id.')
        if 'json_pointer' in params:
            pointer = params['json_pointer']
            if (not isinstance(pointer, str) or len(pointer) > 1000 or pointer and not pointer.startswith('/')
                    or isinstance(pointer, str) and (re.search(r'~(?![01])', pointer) or any(ord(c) < 32 for c in pointer))):
                raise ValueError('Web json_pointer must be an RFC 6901 pointer of at most 1000 characters.')
            pointer.encode('utf8')
            if 'find' in params:
                raise ValueError('Web find cannot be combined with JSON record paging.')
        if 'fields' in params:
            fields = params['fields']
            if ('json_pointer' not in params or not isinstance(fields, list) or not 1 <= len(fields) <= 32
                    or any(not isinstance(field, str) or not 1 <= len(field) <= 200
                           or any(ord(c) < 32 for c in field) for field in fields)
                    or len(set(fields)) != len(fields)):
                raise ValueError('Web fields requires json_pointer and 1–32 unique record keys of 1–200 characters.')
            for field in fields:
                field.encode('utf8')
    if 'find' in params:
        value = params['find']
        if (not isinstance(value, str) or not value.strip() or len(value) > 300
                or any(ord(char) < 32 for char in value)):
            raise ValueError('Public-page find needs 1–300 characters of literal text without control characters.')
        value.encode('utf8')
    if 'offset' in params and (type(params['offset']) is not int or not 0 <= params['offset'] <= 2**63 - 1):
        raise ValueError('Mini read offset must be a nonnegative integer.')
    if 'limit' in params:
        try:
            from .workspace_registry import text_limit_schema
        except ImportError:
            from workspace_registry import text_limit_schema
        maximum = (MAX_READ_LINES if operation == 'read_lines' else
                   100 if operation == 'read_web' and 'json_pointer' in params else
                   100 if operation in {'list', 'list_artifacts', 'web_search', 'audit_project'} else
                   text_limit_schema(operation).get('maximum'))
        if type(params['limit']) is not int or params['limit'] < 1 or maximum is not None and params['limit'] > maximum:
            raise ValueError('Mini page limit must be a positive integer within the configured page size.')
    if 'args' in params:
        args = params['args']
        if (not isinstance(args, list) or any(not isinstance(arg, str) or '\x00' in arg for arg in args)
                or sum(len(arg) + 1 for arg in args) > MAX_TEXT_CHARS):
            raise ValueError('Mini script args must be a bounded list of strings, never a shell command.')
        for arg in args:
            arg.encode('utf8')
        if not recorded and 'scene_input' in OPTIONAL_FIELDS.get(operation, ()):
            misplaced = []
            for arg in args:
                # Exact reserved runner options, not arbitrary CLI arguments or
                # descriptions mentioning those words. Never silently remap.
                match = re.match(r'^(?:--)?(scene[_-]input|scene[_-]output|expected[_-]scene[_-]sha256)=', arg)
                if match is None:
                    match = re.match(r'^--(scene[_-]input|scene[_-]output|expected[_-]scene[_-]sha256)(?:\s|$)', arg)
                if match:
                    name = match[1].replace('-', '_')
                    if name not in misplaced:
                        misplaced.append(name)
            if misplaced:
                raise ValueError('Runner fields '+', '.join(misplaced)+' must be top-level JSON parameters '
                    'beside operation/path, not strings in args. args is passed only to your script; it cannot '
                    'load a scene, check its hash, or save a final .blend. Supply scene_input together with '
                    'expected_scene_sha256; use scene_output for a new saved scene. No code ran or source was saved.')
    if 'scene_output' in params:
        output = params['scene_output']
        if isinstance(output, str) and output.startswith('/data/'):
            output = output[len('/data/'):]
        params['scene_output'] = relative_path(output)
        if not output.lower().endswith('.blend'):
            raise ValueError('scene_output requires a new /data-relative .blend filename.')
    if ('scene_input' in params) != ('expected_scene_sha256' in params):
        raise ValueError('scene_input and expected_scene_sha256 must be supplied together.')
    if 'scene_input' in params:
        value = params['scene_input']
        params['scene_input'] = relative_path(value[6:] if isinstance(value, str) and value.startswith('/data/') else value)
        if not params['scene_input'].lower().endswith('.blend') or re.fullmatch('[0-9a-f]{64}', str(params['expected_scene_sha256'])) is None:
            raise ValueError('Scene input needs an observed .blend file and exact SHA256.')
        if params.get('scene_output') == params['scene_input']:
            raise ValueError('Save refinement to a new scene_output; preserve the input scene.')
    if 'timeout_seconds' in params and (type(params['timeout_seconds']) is not int
            or not 0 <= params['timeout_seconds'] <= 2**31 - 1):
        raise ValueError('Legacy timeout_seconds must be a nonnegative 32-bit integer; execution has no duration cutoff.')
    return dict(params)
