"""Fixed read-only inspection of installed Blender API metadata.

Workspace source and /data are absent. No modeling function/operator, scene
property, constructor, user expression or user module is executed. Shader node
socket templates are read through Blender's documented class metadata methods.
Blender's
dynamic operator/type namespaces need documented RNA metadata lookup; this is
not an operator invocation or a scene query.
"""
from __future__ import annotations

import difflib
import hashlib
import inspect
import json
import re
import sys

PREFIX = 'PANDORA_BLENDER_API '
CONTRACT_PREFIX = 'PANDORA_BLENDER_CONTRACT '
CONTRACT_SYMBOLS = ('bmesh.ops', 'harley_blender.bundle', 'harley_blender.report', 'harley_blender.stl', 'harley_blender.render',
                    'bpy.types.ShaderNodeOutputMaterial')
_NAME = r'[A-Za-z][A-Za-z0-9_]*'
_MESH_DATA_OWNERSHIP = frozenset({'bmesh.from_pydata', 'bmesh.types.BMesh.from_pydata'})
_LIBRARY_DATA_OWNERSHIP = frozenset(
    {'bpy.types.BlendData.files', 'bpy.types.BlendData.files.load',
     'bpy.types.BlendData.load', 'bpy.types.BlendData.collection'} |
    {'bpy.types.' + owner + '.' + member
     for owner in ('bpy_lib', 'BlendDataLibraries')
     for member in ('objects', 'collection', 'collections', 'files')})


def validate_symbol(symbol):
    if (not isinstance(symbol, str) or len(symbol) > 160
            or re.fullmatch(r'(?:bpy|bmesh|harley_blender|harley_geometry)(?:\.' + _NAME + r'){0,7}', symbol) is None):
        raise ValueError('Choose a public dotted Blender API symbol; expressions and private names are forbidden.')
    if symbol.startswith('bpy.') and symbol.split('.')[1] not in {'types', 'ops', 'props'}:
        raise ValueError('Inspect bpy.types, bpy.ops or bpy.props contracts; live bpy.data/context are not API documentation.')
    if symbol.startswith('bpy.ops.') and len(symbol.split('.')) > 4:
        raise ValueError('Inspect bpy.ops, an operator category, or one operator; do not traverse operator internals.')
    return symbol


def error_lookup(stderr):
    """Reported symbols are untrusted discovery targets, never source repairs."""
    if not isinstance(stderr, str):
        return None
    candidates = []
    for match in re.finditer(r'RuntimeError:[^\n]*Failed to denoise, build has no OpenImageDenoise support', stderr):
        # The runtime report is a discovery trigger, not capability proof. The
        # isolated installed-API probe supplies the actual build flag below.
        candidates.append((match.start(), 'harley_blender.render'))
    for match in re.finditer(r'AttributeError:\s*BMeshOpsModule:\s*operator [\'\"](' + _NAME + r')[\'\"] doesn.t exist', stderr):
        candidates.append((match.start(), 'bmesh.ops.' + match[1]))
    for match in re.finditer(r"AttributeError:\s*module ['\"]((?:bpy|bmesh|harley_blender)(?:\." + _NAME + r")*)['\"] has no attribute ['\"](" + _NAME + r")[ '\"]", stderr):
        candidates.append((match.start(), match[1] + '.' + match[2]))
    for match in re.finditer(r"AttributeError:\s*['\"](" + _NAME + r")[ '\"] object has no attribute ['\"](" + _NAME + r")[ '\"]", stderr):
        root = 'bmesh.types.' if match[1].startswith('BM') else 'bpy.types.'
        candidates.append((match.start(), root + match[1] + '.' + match[2]))
    for match in re.finditer(r'(?:AttributeError|TypeError|RuntimeError):[^\n]*?((?:bpy\.ops|bmesh\.ops)\.' + _NAME + r'(?:\.' + _NAME + r')?)', stderr):
        candidates.append((match.start(), match[1]))
    # Pair a literal class-RNA property lookup in the traceback with that exact
    # missing key. A generic KeyError or a different key is not an API target.
    rna_source = re.compile(r'bpy\.types\.(' + _NAME + r')\.bl_rna\.properties\s*\[\s*([\'\"])(' + _NAME + r')\2\s*\]')
    for error in re.finditer(r'KeyError:[^\n]*bpy_prop_collection\[key\]:\s*key [\'\"](' + _NAME + r')[\'\"] not found', stderr):
        excerpt = stderr[max(0, error.start()-2000):error.start()]
        excerpt = excerpt.rsplit('Traceback (most recent call last):', 1)[-1]
        matches = [item for item in rna_source.finditer(excerpt) if item[3] == error[1]]
        if matches:
            candidates.append((error.start(), 'bpy.types.' + matches[-1][1] + '.' + error[1]))
    if '.links.new(' in stderr:
        for match in re.finditer(r'KeyError:[^\n]*bpy_prop_collection\[key\]', stderr):
            candidates.append((match.start(), 'bpy.types.NodeLinks.new'))
    if re.search(r'\.modifiers\s*\[', stderr):
        for match in re.finditer(r'KeyError:[^\n]*bpy_prop_collection\[key\]', stderr):
            candidates.append((match.start(), 'bpy.types.ObjectModifiers.new'))
    if not candidates:
        return None
    symbol = max(candidates, key=lambda row: row[0])[1]
    try:
        validate_symbol(symbol)
    except ValueError:
        return None
    return {'source': 'pandora.blender_error_lookup', 'symbol': symbol,
            'location_source': 'untrusted_process_stderr', 'symbol_exists_verified': False,
            'suggested_call': {'action': 'mini_task', 'parameters': {'operation': 'blender_api', 'symbol': symbol}},
            'scope': 'Read the installed contract; a reported name is not a verified replacement or source repair.'}


def _dynamic_namespace(symbol):
    return symbol in {'bpy.ops', 'bpy.types', 'bmesh.ops'} or re.fullmatch(r'bpy\.ops\.' + _NAME, symbol) is not None


def _members(value, symbol):
    if symbol == 'bpy':
        names = ('types', 'ops', 'props')
    elif _dynamic_namespace(symbol):
        # These are fixed installed namespace wrappers, never workspace objects.
        names = dir(value)
    elif inspect.ismodule(value):
        names = vars(value)
    elif inspect.isclass(value):
        names = {name for parent in value.__mro__ for name in vars(parent)}
        if symbol.startswith('bpy.types.'):
            rna = getattr(value, 'bl_rna', None)
            if rna is not None:
                names.update(prop.identifier for prop in rna.properties)
                names.update(function.identifier for function in rna.functions)
    else:
        names = ()
    return sorted(name for name in names if re.fullmatch(_NAME, name))


def _member(value, parent, name):
    try:
        return inspect.getattr_static(value, name), None
    except AttributeError:
        if _dynamic_namespace(parent) and name in _members(value, parent):
            return getattr(value, name), None
        if parent.startswith('bpy.types.') and inspect.isclass(value):
            rna = getattr(value, 'bl_rna', None)
            if rna is not None:
                for collection, kind in ((rna.properties, 'rna_property'), (rna.functions, 'rna_function')):
                    item = collection.get(name)
                    if item is not None:
                        return item, kind
        raise


def _rna_property_text(prop):
    values = [prop.identifier, str(prop.type), str(prop.description)]
    try:
        default = tuple(prop.default_array) if prop.is_array else prop.default
        values.append('default=' + repr(default))
    except (AttributeError, TypeError):
        pass
    if prop.type == 'ENUM':
        values.append('values=' + ', '.join(item.identifier for item in prop.enum_items))
    return ' | '.join(values)


def _mesh_data_ownership_documentation(symbol, *, roots, version):
    """Fixed cross-namespace metadata lookup, never a generated mesh/source fix.

    Keep this in documentation rather than adding contract entries: an app
    already running with the previous evidence validator can consume it safely.
    """
    if symbol not in _MESH_DATA_OWNERSHIP:
        return ''
    related = [describe(name, roots=roots, version=version) for name in
               ('bpy.types.Mesh.from_pydata', 'bmesh.types.BMesh.from_mesh')]
    lines = ['Cross-namespace ownership; installed metadata, not a source repair.']
    if all(item['exists'] for item in related):
        lines.append('from_pydata belongs to a bpy.types.Mesh. BMesh.from_mesh reads a Mesh into a BMesh; these object types are distinct.')
    # Put both actual signatures before the excerpts so the bounded automatic
    # diagnostic exposes both contracts rather than only one long docstring.
    for item in related:
        signature = item['signature'] or '(see installed documentation)'
        lines.append(item['symbol'] + ': ' + ('exists; ' + signature if item['exists'] else 'absent in this installation'))
    for item in related:
        if item['exists']:
            lines.append(item['symbol'] + ' installed documentation:\n' + item['documentation'])
    lines.append('Read the relevant installed contract before choosing a conversion. Nearby names are spelling candidates, not replacements.')
    return '\n'.join(lines)


def _library_data_ownership_documentation(symbol, *, roots, version):
    """Explain known library/data-owner confusion using installed metadata only.

    The requested missing symbol and evidence protocol remain unchanged, so a
    running host with the previous contract validator can accept this guidance.
    Never access bpy.data/context, open a file, or invoke the inspected helpers.
    """
    if symbol not in _LIBRARY_DATA_OWNERSHIP:
        return ''
    operations = [describe(name, roots=roots, version=version) for name in (
        'bpy.types.BlendDataLibraries.load', 'bpy.ops.wm.open_mainfile', 'harley_blender.reopen')]
    owners = [describe(name, roots=roots, version=version) for name in (
        'bpy.types.BlendData.objects', 'bpy.types.BlendData.collections')]
    lines = ['Library/datablock ownership; installed metadata only, not a source repair.']
    # Availability comes first: all three alternatives remain visible in the
    # existing600-character diagnostic, even if an operator signature is long.
    for item in operations:
        lines.append(item['symbol'] + ': ' + ('exists' if item['exists'] else 'absent in this installation'))
    verified = ['bpy.data.' + item['symbol'].rsplit('.', 1)[1] for item in owners if item['exists']]
    if verified:
        lines.append('Verified datablock properties (BlendData RNA): ' + ', '.join(verified) + '.')
    if operations[0]['exists']:
        lines.append('Library load is a context-manager API; its entered pair exposes datablock lists. '
                     'Inspect that pair rather than treating the library-access wrapper as an Object or scene.')
    if operations[0]['exists'] and operations[1]['exists']:
        lines.append('Importing selected library datablocks and opening a whole .blend are different operations.')
    for item in operations:
        if not item['exists']:
            continue
        signature = item['signature'] or '(not exposed; see installed documentation)'
        lines.append(item['symbol'] + ' installed signature' + (' excerpt' if len(signature) > 1200 else '')
                     + ': ' + signature[:1200])
        documentation = item['documentation']
        if item['symbol'] == 'bpy.ops.wm.open_mainfile':
            # Keep meaningful file-opening parameters ahead of UI/filter flags.
            # These lines come from registered RNA, never invented defaults.
            rows = documentation.splitlines()
            selected = [line for line in rows if line.startswith(('filepath |', 'load_ui |', 'use_scripts |'))]
            documentation = '\n'.join(rows[:1] + ['Selected installed RNA parameters:'] + selected)
        excerpt = documentation[:700]
        lines.append(item['symbol'] + ' installed documentation:\n' +
                     (excerpt or '(No installed docstring; only the signature was exposed.)') +
                     ('\n[Documentation excerpt; inspect this public symbol for the full contract.]' if len(documentation) > 700 else ''))
    for item in owners:
        lines.append(item['symbol'] + ': ' + (item['documentation'][:300] if item['exists'] else 'absent in this installation'))
    lines.append('Read the relevant public symbol with blender_api before choosing an operation. '
                 'Nearby names are spelling candidates, not verified replacements.')
    return '\n'.join(lines)


def _rna_member_ownership_documentation(value, parent, member):
    """One-hop pointer metadata candidates, never a live scene/data traversal."""
    if re.fullmatch(r'bpy\.types\.' + _NAME, parent) is None or not inspect.isclass(value):
        return ''
    rna = getattr(value, 'bl_rna', None)
    if rna is None:
        return ''
    rows = []
    for index, prop in enumerate(rna.properties):
        if index >= 128 or len(rows) >= 8:
            break
        if prop.identifier == 'rna_type' or prop.type != 'POINTER':
            continue
        target = getattr(prop, 'fixed_type', None)
        properties = getattr(target, 'properties', None)
        found = properties.get(member) if properties is not None else None
        owner = getattr(target, 'identifier', '')
        if (found is not None and re.fullmatch(_NAME, owner)
                and re.fullmatch(_NAME, prop.identifier)):
            rows.append(parent + '.' + prop.identifier + ' -> bpy.types.' + owner + '.' + member
                        + '\n' + _rna_property_text(found)[:400])
    if not rows:
        return ''
    return ('RNA ownership candidates (one pointer hop, at most 128 properties/8 matches; installed metadata only):\n'
            + '\n'.join(rows) + '\nEnum items are class metadata; dynamic registered choices may be absent. '
            'These paths identify metadata owners, not a verified source repair; no instance property was read.')


def _render_build_documentation(roots):
    """Read one installed build constant; never enumerate devices or render."""
    module = roots.get('_cycles_build')
    flag = inspect.getattr_static(module, 'with_openimagedenoise', None) if module is not None else None
    availability = str(flag).lower() if type(flag) is bool else 'unknown (flag not exposed)'
    return ('Installed Cycles build metadata: OpenImageDenoise=' + availability + '. '
            'This build flag does not verify render success or GPU/device availability. '
            'Raw bpy.ops.render.render does not use helper fallbacks. '
            'Choose render settings explicitly: denoise=False requests raw samples; '
            'harley_blender.render logs an unavailable-denoiser fallback and records harley_denoise_used. '
            'No settings were changed and no render was attempted.\n')


def describe(symbol, *, roots, version):
    validate_symbol(symbol)
    parts = symbol.split('.')
    value, resolved, metadata_kind = roots[parts[0]], parts[0], None
    result = {'source': 'pandora.installed_blender_api', 'symbol': symbol, 'blender_version': str(version),
              'exists': True, 'user_code_executed': False, 'artifact_created': False, 'scene_modified': False}
    for name in parts[1:]:
        try:
            value, metadata_kind = _member(value, resolved, name)
        except AttributeError:
            names = _members(value, resolved)
            nearby = sorted(set(item for item in names if name.lower() in item.lower()) |
                            set(difflib.get_close_matches(name, names, n=8, cutoff=.55)))
            result.update(exists=False, resolved_parent=resolved, missing_member=name,
                          nearby_members=nearby, members=names, kind='missing', signature=None,
                          signature_source=None,
                          documentation='Absent from this installed Blender API. Nearby actual names are discovery candidates, not verified replacements.')
            ownership = _mesh_data_ownership_documentation(symbol, roots=roots, version=version)
            if not ownership:
                ownership = _library_data_ownership_documentation(symbol, roots=roots, version=version)
            if not ownership:
                ownership = _rna_member_ownership_documentation(value, resolved, name)
            if ownership:
                result['documentation'] = 'Absent from this installed Blender API.\n' + ownership
            return result
        resolved += '.' + name
    signature, signature_source = None, None
    if symbol.startswith('bpy.ops.') and len(parts) == 4:
        # get_rna_type queries registered operator properties. Never call value().
        rna = value.get_rna_type()
        kind = 'operator'
        properties = [prop for prop in rna.properties if prop.identifier != 'rna_type']
        documentation = str(rna.description) + '\nOperator RNA parameters:\n' + '\n'.join(_rna_property_text(prop) for prop in properties)
        signature = '(' + ', '.join(prop.identifier for prop in properties) + ')'
        signature_source = 'installed_operator_rna_parameter_names'
    elif metadata_kind is not None:
        kind = metadata_kind
        documentation = (_rna_property_text(value) if kind == 'rna_property' else
                         str(value.description) + '\nParameters:\n' + '\n'.join(_rna_property_text(prop) for prop in value.parameters))
    else:
        descriptor = value
        if isinstance(value, (staticmethod, classmethod)):
            kind, value = type(value).__name__, value.__func__
        elif isinstance(value, property):
            kind = 'property'
        elif inspect.ismodule(value) or _dynamic_namespace(symbol):
            kind = 'module'
        elif inspect.isclass(value):
            kind = 'class'
        elif inspect.isroutine(value) or callable(value):
            kind = 'callable'
        else:
            kind = 'attribute'
        documentation = inspect.getdoc(descriptor) or inspect.getdoc(value) or ''
        if kind in {'callable', 'class', 'staticmethod', 'classmethod'}:
            try:
                signature = str(inspect.signature(value, eval_str=False))
                signature_source = 'installed_python_signature'
            except (ValueError, TypeError):
                pass
            if signature in {None, '(*args, **kwargs)'}:
                first_line = documentation.split('\n', 1)[0].strip()
                if '(' in first_line and ')' in first_line:
                    signature, signature_source = first_line, 'installed_docstring'
    if kind == 'class' and re.fullmatch(r'bpy\.types\.ShaderNode[A-Za-z0-9_]+', symbol):
        # Class-level socket declarations only: do not instantiate nodes or
        # materials, access a scene, or evaluate any workspace source.
        socket_lines = []
        for direction in ('input', 'output'):
            metadata = getattr(value, direction + '_template', None)
            names = []
            if callable(metadata):
                for index in range(64):
                    try:
                        socket = metadata(index)
                    except (TypeError, ValueError, RuntimeError):
                        break
                    if socket is None:
                        break
                    names.append(str(socket.name)[:120])
                socket_lines.append(direction + ' sockets: ' + (', '.join(names) or
                    '(not exposed by class metadata; do not infer that the node has no sockets)'))
        if socket_lines:
            documentation = ('Installed class socket templates (not a scene inspection):\n'
                             + '\n'.join(socket_lines) + '\n\n' + documentation)
    if symbol in {'harley_blender.render', 'bpy.ops.render.render'}:
        documentation = _render_build_documentation(roots) + documentation
    result.update(kind=kind, signature=signature, signature_source=signature_source,
                  documentation=documentation, members=_members(value, symbol))
    return result


def page_description(description, *, offset=0, limit=12000):
    # This standalone probe receives the caller's frozen guide budget. None
    # disables only that text cap; process/output resource guards still apply.
    if type(offset) is not int or offset < 0 or limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('API pages use a nonnegative character offset and a positive limit, or null for Off.')
    lines = [f"Installed symbol: {description['symbol']}", f"Blender version: {description['blender_version']}",
             f"Exists: {description['exists']}", f"Kind: {description['kind']}",
             f"Signature: {description['signature'] or '(see installed documentation)'}",
             f"Signature source: {description['signature_source']}"]
    if not description['exists']:
        lines += [f"Resolved parent: {description['resolved_parent']}",
                  'Nearby actual members (not replacements): ' + ', '.join(description['nearby_members'])]
    lines += ['', 'Documentation:', description['documentation'], '', 'Public members:', '\n'.join(description['members'])]
    content = '\n'.join(lines)
    if offset > len(content):
        raise ValueError('Offset is beyond the installed symbol documentation.')
    end = len(content) if limit is None else min(offset + limit, len(content))
    return {key: description[key] for key in ('source', 'symbol', 'blender_version', 'exists', 'kind', 'signature',
        'signature_source', 'user_code_executed', 'artifact_created', 'scene_modified')} | {
        'content': content[offset:end], 'content_sha256': hashlib.sha256(content.encode('utf8')).hexdigest(),
        'offset': offset, 'offset_unit': 'characters', 'total_characters': len(content),
        'page_limit': max(1, len(content)) if limit is None else limit,
        'page_character_limit': limit,
        'next_offset': end if end < len(content) else None}


def installed_contract(*, roots, version, requested_symbol=None):
    if requested_symbol is not None:
        validate_symbol(requested_symbol)
    symbols = list(dict.fromkeys(([requested_symbol] if requested_symbol else []) + list(CONTRACT_SYMBOLS)))
    entries = []
    for symbol in symbols:
        description = describe(symbol, roots=roots, version=version)
        documentation = description['documentation']
        entry = {key: description[key] for key in ('symbol', 'exists', 'kind', 'signature', 'signature_source')}
        entry.update(documentation_excerpt=documentation[:600], documentation_truncated=len(documentation) > 600,
                     documentation_sha256=hashlib.sha256(documentation.encode('utf8')).hexdigest(),
                     full_documentation_call={'action': 'mini_task', 'parameters': {
                         'operation': 'blender_api', 'symbol': symbol, 'limit': 5000}})
        if not description['exists']:
            entry.update(resolved_parent=description['resolved_parent'], missing_member=description['missing_member'],
                         nearby_members=description['nearby_members'])
        entries.append(entry)
    return {'source': 'pandora.installed_blender_contract', 'blender_version': str(version),
            'requested_symbol': requested_symbol, 'documentation_only': True, 'user_code_executed': False,
            'artifact_created': False, 'scene_modified': False, 'source_edited': False, 'agent_selected': False,
            'entries': entries, 'scope': 'Host-provided installed API evidence, not a repair. Choose a compatible API, author a targeted source correction and execute it; then inspect the saved outputs.'}


def valid_contract(evidence, *, origin, requested_symbol=None):
    if (not isinstance(evidence, dict) or evidence.get('source') != 'pandora.installed_blender_contract'
            or origin not in {'host_blender_help_contract', 'host_blender_runtime_diagnostic'}
            or evidence.get('origin') != origin or evidence.get('requested_symbol') != requested_symbol
            or evidence.get('documentation_only') is not True or not isinstance(evidence.get('blender_version'), str)
            or any(evidence.get(key) is not False for key in (
                'user_code_executed', 'artifact_created', 'scene_modified', 'source_edited', 'agent_selected'))):
        return False
    try:
        if requested_symbol is not None:
            validate_symbol(requested_symbol)
        if len(json.dumps(evidence, ensure_ascii=False)) > 14000:
            return False
    except (ValueError, TypeError):
        return False
    expected = list(dict.fromkeys(([requested_symbol] if requested_symbol else []) + list(CONTRACT_SYMBOLS)))
    entries = evidence.get('entries')
    if not isinstance(entries, list) or len(entries) != len(expected):
        return False
    for entry, symbol in zip(entries, expected):
        if (not isinstance(entry, dict) or entry.get('symbol') != symbol or type(entry.get('exists')) is not bool
                or entry.get('kind') not in {'missing', 'staticmethod', 'classmethod', 'property', 'module',
                                            'class', 'callable', 'attribute', 'operator', 'rna_property', 'rna_function'}
                or entry.get('signature') is not None and not isinstance(entry['signature'], str)
                or not isinstance(entry.get('documentation_excerpt'), str) or len(entry['documentation_excerpt']) > 600
                or type(entry.get('documentation_truncated')) is not bool
                or not isinstance(entry.get('documentation_sha256'), str)
                or re.fullmatch(r'[a-f0-9]{64}', entry['documentation_sha256']) is None
                or entry.get('full_documentation_call') != {'action': 'mini_task', 'parameters': {
                    'operation': 'blender_api', 'symbol': symbol, 'limit': 5000}}):
            return False
    return True


def main(argv=None):
    values = sys.argv[1:] if argv is None else argv
    contract = bool(values and values[0] == '--contract' and len(values) in {1, 2})
    if not contract and len(values) != 3:
        raise ValueError('The Blender API probe needs symbol, offset and limit only.')
    symbol = validate_symbol(values[1]) if contract and len(values) == 2 else None
    if not contract:
        symbol = validate_symbol(values[0])
    import bpy
    import bmesh
    import harley_blender
    import harley_geometry
    roots = {'bpy': bpy, 'bmesh': bmesh, 'harley_blender': harley_blender, 'harley_geometry': harley_geometry}
    try:
        import _cycles
    except ImportError:
        pass
    else:
        roots['_cycles_build'] = _cycles
    if contract:
        value = installed_contract(roots=roots, version=bpy.app.version_string, requested_symbol=symbol)
        prefix = CONTRACT_PREFIX
    else:
        value = page_description(describe(symbol, roots=roots, version=bpy.app.version_string),
                                 offset=int(values[1]), limit=json.loads(values[2]))
        prefix = PREFIX
    print(prefix + json.dumps(value, ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
