"""Operator-owned read-only introspection of the installed CAD API.

The guest executor supplies only this source, never workspace helper files.
Public symbols are inspected statically; no constructor, property or method is
invoked and no model-provided expression is evaluated.
"""
from __future__ import annotations

import difflib
import hashlib
import inspect
import json
import re
import sys


PREFIX = 'PANDORA_CAD_API '
CONTRACT_PREFIX = 'PANDORA_CAD_CONTRACT '
CONTRACT_SYMBOLS = (
    'cadquery.exporters.export',
    'cadquery.importers.importStep',
    'harley_cad.bundle',
    'harley_cad.report',
)


def error_lookup(stderr):
    """A reported class/member is a discovery target, not a trusted diagnosis."""
    if not isinstance(stderr, str):
        return None
    patterns = (
        r"AttributeError:\s*'([A-Za-z][A-Za-z0-9_]*)' object has no attribute '([A-Za-z][A-Za-z0-9_]*)'",
        r'TypeError:\s*([A-Za-z][A-Za-z0-9_]*)\.([A-Za-z][A-Za-z0-9_]*)\(\).*unexpected keyword argument',
    )
    matches = [match for pattern in patterns for match in re.finditer(pattern, stderr)]
    if not matches:
        return None
    match = max(matches, key=lambda item: item.start())
    symbol = f'cadquery.{match.group(1)}.{match.group(2)}'
    try:
        validate_symbol(symbol)
    except ValueError:
        return None
    return {'source': 'pandora.cad_error_lookup', 'symbol': symbol,
            'location_source': 'untrusted_process_stderr', 'symbol_exists_verified': False,
            'suggested_call': {'action': 'mini_task', 'parameters': {'operation': 'cad_api', 'symbol': symbol}},
            'scope': 'Read the installed contract; this is not a verified replacement or permission to edit.'}


def validate_symbol(symbol):
    if (not isinstance(symbol, str) or len(symbol) > 160
            or not re.fullmatch(r'(?:cadquery|harley_cad)(?:\.[A-Za-z][A-Za-z0-9_]*){0,7}', symbol)):
        raise ValueError('Choose a public dotted symbol in cadquery or harley_cad; expressions and private names are not allowed.')
    return symbol


def _members(value):
    """Read known module/class dictionaries without triggering descriptors."""
    if inspect.ismodule(value):
        names = vars(value)
    elif inspect.isclass(value):
        names = {name for parent in value.__mro__ for name in vars(parent)}
    else:
        return []
    return sorted(name for name in names if re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', name))


def describe(symbol, *, roots, version):
    validate_symbol(symbol)
    parts = symbol.split('.')
    value = roots[parts[0]]
    resolved = parts[0]
    result = {'source': 'pandora.installed_cad_api', 'symbol': symbol, 'cadquery_version': str(version),
              'exists': True, 'user_code_executed': False, 'artifact_created': False}
    for part in parts[1:]:
        try:
            value = inspect.getattr_static(value, part)
        except AttributeError:
            names = _members(value)
            nearby = sorted(set(name for name in names if part.lower() in name.lower()) |
                            set(difflib.get_close_matches(part, names, n=8, cutoff=.55)))
            result.update(exists=False, resolved_parent=resolved, missing_member=part,
                          nearby_members=nearby, members=names, kind='missing', signature=None,
                          documentation='This symbol is absent from the installed API. Nearby names are discovery candidates, not verified replacements.')
            return result
        resolved += '.' + part
    descriptor = value
    if isinstance(value, staticmethod):
        kind, value = 'staticmethod', value.__func__
    elif isinstance(value, classmethod):
        kind, value = 'classmethod', value.__func__
    elif isinstance(value, property):
        kind = 'property'
    elif inspect.ismodule(value):
        kind = 'module'
    elif inspect.isclass(value):
        kind = 'class'
    elif inspect.isroutine(value) or callable(value):
        kind = 'callable'
    else:
        kind = 'attribute'
    signature = None
    if kind in {'callable', 'class', 'staticmethod', 'classmethod'}:
        try:
            signature = str(inspect.signature(value, eval_str=False))
        except (TypeError, ValueError):
            pass  # Native/overloaded functions may document signatures only in their docstrings.
    doc = inspect.getdoc(descriptor) or inspect.getdoc(value) or ''
    result.update(kind=kind, signature=signature, documentation=doc, members=_members(value))
    return result


def page_description(description, *, offset=0, limit=12000):
    # A fixed standalone probe cannot load host settings. Its caller passes
    # the frozen policy's resolved page size; None means no optional text cap.
    if type(offset) is not int or offset < 0 or limit is not None and (type(limit) is not int or limit < 1):
        raise ValueError('API paging uses a nonnegative character offset and a positive limit, or null for Off.')
    lines = [f"Installed symbol: {description['symbol']}", f"CadQuery version: {description['cadquery_version']}",
             f"Exists: {description['exists']}", f"Kind: {description['kind']}",
             f"Signature: {description['signature'] or '(not available; inspect documentation)'}"]
    if not description['exists']:
        lines += [f"Resolved parent: {description['resolved_parent']}",
                  'Nearby actual members (not automatic replacements): ' + ', '.join(description['nearby_members'])]
    lines += ['', 'Documentation:', description['documentation'], '', 'Public members:', '\n'.join(description['members'])]
    text = '\n'.join(lines)
    if offset > len(text):
        raise ValueError('API page offset is beyond the installed symbol documentation.')
    end = len(text) if limit is None else min(offset + limit, len(text))
    return {key: description[key] for key in ('source', 'symbol', 'cadquery_version', 'exists', 'kind', 'signature',
            'user_code_executed', 'artifact_created')} | {
        'content': text[offset:end], 'content_sha256': hashlib.sha256(text.encode('utf8')).hexdigest(),
        'offset': offset, 'offset_unit': 'characters', 'total_characters': len(text),
        'page_limit': max(1, len(text)) if limit is None else limit,
        'page_character_limit': limit,
        'next_offset': end if end < len(text) else None}


def installed_contract(*, roots, version, requested_symbol=None):
    """Discover installed contracts, not a replacement call or product recipe.

    A missing member's parent list alone can hide a working function in another
    module. Keep the generic CAD export/verification entrypoints discoverable
    without claiming that any one of them repairs the reported source.
    """
    if requested_symbol is not None:
        validate_symbol(requested_symbol)
    symbols = ([requested_symbol] if requested_symbol else []) + list(CONTRACT_SYMBOLS)
    entries = []
    for symbol in dict.fromkeys(symbols):
        description = describe(symbol, roots=roots, version=version)
        documentation = description['documentation']
        entry = {key: description[key] for key in ('symbol', 'exists', 'kind', 'signature')}
        entry.update(documentation_excerpt=documentation[:700],
                     documentation_truncated=len(documentation) > 700,
                     documentation_sha256=hashlib.sha256(documentation.encode('utf8')).hexdigest(),
                     full_documentation_call={'action': 'mini_task', 'parameters': {
                         'operation': 'cad_api', 'symbol': symbol, 'limit': 5000}})
        if not description['exists']:
            entry.update(resolved_parent=description['resolved_parent'],
                         missing_member=description['missing_member'],
                         nearby_members=description['nearby_members'])
        entries.append(entry)
    return {'source': 'pandora.installed_cad_contract', 'cadquery_version': str(version),
            'requested_symbol': requested_symbol, 'documentation_only': True,
            'user_code_executed': False, 'artifact_created': False, 'source_edited': False,
            'agent_selected': False, 'entries': entries,
            'scope': 'Host-provided installed API evidence. Choose a compatible API using its actual signature and documentation; author and execute any source repair yourself. This is not a verified repair or artifact result.'}


def valid_contract(evidence, *, origin, requested_symbol=None):
    """Validate compact host metadata before forwarding it into model context."""
    if (not isinstance(evidence, dict) or evidence.get('source') != 'pandora.installed_cad_contract'
            or origin not in {'host_cad_help_contract', 'host_runtime_diagnostic'}
            or evidence.get('origin') != origin or evidence.get('requested_symbol') != requested_symbol
            or evidence.get('documentation_only') is not True
            or any(evidence.get(key) is not False for key in (
                'user_code_executed', 'artifact_created', 'source_edited', 'agent_selected'))
            or not isinstance(evidence.get('cadquery_version'), str)):
        return False
    try:
        if requested_symbol is not None:
            validate_symbol(requested_symbol)
        encoded = json.dumps(evidence, ensure_ascii=False)
    except (ValueError, TypeError):
        return False
    if len(encoded) > 14000:
        return False
    expected = list(dict.fromkeys(([requested_symbol] if requested_symbol else []) + list(CONTRACT_SYMBOLS)))
    entries = evidence.get('entries')
    if not isinstance(entries, list) or len(entries) != len(expected):
        return False
    for entry, symbol in zip(entries, expected):
        if (not isinstance(entry, dict) or entry.get('symbol') != symbol
                or type(entry.get('exists')) is not bool
                or entry.get('kind') not in {'missing', 'staticmethod', 'classmethod', 'property',
                                           'module', 'class', 'callable', 'attribute'}
                or (entry.get('signature') is not None and not isinstance(entry['signature'], str))
                or not isinstance(entry.get('documentation_excerpt'), str)
                or len(entry['documentation_excerpt']) > 700
                or type(entry.get('documentation_truncated')) is not bool
                or not isinstance(entry.get('documentation_sha256'), str)
                or re.fullmatch(r'[a-f0-9]{64}', entry['documentation_sha256']) is None
                or entry.get('full_documentation_call') != {'action': 'mini_task', 'parameters': {
                    'operation': 'cad_api', 'symbol': symbol, 'limit': 5000}}):
            return False
    return True


def main(argv=None):
    values = sys.argv[1:] if argv is None else argv
    contract = bool(values and values[0] == '--contract' and len(values) in {1, 2})
    if not contract and len(values) != 3:
        raise ValueError('The API probe needs symbol, offset and limit only.')
    symbol = validate_symbol(values[1]) if contract and len(values) == 2 else None
    if not contract:
        symbol = validate_symbol(values[0])
    # Fixed imports from the operator-installed runtime; no user-supplied module.
    import cadquery
    import harley_cad
    roots = {'cadquery': cadquery, 'harley_cad': harley_cad}
    if contract:
        print(CONTRACT_PREFIX + json.dumps(installed_contract(roots=roots, version=cadquery.__version__,
             requested_symbol=symbol), ensure_ascii=False, separators=(',', ':')))
        return
    description = describe(symbol, roots=roots, version=cadquery.__version__)
    print(PREFIX + json.dumps(page_description(description, offset=int(values[1]), limit=json.loads(values[2])),
                              ensure_ascii=False, separators=(',', ':')))


if __name__ == '__main__':
    main()
