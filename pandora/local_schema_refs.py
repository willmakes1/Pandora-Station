"""Validate the nonrecursive local-reference subset shared by local providers."""
import re


_NAME = re.compile(r'[A-Za-z_][A-Za-z0-9_-]*')
_REFERENCE = re.compile(r'#/\$defs/([A-Za-z_][A-Za-z0-9_-]*)')


def validate_local_schema_refs(schema):
    """Allow only unambiguous references to dictionary schemas in root $defs.

    Callers first copy finite JSON and then run their normal schema validation.
    Reference nodes must stand alone: providers may ignore sibling constraints.
    Definitions may describe any JSON type, but recursive graphs, URI scopes,
    dynamic references and every non-root-definition pointer are unsupported.
    This function never resolves a URI or reads outside the supplied schema.
    """
    if not isinstance(schema, dict):
        raise ValueError('The response schema must be an object.')
    definitions = schema.get('$defs', {})
    if (not isinstance(definitions, dict) or any(
            not isinstance(name, str) or not _NAME.fullmatch(name) or not isinstance(value, dict)
            for name, value in definitions.items())):
        raise ValueError('Local definitions require simple names and object schemas.')

    def references(value):
        pending, found = [value], set()
        while pending:
            item = pending.pop()
            if isinstance(item, dict):
                if '$dynamicRef' in item or '$id' in item:
                    raise ValueError('Dynamic references and URI scopes are unsupported.')
                if '$ref' in item:
                    ref = item['$ref']
                    match = _REFERENCE.fullmatch(ref) if isinstance(ref, str) else None
                    if match is None or set(item) != {'$ref'}:
                        raise ValueError('Only standalone references to root local definitions are supported.')
                    name = match.group(1)
                    if name not in definitions:
                        raise ValueError('The local schema reference does not exist.')
                    found.add(name)
                pending.extend(item.values())
            elif isinstance(item, list):
                pending.extend(item)
        return found

    references(schema)
    dependencies = {name: references(value) for name, value in definitions.items()}
    visiting, validated = set(), set()

    def visit(name):
        if name in visiting:
            raise ValueError('Recursive schema references are unsupported.')
        if name in validated:
            return
        visiting.add(name)
        for dependency in dependencies[name]:
            visit(dependency)
        visiting.remove(name)
        validated.add(name)

    for name in definitions:
        visit(name)
