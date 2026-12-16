"""Explicit runtime file dependencies for reusable workflows.

Declarations describe export scope, not filesystem access or permission grants.
The normal workspace transport verifies actual files when a package is made.
"""
from copy import deepcopy
from pathlib import PurePosixPath


def resource_schema():
    return {'type': 'array', 'items': {'type': 'object', 'required': ['path'],
        'additionalProperties': False, 'properties': {
            'path': {'type': 'string', 'pattern': r'^/(work|data)/[^\r\n]+$'},
            'description': {'type': 'string'}}}}


def validate_resources(value):
    """Keep exact names and all contents; reject only unsafe/ambiguous paths."""
    if not isinstance(value, list):
        raise ValueError('Workflow resources must be an array of path declarations.')
    seen = set()
    reserved = {'CON', 'PRN', 'AUX', 'NUL', *(f'COM{i}' for i in range(1, 10)),
                *(f'LPT{i}' for i in range(1, 10))}
    for row in value:
        if (not isinstance(row, dict) or 'path' not in row or set(row) - {'path', 'description'}
                or ('description' in row and not isinstance(row['description'], str))):
            raise ValueError('Each workflow resource needs path and an optional text description.')
        path = row['path']
        if (not isinstance(path, str) or not path.startswith(('/work/', '/data/'))
                or any(c in path for c in '\\:<>"|?*') or any(ord(c) < 32 for c in path)):
            raise ValueError('Workflow resources need an explicit /work/... or /data/... path.')
        parts = path.split('/')[1:]
        if (len(parts) < 2 or PurePosixPath(path).as_posix() != path
                or any(p in ('', '.', '..') or p.endswith((' ', '.'))
                       or p.split('.')[0].upper() in reserved for p in parts)):
            raise ValueError('Workflow resource paths must be portable, without traversal or ambiguous names.')
        if path.casefold() in seen:
            raise ValueError('Workflow resource paths must be unique across supported platforms.')
        seen.add(path.casefold())
    return deepcopy(value)
