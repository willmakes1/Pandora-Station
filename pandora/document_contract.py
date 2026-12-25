"""Compact office-tool contracts; content lives in saved specs, not tool schemas."""
from pathlib import PurePosixPath

DOCUMENT_OPERATIONS = {
    'document_help': {'required': (), 'optional': ('topic', 'offset', 'limit'), 'host_only': False,
        'purpose': 'read on-demand PDF, DOCX, spreadsheet or slide authoring guides and template catalog; no creation'},
    'document_template': {'required': ('name', 'path'), 'optional': ('output',), 'host_only': False,
        'purpose': 'save an editable document/workbook/presentation starter JSON at a NEW /work path; example data must be replaced, not verified results'},
    'document_build': {'required': ('path',), 'optional': (), 'host_only': False,
        'purpose': 'build actual PDF/DOCX/XLSX/PPTX from a saved /work JSON spec; persist new /data outputs, source and hash receipts; formulas need calculation and layout needs render review'},
    'document_edit': {'required': ('path',), 'optional': (), 'host_only': False,
        'purpose': 'apply saved /work edit JSON to an existing /data PDF/DOCX/XLSX/PPTX, guarded by its hash; retain the original and reopen a NEW revision. Read document_help topic=editing first'},
    'document_inspect': {'required': ('path',), 'optional': ('offset', 'limit'), 'host_only': False,
        'purpose': 'reopen a saved /data document/workbook/deck, inspect actual content, formulas and cached results with pagination; no aesthetic or calculation guarantee'},
    'document_render': {'required': ('path', 'output'), 'optional': ('offset', 'limit'), 'host_only': False,
        'purpose': 'render actual /data PDF/DOCX/XLSX/PPTX into PNG pages in a NEW /data output folder for review_artifact; return next page, no model inference'},
    'document_calculate': {'required': ('path', 'output'), 'optional': (), 'host_only': False,
        'purpose': 'recalculate an XLSX in isolated LibreOffice and save a NEW /data XLSX; inspect cached results and formula errors, retaining original workbook'},
}


DOCUMENT_RECOVERY = {
    'missing_spec': 'Use list to locate the saved /work JSON, or save it with write or document_template before document_build.',
    'invalid_spec': 'Read the saved /work JSON and correct the specification before building.',
    'invalid_template': 'Use document_help topic=templates to choose a starter and a matching output extension.',
    'source_conflict': 'Use list to find a new /work path whose parents are directories.',
    'invalid_output': 'Choose a new /data path with a matching extension and room for its .manifest.json file.',
    'output_conflict': 'Choose a new /data revision for both the output and its manifest. Preserve existing files.',
    'missing_directory': 'Use list_artifacts from the /data root to locate the saved output, or build it before inspection.',
    'missing_document': 'Use list_artifacts to locate the saved /data document, or build it before inspection.',
    'invalid_document': 'Select a saved, regular PDF, DOCX, PPTX or XLSX file under /data.',
}


def document_schema(operation):
    row = DOCUMENT_OPERATIONS[operation]
    fields = {
        'operation': {'type': 'string', 'enum': [operation]},
        'path': {'type': 'string', 'minLength': 1, 'description': 'Relative /work JSON for build/edit/template; relative /data document for inspect/render/calculate.'},
        'output': {'type': 'string', 'minLength': 1, 'description': 'NEW relative /data file for calculate/template, or NEW /data folder for page renders. Existing outputs are never overwritten.'},
        'name': {'type': 'string', 'minLength': 1, 'description': 'Exact name from document_help topic=templates.'},
        'topic': {'type': 'string', 'minLength': 1, 'description': 'overview, editing, pdf, docx, xlsx, pptx, verification, publishing, python, templates, or template:<name>.'},
        'offset': {'type': 'integer', 'minimum': 0},
        'limit': {'type': 'integer', 'minimum': 1, 'description': 'Read page size; help uses characters, inspect/render use records/pages. Continue returned pagination to inspect the entire artifact.'},
    }
    keys = ['operation', *row['required'], *row['optional']]
    return {'type': 'object', 'properties': {k: fields[k] for k in keys},
            'required': ['operation', *row['required']], 'additionalProperties': False}


def validate_document_request(operation, params):
    try:
        from .contract_validation import validate_contract
    except ImportError:
        from contract_validation import validate_contract
    validate_contract(params, document_schema(operation))
    result = dict(params)
    for field in ('path', 'output'):
        if field not in result:
            continue
        area = 'work' if field == 'path' and operation in {'document_build', 'document_edit', 'document_template'} else 'data'
        value = result[field]
        if value.startswith('/' + area + '/'):
            value = value[len(area) + 2:]
        if (not value or '\\' in value or ':' in value or value.startswith('/')
                or any(ord(c) < 32 for c in value) or any(p in ('', '.', '..') for p in value.split('/'))
                or PurePosixPath(value).as_posix() != value):
            raise ValueError(field + ' must be a relative /' + area + ' path without traversal.')
        result[field] = value
    return result
