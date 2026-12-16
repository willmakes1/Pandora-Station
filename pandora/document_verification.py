"""Interpret fixed document receipts without importing any document libraries.

The executor already reopened and hashed outputs outside the authoring process.
This module binds those facts to the recorded tool call; project_verification
then rehashes the current saved files. Document text is never treated as proof.
"""
from pathlib import PurePosixPath
import re


DOCUMENT_OPERATIONS = frozenset({'document_build', 'document_edit', 'document_inspect', 'document_render', 'document_calculate'})
DOCUMENT_SUFFIXES = frozenset({'.pdf', '.docx', '.pptx', '.xlsx'})


def _path(value, area='data'):
    if isinstance(value, str) and value.startswith('/' + area + '/'):
        value = value[len(area)+2:]
    if (not isinstance(value, str) or not value or '\\' in value or ':' in value
            or any(ord(c) < 32 for c in value) or any(p in {'', '.', '..'} for p in value.split('/'))):
        raise ValueError('Invalid document evidence path')
    return value


def _identity(row):
    if (not isinstance(row, dict) or row.get('area') not in {'work', 'data'}
            or not isinstance(row.get('sha256'), str) or re.fullmatch('[0-9a-f]{64}', row['sha256']) is None
            or type(row.get('bytes')) is not int or row['bytes'] <= 0):
        raise ValueError('Document evidence lacks a valid saved-file identity')
    path = _path(row.get('path'), row['area'])
    if path != row['path']:
        raise ValueError('Document evidence paths must be canonical relative names')
    return {key: row[key] for key in ('area', 'path', 'sha256', 'bytes')}


def _success(value):
    if not isinstance(value, dict):
        raise ValueError('Document receipt or inspection is missing')
    if (any(value.get(key) for key in ('error', 'errors', 'failure'))
            or any(key in value and value[key] is not True for key in ('ok', 'passed', 'success'))):
        raise ValueError('Document receipt reports a failed operation or errors')


def _count(value, field):
    count = value.get(field)
    if type(count) is not int or count < 0:
        raise ValueError('Document inspection has missing or invalid ' + field)
    return count


def _inspection(value, identity):
    _success(value)
    format = PurePosixPath(identity['path']).suffix.lower().lstrip('.')
    if ('.' + format not in DOCUMENT_SUFFIXES or value.get('format') != format
            or value.get('sha256') != identity['sha256'] or value.get('bytes') != identity['bytes']):
        raise ValueError('Document readback does not identify the exact saved output')
    if format in {'pdf', 'pptx'}:
        field = 'page_count' if format == 'pdf' else 'slide_count'
        count = _count(value, field)
        if count < 1 or value.get('total_count') != count:
            raise ValueError('Document readback has no consistent pages/slides')
    elif format == 'docx':
        if _count(value, 'total_count') < 1:
            raise ValueError('Word document readback is empty')
        for field in ('paragraph_count', 'table_count', 'image_count'):
            _count(value, field)
    else:
        if not isinstance(value.get('sheets'), list) or not value['sheets']:
            raise ValueError('Workbook inspection has no sheets')
        formulas = _count(value, 'formula_count')
        cached = _count(value, 'cached_formula_count')
        missing = _count(value, 'missing_cached_formula_count')
        errors = _count(value, 'formula_error_count')
        if cached > formulas or missing != formulas-cached:
            raise ValueError('Workbook formula-cache counts are inconsistent')
        if not isinstance(value.get('formula_errors'), list) or errors < len(value['formula_errors']):
            raise ValueError('Workbook error evidence is incomplete or inconsistent')
        if errors or value['formula_errors']:
            raise ValueError('Workbook contains formula or cell errors')
    return format


def document_receipt(result, parameters):
    """Validate a completed same-session activity already selected by the host."""
    _success(result)
    operation = result.get('operation')
    if operation not in DOCUMENT_OPERATIONS or parameters.get('operation') != operation:
        raise ValueError('Not a fixed document tool call')
    if (result.get('exit_code') != 0 or result.get('execution_started') is not True
            or result.get('execution_scope') != 'offline_sandbox_documents'
            or result.get('reopened') is not True or result.get('correctness_verified') is not False):
        raise ValueError('Missing successful fixed document execution/readback evidence')
    tool = result.get('document_tool')
    _success(tool)
    if (tool.get('source') != 'pandora.documents' or tool.get('operation') != operation
            or tool.get('reopened') is not True or tool.get('correctness_verified') is not False):
        raise ValueError('Missing fixed document receipt provenance')
    area = 'work' if operation in {'document_build', 'document_edit'} else 'data'
    source_path = _path(parameters.get('path'), area)
    if tool.get('path') != source_path:
        raise ValueError('Document receipt source differs from its recorded call')
    if not isinstance(result.get('evidence'), list) or not result['evidence']:
        raise ValueError('Document receipt has no persisted-file evidence')
    rows = [_identity(row) for row in result['evidence']]
    indexed = {(row['area'], row['path']): row for row in rows}
    if any(indexed[(row['area'], row['path'])] != row for row in rows):
        raise ValueError('Document receipt conflicts on repeated file identities')
    source = indexed.get((area, source_path))
    if (source is None or source['sha256'] != result.get('source_sha256')
            or source['sha256'] != tool.get('source_sha256')):
        raise ValueError('Document receipt source hash is missing or inconsistent')
    if not isinstance(result.get('outputs'), list) or not isinstance(tool.get('artifacts'), list):
        raise ValueError('Document output declarations are missing')
    outputs = [_identity(row) for row in result['outputs']]
    if any(row['area'] != 'data' for row in outputs):
        raise ValueError('Document outputs must be saved in /data')
    declarations = [{key: row[key] for key in ('path', 'sha256', 'bytes')} for row in outputs]
    assets = tool.get('source_assets', [])
    if not isinstance(assets, list) or (operation != 'document_build' and assets):
        raise ValueError('Unexpected source-asset declarations')
    asset_rows = []
    for asset in assets:
        if not isinstance(asset, dict) or asset.get('provenance') != 'captured_local_image_bytes':
            raise ValueError('Document source asset lacks captured-byte provenance')
        asset_rows.append(_identity(dict(asset, area='data')))
    edit_sources = []
    if operation == 'document_edit':
        original = tool.get('edited_source')
        if not isinstance(original, dict):
            raise ValueError('Document edit has no original-file identity')
        edit_sources = [_identity(dict(original, area='data'))]
        if (edit_sources[0]['path'] == tool.get('output') or
                PurePosixPath(edit_sources[0]['path']).suffix.lower() != PurePosixPath(str(tool.get('output'))).suffix.lower()):
            raise ValueError('Edited output must be a distinct revision of the same document format')
    elif tool.get('edited_source'):
        raise ValueError('Unexpected edited-source declaration')
    if tool['artifacts'] != declarations or rows != [source, *edit_sources, *asset_rows, *outputs]:
        raise ValueError('Document output declarations disagree with host-attested files')
    output = None
    if operation != 'document_inspect':
        output = _path(tool.get('output'))
        if operation not in {'document_build', 'document_edit'} and output != _path(parameters.get('output')):
            raise ValueError('Document output differs from its recorded call')
        manifest = output + ('/manifest.json' if operation == 'document_render' else '.manifest.json')
        if not outputs or outputs[-1]['path'] != manifest or tool.get('manifest_path') != manifest:
            raise ValueError('Document receipt has no matching persisted manifest')
    elif outputs:
        raise ValueError('Read-only document inspection cannot claim new outputs')
    if operation in {'document_build', 'document_edit', 'document_calculate'}:
        if [row['path'] for row in outputs] != [output, output + '.manifest.json']:
            raise ValueError('Built/calculated document output list is inconsistent')
        readback_path = output
    elif operation == 'document_render' and not source_path.lower().endswith('.pdf'):
        readback_path = output + '/document.pdf'
    else:
        readback_path = source_path
    identity = indexed.get(('data', readback_path))
    if identity is None:
        raise ValueError('No current file identity accompanies document readback')
    inspection = result.get('inspection')
    if tool.get('inspection') != inspection:
        raise ValueError('Document readback summaries disagree')
    format = _inspection(inspection, identity)
    calculated = False
    if operation == 'document_calculate':
        if format != 'xlsx' or tool.get('recalculated') is not True:
            raise ValueError('Calculation receipt does not confirm an XLSX recalculation')
        calculated = (result.get('calculation_verified') is True
                      and inspection['missing_cached_formula_count'] == 0
                      and inspection['cached_formula_count'] == inspection['formula_count'])
        if not calculated:
            raise ValueError('Workbook recalculation lacks complete verified cached results')
    return {'evidence': rows, 'identity': identity, 'inspection': inspection,
            'format': format, 'operation': operation, 'calculated': calculated}


def verify_document_coverage(required, checks, current, *, area):
    """Require readback of every declared document and calculations when needed."""
    findings, summaries = [], []
    if area != 'data':
        findings.append('Document verification requires area=data for the saved deliverables.')
    documents = {path for path in required if PurePosixPath(path).suffix.lower() in DOCUMENT_SUFFIXES}
    if not documents:
        findings.append('Declare at least one PDF, DOCX, PPTX or XLSX document deliverable.')
    covered = {(row['area'], row['path']) for check in checks for row in check['evidence']}
    for path in sorted(required):
        if (area, path) not in covered:
            findings.append('Declared document/supporting file lacks fixed document evidence: ' + path)
    identities = {(row['area'], row['path']): row for row in current}
    for path in sorted(documents):
        identity = identities.get((area, path))
        matching = [check for check in checks if identity is not None and check['identity'] == identity]
        if not matching:
            findings.append('Document needs successful fixed readback of its current bytes: ' + path)
            continue
        # All supplied matching readbacks must agree. A later receipt cannot
        # disguise an error or incomplete cache observation in another check.
        summary = {'path': path, 'sha256': identity['sha256'], 'format': matching[0]['format'],
                   'readback_activities': [check['id'] for check in matching],
                   'structural_readback_verified': True, 'visual_quality_verified': False}
        if matching[0]['format'] == 'xlsx':
            counts = {(check['inspection']['formula_count'], check['inspection']['cached_formula_count'],
                       check['inspection']['missing_cached_formula_count'], check['inspection']['formula_error_count'])
                      for check in matching}
            if len(counts) != 1:
                findings.append('Workbook readbacks disagree on current formula/cache statistics: ' + path)
            formulas = matching[0]['inspection']['formula_count']
            calculated = any(check['calculated'] for check in matching)
            if formulas and not calculated:
                findings.append('Workbook formulas require document_calculate evidence for this exact current output: ' + path)
            summary.update(formula_count=formulas, calculation_verified=calculated,
                           calculation_activities=[check['id'] for check in matching if check['calculated']])
        summaries.append(summary)
    return findings, summaries
