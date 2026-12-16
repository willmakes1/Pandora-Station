"""Targeted edits of saved documents; originals and unrelated ZIP parts stay intact.

This is a declarative data editor, never a macro/script runner. The caller owns
the /data boundary, revision hash guard and receipt. Office parts are edited in
place within a new package instead of rebuilding a document from extracted text.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from pathlib import Path
import posixpath
import re
import tempfile
import zipfile

NS = {
    'w': 'http://schemas.openxmlformats.org/wordprocessingml/2006/main',
    'a': 'http://schemas.openxmlformats.org/drawingml/2006/main',
    'p': 'http://schemas.openxmlformats.org/presentationml/2006/main',
    'm': 'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
    'r': 'http://schemas.openxmlformats.org/officeDocument/2006/relationships',
    'rel': 'http://schemas.openxmlformats.org/package/2006/relationships',
    'ct': 'http://schemas.openxmlformats.org/package/2006/content-types',
}
MAX_PACKAGE_BYTES = 256 * 1024**2


def _object(value, required, optional=()):
    if not isinstance(value, dict) or set(required) - value.keys() or value.keys() - set(required) - set(optional):
        raise ValueError('Edit fields must be ' + ', '.join(required) + ('; optional: ' + ', '.join(optional) if optional else ''))
    return value


def _integer(value, label, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(label + ' must be an integer >= ' + str(minimum))
    return value


def _text(value):
    if not isinstance(value, str) or any(not (c in '\t\n\r' or 32 <= ord(c) <= 0xD7FF or
            0xE000 <= ord(c) <= 0xFFFD or 0x10000 <= ord(c) <= 0x10FFFF) for c in value):
        raise ValueError('Replacement text must contain valid XML text characters')
    return value


def _xml(data):
    from lxml import etree
    if b'<!DOCTYPE' in data.upper() or b'<!ENTITY' in data.upper():
        raise ValueError('Office XML cannot declare DTDs or entities')
    return etree.fromstring(data, parser=etree.XMLParser(resolve_entities=False, no_network=True, huge_tree=False))


def _bytes(tree):
    from lxml import etree
    return etree.tostring(tree, encoding='UTF-8', xml_declaration=True, standalone=True)


def _part(base, relationship):
    if relationship.get('TargetMode') == 'External':
        raise ValueError('An edit target cannot be an external relationship')
    target = relationship.get('Target', '')
    if not target or '\\' in target or ':' in target:
        raise ValueError('Invalid Office package relationship')
    name = posixpath.normpath(target.lstrip('/') if target.startswith('/') else posixpath.join(base, target))
    if name == '..' or name.startswith('../'):
        raise ValueError('Office relationship escaped its package')
    return name


def _at(items, index, label):
    index = _integer(index, label)
    if index >= len(items):
        raise ValueError(label + ' is outside the inspected document')
    return items[index]


def _paragraph_text(node, prefix):
    pieces = []
    for child in node.iter():
        if child.tag == '{' + NS[prefix] + '}t':
            pieces.append(child.text or '')
        elif child.tag in {'{' + NS[prefix] + '}br', '{' + NS[prefix] + '}cr'}:
            pieces.append('\n')
        elif child.tag == '{' + NS[prefix] + '}tab':
            pieces.append('\t')
    return ''.join(pieces)


def _replace_paragraph(node, prefix, expected, text):
    """Explicit paragraph replacement keeps paragraph/first-run formatting.

    Reject embedded fields, links and drawings rather than silently deleting
    them. Different formatting within the replaced paragraph is intentionally
    collapsed; unrelated paragraphs and package parts are unchanged.
    """
    from lxml import etree
    _text(expected); _text(text)
    if _paragraph_text(node, prefix) != expected:
        raise ValueError('Paragraph text changed or the wrong target was selected; inspect it again')
    ns = NS[prefix]
    permitted = {'p', 'pPr', 'r', 'rPr', 't', 'tab', 'br', 'cr', 'endParaRPr'}
    for child in node.iter():
        local = etree.QName(child).localname
        # Formatting subtrees may contain arbitrary style declarations.
        if any(etree.QName(p).localname in {'pPr', 'rPr', 'endParaRPr'} for p in child.iterancestors()):
            continue
        if etree.QName(child).namespace != ns or local not in permitted:
            raise ValueError('Target paragraph contains fields, links or embedded content; use a narrower native-library edit')
    first_run = node.find('{' + ns + '}r')
    style = first_run.find('{' + ns + '}rPr') if first_run is not None else None
    style = deepcopy(style) if style is not None else None
    for child in list(node):
        if etree.QName(child).localname not in {'pPr', 'endParaRPr'}:
            node.remove(child)
    # DrawingML endParaRPr must remain after the runs.
    tail = node.find('{' + ns + '}endParaRPr')
    if tail is not None:
        node.remove(tail)
    for index, line in enumerate(text.replace('\r\n', '\n').replace('\r', '\n').split('\n')):
        if index:
            if prefix == 'w':
                etree.SubElement(etree.SubElement(node, '{' + ns + '}r'), '{' + ns + '}br')
            else:
                etree.SubElement(node, '{' + ns + '}br')
        run = etree.SubElement(node, '{' + ns + '}r')
        if style is not None:
            run.append(deepcopy(style))
        for part_index, part in enumerate(line.split('\t') if prefix == 'w' else [line]):
            if part_index:
                etree.SubElement(run, '{' + ns + '}tab')
            element = etree.SubElement(run, '{' + ns + '}t')
            element.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')
            element.text = part
    if tail is not None:
        node.append(tail)


def _docx(parts, edits):
    tree = _xml(parts['word/document.xml'])
    body = tree.find('w:body', NS)
    for edit in edits:
        _object(edit, ('op', 'paragraph', 'expected_text', 'text'), ('table', 'row', 'column'))
        if edit['op'] != 'replace_text':
            raise ValueError('DOCX supports op=replace_text')
        parent = body
        if 'table' in edit:
            if 'row' not in edit or 'column' not in edit:
                raise ValueError('Table edits require table, row and column indices')
            table = _at(body.findall('w:tbl', NS), edit['table'], 'table')
            if table.find('.//w:gridSpan', NS) is not None or table.find('.//w:vMerge', NS) is not None:
                raise ValueError('Tables containing merged cells need an explicit native-library edit')
            row = _at(table.findall('w:tr', NS), edit['row'], 'row')
            parent = _at(row.findall('w:tc', NS), edit['column'], 'column')
            if parent.find('w:tcPr/w:gridSpan', NS) is not None or parent.find('w:tcPr/w:vMerge', NS) is not None:
                raise ValueError('Merged DOCX cells need an explicit native-library edit')
        elif 'row' in edit or 'column' in edit:
            raise ValueError('row/column require a table index')
        paragraph = _at(parent.findall('w:p', NS), edit['paragraph'], 'paragraph')
        _replace_paragraph(paragraph, 'w', edit['expected_text'], edit['text'])
    parts['word/document.xml'] = _bytes(tree)


def _pptx(parts, edits):
    presentation = _xml(parts['ppt/presentation.xml'])
    relationships = {item.get('Id'): item for item in _xml(parts['ppt/_rels/presentation.xml.rels'])}
    slides = presentation.findall('p:sldIdLst/p:sldId', NS)
    changed = {}
    for edit in edits:
        _object(edit, ('op', 'slide', 'shape_id', 'paragraph', 'expected_text', 'text'))
        if edit['op'] != 'replace_text':
            raise ValueError('PPTX supports op=replace_text')
        index = _integer(edit['slide'], 'slide', 1) - 1
        slide = _at(slides, index, 'slide')
        name = _part('ppt', relationships[slide.get('{' + NS['r'] + '}id')])
        tree = changed.setdefault(name, _xml(parts[name]))
        shape_id = str(_integer(edit['shape_id'], 'shape_id', 1))
        shapes = [shape for shape in tree.findall('.//p:sp', NS)
                  if shape.find('p:nvSpPr/p:cNvPr', NS) is not None
                  and shape.find('p:nvSpPr/p:cNvPr', NS).get('id') == shape_id]
        if len(shapes) != 1:
            raise ValueError('shape_id must identify one inspected text shape')
        paragraph = _at(shapes[0].findall('p:txBody/a:p', NS), edit['paragraph'], 'paragraph')
        _replace_paragraph(paragraph, 'a', edit['expected_text'], edit['text'])
    parts.update({name: _bytes(tree) for name, tree in changed.items()})


def _xlsx(parts, edits):
    from lxml import etree
    from openpyxl.utils.cell import coordinate_to_tuple, get_column_letter, range_boundaries
    workbook = _xml(parts['xl/workbook.xml'])
    relationships = _xml(parts['xl/_rels/workbook.xml.rels'])
    relations = {item.get('Id'): item for item in relationships}
    sheets = {item.get('name'): _part('xl', relations[item.get('{' + NS['r'] + '}id')])
              for item in workbook.findall('m:sheets/m:sheet', NS)}
    changed = {}
    ns = NS['m']
    for edit in edits:
        _object(edit, ('op', 'sheet', 'cell'), ('value', 'formula'))
        if edit['op'] != 'set_cell' or ('value' in edit) == ('formula' in edit):
            raise ValueError('XLSX set_cell requires exactly one of value or formula')
        if edit['sheet'] not in sheets or not isinstance(edit['cell'], str) or not re.fullmatch('[A-Z]{1,3}[1-9][0-9]{0,6}', edit['cell']):
            raise ValueError('Choose an existing sheet and an uppercase A1 cell address')
        address = edit['cell']; row_number, column = coordinate_to_tuple(address)
        if row_number > 1048576 or column > 16384:
            raise ValueError('Cell is outside XLSX bounds')
        name = sheets[edit['sheet']]
        tree = changed.setdefault(name, _xml(parts[name]))
        for span in [*tree.findall('m:mergeCells/m:mergeCell', NS), *tree.findall('.//m:f[@ref]', NS)]:
            bounds = range_boundaries(span.get('ref'))
            if bounds[0] <= column <= bounds[2] and bounds[1] <= row_number <= bounds[3]:
                if span.tag.endswith('}f') or (column, row_number) != (bounds[0], bounds[1]):
                    raise ValueError('Cell belongs to a merged or grouped formula range; edit it with a native-library operation')
        data = tree.find('m:sheetData', NS)
        if data is None:
            raise ValueError('Worksheet has no cell data container')
        rows = data.findall('m:row', NS)
        row = next((r for r in rows if r.get('r') == str(row_number)), None)
        if row is None:
            row = etree.Element('{' + ns + '}row', r=str(row_number))
            insert_at = next((i for i, r in enumerate(rows) if int(r.get('r')) > row_number), len(rows))
            data.insert(insert_at, row)
        cells = row.findall('m:c', NS)
        cell = next((c for c in cells if c.get('r') == address), None)
        if cell is None:
            cell = etree.Element('{' + ns + '}c', r=address)
            insert_at = next((i for i, c in enumerate(cells) if coordinate_to_tuple(c.get('r'))[1] > column), len(cells))
            row.insert(insert_at, cell)
        formula = cell.find('m:f', NS)
        if any(key in cell.attrib for key in ('cm', 'vm')) or cell.find('m:extLst', NS) is not None:
            raise ValueError('Cell contains extension metadata; use a native-library edit with preservation checks')
        if formula is not None and formula.get('t') in {'shared', 'array', 'dataTable'}:
            raise ValueError('Grouped formulas require a native-library edit')
        for child in list(cell):
            if child.tag in {'{' + ns + '}' + key for key in ('f', 'v', 'is')}:
                cell.remove(child)
        cell.attrib.pop('t', None)
        if 'formula' in edit:
            formula = _text(edit['formula'])
            if not formula.startswith('=') or len(formula) < 2:
                raise ValueError('formula must begin with = and contain an expression')
            etree.SubElement(cell, '{' + ns + '}f').text = formula[1:]
        else:
            value = edit['value']
            if isinstance(value, str):
                if len(_text(value)) > 32767:
                    raise ValueError('XLSX text cells cannot exceed 32767 characters')
                cell.set('t', 'inlineStr')
                text = etree.SubElement(etree.SubElement(cell, '{' + ns + '}is'), '{' + ns + '}t')
                text.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve'); text.text = value
            elif type(value) is bool:
                cell.set('t', 'b'); etree.SubElement(cell, '{' + ns + '}v').text = '1' if value else '0'
            elif type(value) in (int, float) and math.isfinite(value):
                etree.SubElement(cell, '{' + ns + '}v').text = str(value)
            elif value is not None:
                raise ValueError('Cell value must be text, a finite number, boolean or null')
        dimension = tree.find('m:dimension', NS)
        if dimension is not None:
            left, top, right, bottom = range_boundaries(dimension.get('ref', address))
            dimension.set('ref', f'{get_column_letter(min(left, column))}{min(top, row_number)}:{get_column_letter(max(right, column))}{max(bottom, row_number)}')
    # A changed input can affect formulas on any sheet. Never retain stale caches.
    for name in sheets.values():
        tree = changed.get(name)
        if tree is None:
            tree = _xml(parts[name])
        formulas = tree.findall('.//m:c[m:f]', NS)
        for cell in formulas:
            for cached in cell.findall('m:v', NS):
                cell.remove(cached)
        if formulas or name in changed:
            parts[name] = _bytes(tree)
    calc = workbook.find('m:calcPr', NS)
    if calc is None:
        calc = etree.Element('{' + ns + '}calcPr')
        later = {'oleSize', 'customWorkbookViews', 'pivotCaches', 'smartTagPr', 'smartTagTypes',
                 'webPublishing', 'fileRecoveryPr', 'webPublishObjects', 'extLst'}
        index = next((i for i, child in enumerate(workbook) if etree.QName(child).localname in later), len(workbook))
        workbook.insert(index, calc)
    calc.set('fullCalcOnLoad', '1'); calc.set('forceFullCalc', '1')
    parts['xl/workbook.xml'] = _bytes(workbook)
    removed = []
    for rel in list(relationships):
        if rel.get('Type', '').endswith('/calcChain'):
            name = _part('xl', rel); removed.append('/' + name)
            parts.pop(name, None); relationships.remove(rel)
    if removed:
        parts['xl/_rels/workbook.xml.rels'] = _bytes(relationships)
        types = _xml(parts['[Content_Types].xml'])
        for item in list(types):
            if item.get('PartName') in removed:
                types.remove(item)
        parts['[Content_Types].xml'] = _bytes(types)


def _office(source, target, edits, format):
    with zipfile.ZipFile(source) as archive:
        entries = archive.infolist()
        names = [entry.filename for entry in entries]
        if len(entries) > 10000 or len(names) != len(set(names)) or sum(item.file_size for item in entries) > MAX_PACKAGE_BYTES:
            raise ValueError('Office package is oversized or contains duplicate members')
        if any(item.flag_bits & 1 for item in entries):
            raise ValueError('Encrypted Office packages are unsupported')
        if any(name.lower().startswith('_xmlsignatures/') or 'vbaproject' in name.lower() for name in names):
            raise ValueError('Signed or macro-enabled Office packages need an explicit separate workflow')
        parts = {entry.filename: archive.read(entry) for entry in entries}
    {'docx': _docx, 'pptx': _pptx, 'xlsx': _xlsx}[format](parts, edits)
    with zipfile.ZipFile(target, 'w') as archive:
        for entry in entries:
            if entry.filename in parts:
                archive.writestr(entry, parts[entry.filename])


def _pdf(source, target, edits):
    import fitz
    with fitz.open(str(source)) as document:
        if document.needs_pass:
            raise ValueError('Encrypted PDF cannot be edited')
        for edit in edits:
            _object(edit, ('op', 'pages'), ('degrees',))
            pages = edit['pages']
            if not isinstance(pages, list) or not pages or any(type(p) is not int or not 1 <= p <= len(document) for p in pages):
                raise ValueError('PDF pages must be nonempty one-based page numbers from the current document')
            if edit['op'] == 'select_pages' and 'degrees' not in edit:
                document.select([page - 1 for page in pages])
            elif edit['op'] == 'rotate_pages' and type(edit.get('degrees')) is int and edit['degrees'] in (90, 180, 270):
                for page in set(pages):
                    current = document[page - 1]; current.set_rotation((current.rotation + edit['degrees']) % 360)
            else:
                raise ValueError('PDF supports select_pages or rotate_pages with degrees 90/180/270')
        document.save(str(target), garbage=3, deflate=True)


def edit_document(source, output, spec):
    """Create a new revision only after all edits succeed and it can be reopened."""
    _object(spec, ('source', 'source_sha256', 'output', 'edits'))
    edits = spec['edits']
    if not isinstance(edits, list) or not edits or any(not isinstance(edit, dict) for edit in edits):
        raise ValueError('edits must be a nonempty list of declarative operations')
    source, output = Path(source), Path(output)
    def source_hash():
        digest = hashlib.sha256()
        with source.open('rb') as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        return digest.hexdigest()
    if source_hash() != spec['source_sha256']:
        raise ValueError('Source document revision changed')
    format = source.suffix.lower().lstrip('.')
    if format not in {'docx', 'pptx', 'xlsx', 'pdf'} or output.suffix.lower() != source.suffix.lower():
        raise ValueError('Editing requires a new output with the same supported document extension')
    if output.exists() or output.is_symlink():
        raise FileExistsError('Edited output already exists; choose a new revision')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.pandora-edit-', dir=output.parent) as folder:
        staged = Path(folder) / ('edited.' + format)
        if format == 'pdf':
            _pdf(source, staged, edits)
        else:
            _office(source, staged, edits, format)
        if __package__:
            from .harley_documents import _inspect
            from .document_spreadsheets import _exclusive_publish
        else:
            from harley_documents import _inspect
            from document_spreadsheets import _exclusive_publish
        inspection = _inspect(staged)
        if source_hash() != spec['source_sha256']:
            raise ValueError('Source document changed during editing')
        _exclusive_publish(staged, output)
    return {'inspection': inspection, 'edit_count': len(edits),
            'warnings': ['Text replacement keeps paragraph and first-run styling; render the new revision to review layout.']
                if format in {'docx', 'pptx'} else ['Formula caches invalidated; recalculate before relying on formula results.']
                if format == 'xlsx' else ['PDF editing covers page selection and rotation; content/layout editing needs a source document.']}
