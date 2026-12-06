"""Read-only checks of actual VM files; never execute or trust generated reports.

Source/structure checks are distinct from runtime, visual and physical testing.
The reader is the existing bounded VM file transport, not a host path chosen by AI.
"""
import ast
import hashlib
from html.parser import HTMLParser
import json
from pathlib import PurePosixPath
import posixpath
import re
from urllib.parse import unquote, urlsplit

from .mini_task_contract import relative_path

TEXT_LIMIT = 1024 * 1024
INVENTORY_LIMIT = 2000
FINDINGS_PER_FILE = 100
FINDINGS_PER_PAGE = 200
TEXT_TYPES = {'.py', '.html', '.htm', '.css', '.js', '.json', '.svg', '.md', '.txt'}


class _Page(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.title = ''; self.in_title = False; self.lang = False; self.viewport = False
        self.h1 = 0; self.refs = []; self.ids = set(); self.duplicates = []; self.missing_alt = 0
        self.empty_links = 0; self.labels = set(); self.controls = []; self.text = []
        self.images = 0; self.links = []

    def handle_starttag(self, tag, pairs):
        attrs = dict(pairs)
        if tag == 'title': self.in_title = True
        if tag == 'html': self.lang = bool(attrs.get('lang'))
        if tag == 'meta' and (attrs.get('name') or '').lower() == 'viewport': self.viewport = True
        if tag == 'h1': self.h1 += 1
        if tag == 'img' and 'alt' not in attrs: self.missing_alt += 1
        if tag in {'img', 'svg', 'video', 'canvas'}: self.images += 1
        if tag == 'a' and attrs.get('href'): self.links.append(attrs['href'])
        if tag == 'label' and attrs.get('for'): self.labels.add(attrs['for'])
        if tag in {'input', 'select', 'textarea'} and attrs.get('type') not in {'hidden', 'submit', 'button', 'reset'}:
            self.controls.append(attrs)
        if attrs.get('id'):
            if attrs['id'] in self.ids: self.duplicates.append(attrs['id'])
            self.ids.add(attrs['id'])
        for key in ('href', 'src', 'poster'):
            if attrs.get(key): self.refs.append(attrs[key])
        if tag == 'a' and attrs.get('href', '').strip() in {'', '#'}: self.empty_links += 1

    def handle_endtag(self, tag):
        if tag == 'title': self.in_title = False

    def handle_data(self, data):
        if self.in_title: self.title += data
        self.text.append(data)


def audit_file(path, raw, *, inventory, prefix='', inventory_complete=True, kind='auto'):
    """Return deterministic findings and evidence for one fully read source file."""
    suffix = PurePosixPath(path).suffix.lower()
    findings = []
    evidence = {'path': path, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest(),
                'finding_count': 0, 'error_count': 0, 'findings_truncated': False}
    def issue(code, message, level='warning'):
        evidence['finding_count'] += 1
        evidence['error_count'] += level == 'error'
        if len(findings) < FINDINGS_PER_FILE:
            findings.append({'path': path, 'code': code, 'severity': level, 'message': message})
        else:
            evidence['findings_truncated'] = True
    if not raw:
        issue('empty_file', 'The saved file is empty.', 'error')
    if suffix not in TEXT_TYPES:
        return evidence, findings
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError:
        issue('encoding', 'Expected UTF-8 text; could not analyze this source.', 'error')
        return evidence, findings
    if suffix == '.py':
        try:
            tree = ast.parse(text, filename=path)
            compile(tree, path, 'exec')  # Compile only; no imports or execution.
            evidence['syntax_valid'] = True
            evidence['test_functions'] = sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                and n.name.startswith('test_') for n in ast.walk(tree))
        except (SyntaxError, ValueError, RecursionError) as exc:
            evidence['syntax_valid'] = False
            issue('python_syntax', f'{exc.msg if isinstance(exc, SyntaxError) else exc} at line {getattr(exc, "lineno", "?")}', 'error')
    elif suffix in {'.html', '.htm'}:
        page = _Page(); page.feed(text); page.close()
        evidence.update(title=page.title.strip(), h1_count=page.h1)
        evidence.update(preview_elements=page.images, links=len(page.links))
        if kind == 'portfolio':
            if not page.images:
                issue('no_portfolio_previews', 'No image/video/SVG/canvas previews found. Add views of actual saved work; CSS or script-generated previews need visual review.')
            if not any(link.strip() not in {'', '#'} for link in page.links):
                issue('no_portfolio_links', 'No usable project or download links found. Link the actual editable source, deliverables or project detail pages.')
        for bad, code, message in (
            (not page.title.strip(), 'page_title', 'Add a useful page title.'),
            (not page.lang, 'page_language', 'Declare the document language.'),
            (not page.viewport, 'viewport', 'Add a mobile viewport declaration.'),
            (page.h1 != 1, 'main_heading', f'Expected one main heading; found {page.h1}.'),
            (page.missing_alt, 'image_alt', f'{page.missing_alt} image(s) have no alt attribute.'),
            (page.duplicates, 'duplicate_id', f'Duplicate IDs: {", ".join(page.duplicates[:8])}.'),
            (page.empty_links, 'placeholder_link', f'{page.empty_links} link(s) have an empty or # target.')):
            if bad: issue(code, message)
        for control in page.controls:
            if not (control.get('aria-label') or control.get('aria-labelledby') or control.get('id') in page.labels):
                issue('control_label', 'A form control has no detected associated label; inspect inline labels in the browser.')
        for ref in sorted(set(page.refs)):
            try: parts = urlsplit(ref)
            except ValueError:
                issue('invalid_link', 'Malformed asset/link URL.', 'error'); continue
            if parts.scheme or parts.netloc or ref.startswith('//'): continue
            local = unquote(parts.path)
            if not local:
                if parts.fragment and unquote(parts.fragment) not in page.ids:
                    issue('missing_anchor', 'Missing same-page target: #' + parts.fragment, 'error')
                continue
            target = posixpath.normpath(local.lstrip('/') if local.startswith('/') else posixpath.join(posixpath.dirname(path), local))
            if target.startswith('../') or target == '..' or (prefix and not (target == prefix or target.startswith(prefix+'/'))):
                issue('outside_audit_scope', f'Local target is outside this audit folder: {ref}.'); continue
            if local.endswith('/') or target in inventory and inventory[target].get('directory'):
                target = posixpath.normpath(target.rstrip('/') + '/index.html')
            if target not in inventory and inventory_complete:
                issue('missing_local_file', f'Local target does not exist in this inventory: {ref}.', 'error')
        if re.search(r'\b(lorem ipsum|coming soon|insert (?:image|text|title)|your (?:project|company) (?:here|name))\b', ' '.join(page.text), re.I):
            issue('placeholder_content', 'Placeholder copy remains; replace it with actual project content or clearly mark an unfinished section.')
    elif suffix == '.json':
        try:
            json.loads(text)
            evidence['json_valid'] = True
        except ValueError as exc:
            issue('json_syntax', str(exc)[:200], 'error')
    return evidence, findings


def audit_project(params, *, files, session_id, cancel, check):
    """Inventory and inspect a page of saved VM files; no model or user code runs."""
    prefix = params.get('path', '')
    area = params.get('area', 'work')
    kind = params.get('kind', 'auto')
    offset, limit = params.get('offset', 0), params.get('limit', 20)
    inventory, pending = {}, [prefix]
    complete = True
    while pending:
        check()
        if cancel.is_set(): raise InterruptedError('Project audit cancelled.')
        directory = pending.pop(0); page_offset = 0
        while True:
            check()
            if cancel.is_set(): raise InterruptedError('Project audit cancelled.')
            page = files.entries(session_id, area, directory, page_offset)
            for entry in page['entries']:
                name = entry.get('name', '')
                if '/' in name: raise ValueError('Invalid directory entry in VM audit.')
                relative_path(name)
                path = directory + '/' + name if directory else name
                inventory[path] = dict(entry)
                if entry.get('directory'): pending.append(path)
                if len(inventory) >= INVENTORY_LIMIT:
                    complete = False; break
            if not complete: break
            next_offset = page.get('next_offset')
            if next_offset is None: break
            if type(next_offset) is not int or next_offset <= page_offset:
                raise ValueError('VM directory paging did not advance.')
            page_offset = next_offset
        if not complete: break
    paths = sorted(path for path, row in inventory.items() if not row.get('directory'))
    selected = paths[offset:offset+limit]
    evidence, findings, skipped = [], [], []
    for path in selected:
        check()
        if cancel.is_set(): raise InterruptedError('Project audit cancelled.')
        row = inventory[path]
        if row.get('bytes', TEXT_LIMIT+1) > TEXT_LIMIT or PurePosixPath(path).suffix.lower() not in TEXT_TYPES:
            skipped.append({'path': path, 'reason': 'Binary/large file: use inspect_artifact and the appropriate CAD/Blender check.'})
            continue
        size, raw = files.read(session_id, area, path, maximum=TEXT_LIMIT)
        if size != len(raw):
            skipped.append({'path': path, 'reason': 'Source was not read completely.'}); continue
        item, issues = audit_file(path, raw, inventory=inventory, prefix=prefix, inventory_complete=complete, kind=kind)
        evidence.append(item); findings.extend(issues)
    if not paths:
        findings.append({'path': prefix, 'code': 'empty_project', 'severity': 'error', 'message': 'No project files found in this area/folder.'})
    if complete and offset == 0:
        suffixes = {PurePosixPath(path).suffix.lower() for path in paths}
        if kind == 'python' and not any(PurePosixPath(path).name.startswith('test_') and path.endswith('.py') for path in paths):
            findings.append({'path': prefix, 'code': 'no_tests', 'severity': 'warning', 'message': 'No test_*.py files found. Add behavioral tests and run them in the VM.'})
        if kind in {'web', 'portfolio'} and not suffixes & {'.html', '.htm'}:
            findings.append({'path': prefix, 'code': 'no_page', 'severity': 'error', 'message': 'No HTML page found in this folder.'})
        if kind == 'cad':
            for present, role in ((bool(suffixes & {'.step', '.stp'}), 'STEP solid'), ('.stl' in suffixes, 'STL export'),
                                  ('.py' in suffixes, 'editable source'), (bool(suffixes & {'.png', '.svg', '.jpg'}), 'preview')):
                if not present: findings.append({'path': prefix, 'code': 'missing_deliverable', 'severity': 'warning', 'message': 'No '+role+' found in this folder.'})
    next_offset = offset + len(selected) if offset + len(selected) < len(paths) else None
    findings_truncated = len(findings) > FINDINGS_PER_PAGE or any(e['findings_truncated'] for e in evidence)
    failed = any(e['error_count'] for e in evidence) or any(x['severity'] == 'error' for x in findings)
    finding_count = sum(e['finding_count'] for e in evidence) + sum(f['path'] == prefix for f in findings)
    return {'operation': 'audit_project', 'ok': True, 'scope': 'read_only_vm_project_audit', 'area': area,
            'path': prefix, 'kind': kind, 'files_in_inventory': len(paths), 'inventory_complete': complete,
            'offset': offset, 'next_offset': next_offset, 'evidence': evidence, 'skipped': skipped,
            'findings': findings[:FINDINGS_PER_PAGE], 'finding_count': finding_count,
            'findings_truncated': findings_truncated, 'checks_passed': not failed,
            'complete': complete and offset == 0 and next_offset is None and not skipped and not findings_truncated,
            'runtime_tests_executed': False, 'visual_review_performed': False,
            'correctness_verified': False,
            'next_step': 'Fix concrete findings, execute relevant tests/geometry checks in the VM, inspect rendered views, then rerun this audit after edits. Page next_offset; narrow the folder if inventory_complete is false. If findings_truncated, reduce limit or repair reported defects and rerun to reveal the remainder.',
            'limits': 'Per-file read evidence, not an atomic project snapshot. No execution, import resolution, browser interaction, aesthetic score, geometry proof or physical print certification. JSON reports are parsed as data, never trusted as proof.'}
