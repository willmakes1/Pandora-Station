"""Static checks of saved workspace source; never imports or executes that source."""
from __future__ import annotations

import ast
import builtins
import hashlib
import re
import symtable
from pathlib import PurePosixPath


BLENDER_MODULES = frozenset({'bpy', 'bmesh', 'mathutils', 'bpy_extras', 'harley_blender', 'harley_geometry'})
CAD_MODULES = frozenset({'cadquery', 'OCP', 'harley_cad'})


def _module_facts(source, tree):
    """Conservative binding observations, never a Python interpreter/linter."""
    table = symtable.symtable(source, '<source-edit>', 'exec')
    bound = {symbol.get_name() for symbol in table.get_symbols()
             if symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()}
    definitions = {node.name: node for node in tree.body
                   if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    imported = set()
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported.update(alias.asname or alias.name.split('.')[0] for alias in node.names)
    # Reflection/star imports/global assignment through another scope can
    # intentionally provide bindings that static source cannot prove absent.
    dynamic = any(isinstance(node, ast.ImportFrom) and any(alias.name == '*' for alias in node.names)
                  or isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                  and node.func.id in {'exec', 'eval', 'globals', 'locals', 'vars'}
                  for node in ast.walk(tree))
    external_globals = {name for node in ast.walk(tree) if isinstance(node, ast.Global) for name in node.names}
    references = []

    class References(ast.NodeVisitor):
        scope = table

        def visit_Name(self, node):
            if not isinstance(node.ctx, ast.Load):
                return
            try:
                symbol = self.scope.lookup(node.id)
            except KeyError:
                return
            if self.scope is table or symbol.is_global():
                references.append((node.id, node.lineno))

        def _body(self, node):
            child = next((item for item in self.scope.get_children()
                          if item.get_name() == node.name and item.get_lineno() == node.lineno), None)
            if child is None:
                return  # Unsupported syntax/scope: no inferred missing names.
            previous, self.scope = self.scope, child
            for statement in node.body:
                self.visit(statement)
            self.scope = previous

        def visit_FunctionDef(self, node):
            for value in [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]:
                if value is not None:
                    self.visit(value)
            self._body(node)

        visit_AsyncFunctionDef = visit_FunctionDef

        def visit_ClassDef(self, node):
            for value in [*node.decorator_list, *node.bases, *(item.value for item in node.keywords)]:
                self.visit(value)
            self._body(node)

        # Their own lexical bindings require separate scope matching; leave
        # these expressions alone instead of mistaking their locals for globals.
        def visit_Lambda(self, node): pass
        def visit_ListComp(self, node): pass
        def visit_SetComp(self, node): pass
        def visit_DictComp(self, node): pass
        def visit_GeneratorExp(self, node): pass

    References().visit(tree)
    return {'bound': bound, 'definitions': definitions, 'imported': imported,
            'dynamic': dynamic, 'external_globals': external_globals, 'references': references}


def _module_entrypoint(node):
    return (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name) and node.test.left.id == '__name__'
            and any(isinstance(value, ast.Constant) and value.value == '__main__'
                    for value in node.test.comparators))


def _early_function_calls(source, tree):
    """Calls to later module functions through a straight-line entrypoint.

    Only unconditional expression/assignment/return statements are followed;
    branches, loops, comprehensions, callbacks and unknown runtime effects are
    not inferred. This catches a duplicated module whose earlier entrypoint
    runs before the remaining helper definitions have been bound.
    """
    table = symtable.symtable(source, '<source-edit>', 'exec')
    functions = [node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    known = {node.name for node in functions}
    function_calls = {}

    def expression_calls(node):
        if node is None or isinstance(node, (ast.Lambda, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            return []
        if isinstance(node, ast.IfExp):
            return expression_calls(node.test)
        if isinstance(node, ast.BoolOp):
            return expression_calls(node.values[0])
        calls = []
        # All explicit arguments are evaluated before a call itself.
        for child in ast.iter_child_nodes(node):
            calls.extend(expression_calls(child))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in known:
            calls.append((node.func.id, node.lineno))
        return calls

    def statement_calls(node):
        return expression_calls(node.value) if isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign, ast.Return)) else []

    for node in functions:
        scope = next((child for child in table.get_children()
                      if child.get_name() == node.name and child.get_lineno() == node.lineno), None)
        function_calls[node.lineno] = []
        if scope is not None:
            for statement in node.body:
                for name, line in statement_calls(statement):
                    try:
                        if scope.lookup(name).is_global():
                            function_calls[node.lineno].append((name, line))
                    except KeyError:
                        pass
                if isinstance(statement, (ast.Return, ast.Raise)):
                    break
    bound, current, missing = set(dir(builtins)), {}, []

    def invoke(name, line, visited):
        if name not in bound:
            missing.append((name, line))
            return
        definition = current.get(name)
        if definition is None or definition.lineno in visited:
            return
        visited.add(definition.lineno)
        for target, location in function_calls.get(definition.lineno, ()):
            invoke(target, location, visited)

    def binding_names(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return {node.name}
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            return {alias.asname or alias.name.split('.')[0] for alias in node.names}
        # Conditional bindings are possible, so treat them as present instead
        # of claiming a definite failure through an unknown branch.
        names = set()
        for child in ast.walk(node):
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                names.add(child.id)
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(child.name)
            elif isinstance(child, (ast.Import, ast.ImportFrom)):
                names.update(alias.asname or alias.name.split('.')[0] for alias in child.names)
        return names

    def statements(body):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                bound.add(node.name)
                current[node.name] = node
                continue
            if _module_entrypoint(node):
                statements(node.body)
                continue
            for name, line in statement_calls(node):
                invoke(name, line, set())
            for name in binding_names(node):
                bound.add(name)
                current.pop(name, None)
    statements(tree.body)
    return missing


def source_edit_diagnostic(path, before, candidate, *, start_line=None, end_line=None, replacement=None):
    """Find narrow, introduced source-edit regressions without executing code.

    This is not a general undefined-name checker or correctness proof. Existing
    unresolved names, conditional/dynamic bindings, locals and intentional
    complete rewrites without retained missing dependencies remain permitted.
    """
    if not isinstance(path, str) or not path.lower().endswith('.py') or before == candidate:
        return None
    try:
        previous_tree, candidate_tree = ast.parse(before), ast.parse(candidate)
        previous = _module_facts(before, previous_tree)
        after = _module_facts(candidate, candidate_tree)
    except (SyntaxError, ValueError, RecursionError):
        return None  # Existing syntax/staged-repair checks own these cases.
    common = {'source': 'pandora.workspace_source', 'path': path,
              'origin': 'candidate_source', 'source_sha256': hashlib.sha256(candidate.encode('utf8')).hexdigest(),
              'analysis_scope': 'Static introduced edit regression; no source executed or rewritten.'}
    if (type(start_line) is int and type(end_line) is int and isinstance(replacement, str)
            and not (start_line == 1 and end_line == len(before.splitlines()))):
        try:
            inserted = ast.parse(replacement)
        except (SyntaxError, ValueError, RecursionError):
            inserted = None
        preserved = [node for node in previous_tree.body
                     if node.end_lineno < start_line or node.lineno > end_line]
        if inserted is not None:
            kept_defs = {node.name for node in preserved
                         if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
            copied = [node for node in inserted.body
                      if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name in kept_defs]
            if (copied and any(isinstance(node, (ast.Import, ast.ImportFrom)) for node in inserted.body)
                    and any(_module_entrypoint(node) for node in inserted.body)
                    and any(_module_entrypoint(node) for node in preserved)):
                return dict(common, reason='module_inserted_into_partial_range',
                    message='The partial replacement inserts another module with retained helper definitions and a second entrypoint. '
                            'Use the exact intended numbered range, or replace the entire current file explicitly.',
                    names=sorted({node.name for node in copied}), line=start_line,
                    replacement_lines=len(replacement.splitlines()),
                    replaced_lines=end_line-start_line+1, context=source_context(candidate, start_line))
    if after['dynamic']:
        return None
    removed = ((set(previous['definitions']) | previous['imported']) - after['bound']
               - after['external_globals'] - set(dir(builtins)))
    missing = [(name, line) for name, line in after['references'] if name in removed]
    if missing:
        name, line = missing[0]
        return dict(common, reason='removed_referenced_binding', names=sorted({item[0] for item in missing}),
                    message=f'The edit removes the module binding {name!r} but retains a global reference to it. '
                            'Preserve or replace the dependency, or remove/update its actual callers in the same edit.',
                    line=line, context=source_context(candidate, line))
    prior_early = {name for name, _ in _early_function_calls(before, previous_tree)}
    newly_early = [(name, line) for name, line in _early_function_calls(candidate, candidate_tree)
                   if name not in prior_early and name not in after['external_globals']]
    if newly_early:
        name, line = newly_early[0]
        return dict(common, reason='function_used_before_definition',
                    names=sorted({item[0] for item in newly_early}), line=line,
                    message=f'The edited script calls {name!r} through its entrypoint before the remaining definition is reached. '
                            'Restore/move the dependency before its caller or correct the actual replacement range.',
                    context=source_context(candidate, line))
    # Only newly introduced direct module calls are definite here. A function
    # body may intentionally resolve an externally supplied global when invoked.
    def missing_module_calls(tree, facts):
        unknown = []
        for node in tree.body:
            value = node.value if isinstance(node, (ast.Expr, ast.Assign, ast.AnnAssign)) else None
            if (isinstance(value, ast.Call) and isinstance(value.func, ast.Name)
                    and value.func.id not in facts['bound'] | facts['external_globals']
                    and value.func.id not in vars(builtins)):
                unknown.append((value.func.id, value.lineno))
        return unknown
    old_missing = {name for name, _ in missing_module_calls(previous_tree, previous)}
    introduced = [(name, line) for name, line in missing_module_calls(candidate_tree, after) if name not in old_missing]
    if introduced:
        name, line = introduced[0]
        return dict(common, reason='introduced_unbound_module_call', names=sorted({item[0] for item in introduced}),
                    message=f'The edit introduces the direct module call {name!r} without a definition or import. '
                            'Read the current source and add its actual binding or correct the call.',
                    line=line, context=source_context(candidate, line))
    return None


def source_context(source, line, column=None):
    lines, context = source.splitlines(), []
    if type(line) is not int or not 1 <= line <= len(lines):
        return context
    for number in range(max(1, line - 1), min(len(lines), line + 1) + 1):
        text = lines[number - 1]
        cursor = column if number == line else None
        start = max(0, (cursor or 1) - 81) if len(text) > 240 else 0
        context.append({'line': number, 'column_start': start + 1,
                        'text': text[start:start + 240], 'truncated': len(text) > 240})
    return context


def syntax_check(path, source, *, origin='saved_workspace_file'):
    """Compile-only diagnostic pinned to exact UTF-8 source, with numbered context."""
    if not isinstance(path, str) or not isinstance(source, str):
        raise ValueError('Syntax checking requires a source path and text.')
    result = {'source': 'pandora.workspace_source', 'path': path,
              'source_sha256': hashlib.sha256(source.encode('utf8')).hexdigest(),
              'origin': origin, 'status': 'syntax_valid', 'ok': True}
    try:
        compile(source, path, 'exec', dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError) as exc:
        line = getattr(exc, 'lineno', None)
        # A very long source line stays bounded, with the displayed columns
        # recorded; the full saved/candidate source hash is never truncated.
        context = source_context(source, line, getattr(exc, 'offset', None))
        result.update(status='syntax_error', ok=False, error_type=type(exc).__name__,
            message=str(getattr(exc, 'msg', str(exc)))[:500], line=line,
            column=getattr(exc, 'offset', None), end_line=getattr(exc, 'end_lineno', None),
            end_column=getattr(exc, 'end_offset', None), context=context)
    return result


def runtime_failure_context(files, stderr):
    """Locate a reported traceback in exact input source, without trusting stderr.

    A process can print fabricated traceback text. This supplies source for
    inspection, not proof that the reported exception or line actually ran.
    """
    if not isinstance(stderr, str):
        return None
    matches = list(re.finditer(r'File ["\']/work/([^"\'\r\n]+)["\'], line ([0-9]{1,12})\b', stderr))
    for match in reversed(matches):
        path, line = match.group(1), int(match.group(2))
        source = files.get(path)
        if not isinstance(source, str):
            continue
        context = source_context(source, line)
        if context:
            return {'source': 'pandora.workspace_source', 'status': 'reported_runtime_source_context',
                    'path': path, 'line': line, 'source_sha256': hashlib.sha256(source.encode('utf8')).hexdigest(),
                    'origin': 'execution_input_snapshot', 'location_source': 'untrusted_process_stderr',
                    'exception_cause_verified': False, 'context': context}
    return None


def _local_modules(files, current, node):
    """Resolve only files already in the same saved snapshot, never host paths."""
    parent = PurePosixPath(current).parent
    candidates = []
    if isinstance(node, ast.Import):
        names = [item.name for item in node.names]
        bases = [parent, PurePosixPath('.')]
    else:
        names = [node.module] if node.module else []
        names.extend('.'.join(filter(None, (node.module, item.name))) for item in node.names if item.name != '*')
        if node.level:
            base = parent
            for _ in range(node.level - 1):
                base = base.parent
            bases = [base]
        else:
            bases = [parent, PurePosixPath('.')]
    for name in names:
        for base in bases:
            target = base.joinpath(*name.split('.'))
            for candidate in (target.with_suffix('.py').as_posix(), (target / '__init__.py').as_posix()):
                if candidate in files and candidate not in candidates:
                    candidates.append(candidate)
    return candidates


def script_runtime_plan(files, path, operation, available, *, args=(), timeout_seconds=None, candidate_path=None):
    """Select only for explicit run_script; pinned operations report mismatches.

    Analysis follows statically declared imports in saved local helpers. It
    cannot infer dynamic imports or prove which conditional branch will run.
    Runtime capabilities are supplied by the executor, never by source text.
    """
    report = {'source': 'pandora.workspace_source', 'status': 'ready', 'path': path,
              'requested_operation': operation, 'execution_started': False,
              'source_origin': 'candidate_source' if candidate_path == path else 'saved_workspace_file',
              'available_runtimes': {name: available.get(name) is True for name in ('python', 'cad_python', 'blender')},
              'analysis_scope': 'Static declared imports and saved local dependencies; dynamic imports are not inferred.'}
    if path not in files:
        report.update(status='source_missing', diagnostic='The requested source file is not in the saved workspace.')
        return report
    report['source_sha256'] = hashlib.sha256(files[path].encode('utf8')).hexdigest()
    pending, checked, imports = [path], {}, set()
    while pending:
        current = pending.pop(0)
        if current in checked:
            continue
        origin = 'candidate_source' if current == candidate_path else 'saved_workspace_file'
        check = syntax_check(current, files[current], origin=origin)
        checked[current] = check['source_sha256']
        if not check['ok']:
            report.update(status='syntax_error', syntax_check=check,
                diagnostic=(('Unsaved candidate' if origin == 'candidate_source' else 'Saved source') +
                            f" has a syntax error at {current}:{check.get('line')}:{check.get('column')}; no script executed."))
            return report
        tree = ast.parse(files[current], filename=current)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, ast.Import):
                groups = [(ast.Import(names=[item]), item.name.split('.')[0]) for item in node.names]
            else:
                groups = [(node, node.module.split('.')[0] if node.module and not node.level else None)]
            for imported, root in groups:
                local = _local_modules(files, current, imported)
                pending.extend(name for name in local if name not in checked and name not in pending)
                if not local and root:
                    imports.add(root)
    report['source_files'] = [{'path': name, 'sha256': digest} for name, digest in list(checked.items())[:32]]
    report['source_files_truncated'] = len(checked) > 32
    vision = imports & {'cv2', 'harley_cv'}
    report['runtime_imports'] = sorted(imports & (BLENDER_MODULES | CAD_MODULES | vision))
    blender, cad = bool(imports & BLENDER_MODULES), bool(imports & CAD_MODULES)
    if blender and cad:
        report.update(status='runtime_mismatch', required_runtime='mixed',
            diagnostic='Saved dependencies declare both Blender and CAD runtime imports. No single installed runner supplies both; split the runtime stages or revise the imports. No script executed.')
        return report
    required = 'blender' if blender else 'cad_python' if cad else 'python'
    report['required_runtime'] = required
    resolved = ('run_blender' if blender else 'run_python') if operation == 'run_script' else operation
    report['resolved_operation'] = resolved
    mismatch = (resolved == 'run_python' and blender) or (resolved == 'run_blender' and cad)
    if mismatch:
        report.update(status='runtime_mismatch',
            diagnostic=f'Saved imports require {required}; the explicitly selected {operation} was not switched and no script executed.')
        if report['available_runtimes'][required]:
            parameters = {'operation': 'run_blender' if blender else 'run_python', 'path': path}
            if args:
                parameters['args'] = list(args)
            if timeout_seconds is not None:
                parameters['timeout_seconds'] = timeout_seconds
            report['corrected_call'] = {'action': 'mini_task', 'parameters': parameters}
        return report
    # Ubuntu's cv2 extension uses the distribution NumPy ABI. Avoid placing
    # CadQuery's private NumPy ahead of it for independent vision scripts.
    selected = ('blender' if resolved == 'run_blender' else
                'cad_python' if report['available_runtimes']['cad_python'] and (cad or not vision) else 'python')
    report['selected_runtime'] = selected
    if not report['available_runtimes'][selected] or cad and not report['available_runtimes']['cad_python']:
        report.update(status='runtime_unavailable',
            diagnostic=f'The required {required if cad or blender else selected} runtime is unavailable in this guest. No script executed.')
    return report
