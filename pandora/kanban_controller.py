"""Bind the visual workbench to authoritative stores and ordinary controllers."""
from copy import deepcopy
import csv
import json
from pathlib import Path
from threading import Thread, RLock
from html import escape
import uuid
import math

from PyQt6.QtCore import QObject, QTimer, Qt, pyqtSignal, QSignalBlocker
from PyQt6.QtWidgets import QWidget, QDialog, QVBoxLayout, QHBoxLayout, QPlainTextEdit, QPushButton, QTextBrowser, QMessageBox

from .config import DATA, atomic_json, read_json
from .harness_profiles import harness_profile, profile_updates, validate_profile_changes, setting_application, RESTART_SETTINGS


def profile_with_layout(settings, path=None):
    profile = harness_profile(settings)
    saved = read_json(path or DATA / 'harness_layout.json', {})
    if isinstance(saved, dict):
        for node in profile['graph']['nodes']:
            position = saved.get(node['id'])
            if (isinstance(position, list) and len(position) == 2
                    and all(type(v) in (int, float) and math.isfinite(v) for v in position)):
                node['position'] = position
    return profile


def receipt_card(row, kind):
    """Do not copy large code/context/receipt trees into Qt list-item values."""
    from .task_progress import receipt_progress
    result = {key: row[key] for key in ('id', 'revision', 'status', 'updated_at', 'workflow_revision', 'reason', 'error') if key in row}
    result['title'] = row.get('title') or (row.get('plan') or {}).get('summary') or (row.get('plan') or {}).get('action') or row['id']
    result['_record_ref'] = kind
    result.update(receipt_progress(row, kind))
    return result


def trial_overview(root):
    """Read small progress/CSV files, never replay the reasoning/event stream."""
    rows = []
    if not root.exists():
        return rows
    for folder in sorted((p for p in root.iterdir() if p.is_dir()), reverse=True)[:12]:
        try:
            progress = read_json(folder / 'progress.json', {})
            results = []
            path = folder / 'results.csv'
            if path.is_file():
                with path.open(encoding='utf-8-sig', newline='') as handle:
                    results = list(csv.DictReader(handle))
            rows.append({'id': folder.name, 'title': 'Visual trial · ' + folder.name,
                'status': progress.get('status', 'recorded'), 'progress': progress,
                'attempts': len(results), 'outcomes': [r.get('outcome', '') for r in results],
                'report_directory': str(folder), 'record_type': 'trial'})
        except (OSError, ValueError, TypeError):
            continue
    return rows


class KanbanController(QObject):
    completed = pyqtSignal(int, object, str)

    def __init__(self, controller):
        super().__init__(controller.window)
        self.controller = controller; self.panel = controller.window.kanban_panel
        self.callbacks = {}; self.ticket = 0; self.loading = False; self.dialogs = []
        self._refresh_pending = False
        self._view_task = None
        self._pending_busy = False; self._reviewing_pending = False; self._pending_lock = RLock(); self.task_offset = 0
        self.pending_path = DATA / 'harness_pending.json'
        self._profile_loading = False
        self._graph_after_save = None
        self.panel.confirm_close = self.confirm_close
        self.panel.requested.connect(self.command)
        self.completed.connect(self._complete, Qt.ConnectionType.QueuedConnection)
        self.timer = QTimer(self); self.timer.setInterval(1000); self.timer.timeout.connect(self.apply_pending); self.timer.start()

    def _background(self, work, done=None):
        self.ticket += 1; ticket = self.ticket
        self.callbacks[ticket] = done
        def run():
            value, error = None, ''
            try:
                value = work()
            except Exception as exc:
                error = str(exc)
            try:
                self.completed.emit(ticket, value, error)
            except RuntimeError:
                pass
        Thread(target=run, name='Pandora Harness records', daemon=True).start()

    def _complete(self, ticket, value, error):
        callback = self.callbacks.pop(ticket, None)
        if getattr(self.controller, '_closed', False):
            return
        try:
            if callback:
                callback(value, error)
            elif error:
                self.panel.status.setText(error)
            else:
                self.refresh()
        except Exception as exc:
            self.loading = False; self._pending_busy = False
            self.panel.status.setText('Harness view: ' + str(exc))

    def refresh(self, *, after_change=False):
        if self.loading:
            # One follow-up read suffices even if several changes land together.
            self._refresh_pending |= after_change
            return
        if not self.panel.isVisible() or getattr(self.controller, '_closed', False):
            return
        self.loading = True; memory = self.controller.memory; offset = self.task_offset
        agent_name = self.controller.current().get('persona_name') or 'Agent'
        strip = getattr(self.controller.window, 'work_status_strip', None)
        task_id = self._view_task or getattr(strip, 'snapshot', {}).get('task_id')
        def read():
            tasks = memory.harness_records(offset=offset, limit=101)
            snapshot = {'tasks': tasks[:100], 'task_offset': offset, 'task_has_next': len(tasks) > 100,
                        'agent_name': agent_name, 'agenda': memory.current_agenda()}
            # Storage pages are ID-ordered. A newly saved card can be on any page.
            if task_id and not offset and len(tasks) > 100 and not any(t['id'] == task_id for t in tasks[:100]):
                extra = memory.harness_records(ident=task_id)
                if extra:
                    snapshot['tasks'].append(extra[0])
                    snapshot['pinned_task'] = task_id
            # A damaged run journal or unavailable auxiliary source must not
            # blank an otherwise healthy task board or offer stale controls.
            unavailable = []
            for key, load in (
                ('workflows', lambda: memory.harness_records('workflows', limit=100)),
                ('runs', lambda: [receipt_card(row, 'run') for row in memory.harness_records('runs', limit=50)]),
                ('skills', lambda: memory.list_skills(include_disabled=True, limit=200)),
                ('activities', lambda: [receipt_card(row, 'activity') for row in memory.list_activities(limit=30)]),
                ('trials', lambda: trial_overview(DATA / 'visual_trials' / 'runs'))):
                try:
                    snapshot[key] = load()
                except (OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                    unavailable.append(f'{key} ({type(exc).__name__})')
            snapshot['message'] = ('Unavailable: ' + ', '.join(unavailable) if unavailable else
                                   'Saved work · workflow runs pin their revision · current work is not interrupted by editing')
            return snapshot
        def done(value, error):
            self.loading = False
            if self._refresh_pending or offset != self.task_offset:
                self._refresh_pending = False
                self.refresh()
            elif error:
                self.panel.status.setText('Records unavailable: ' + error)
            elif self.panel.isVisible():
                if self.panel.snapshot != value:
                    self.panel.set_snapshot(value)
                if self._view_task is not None:
                    self.panel.reveal_task(self._view_task)
                    self._view_task = None
        self._background(read, done)

    def command(self, command, row):
        try:
            if command == 'refresh':
                return self.refresh()
            if command == 'task_changed':
                return self.refresh(after_change=True)
            if command == 'view_task':
                self.task_offset = 0
                self._view_task = row['id']
                return self.refresh(after_change=True)
            if command == 'task_page':
                self._view_task = None
                self.task_offset = max(0, int(row['offset'])); return self.refresh()
            if command == 'record':
                request = row['_view_request']; content = {k: v for k, v in row.items() if k != '_view_request'}
                return self._background(lambda: json.dumps(self._full_record(content), ensure_ascii=False, indent=2, default=str),
                    lambda value, error: self.panel.set_record(request, error or value))
            if command == 'pending':
                return self._review_pending()
            if command in {'templates', 'workspace_templates'}:
                return self._templates()
            if command == 'learn_workflow':
                if row.get('record_type') != 'task' or not row.get('id'):
                    self.panel.status.setText('Select a task first, then choose Draft from runs.')
                    return
                from .workflow_suggestions import recent_draft
                memory, task_id = self.controller.memory, row['id']
                def show_draft(value, error):
                    if not value or error:
                        self.panel.status.setText(error or 'No match yet. Look for two checked sequences or the same inspection and check on two inputs.')
                        return
                    draft = deepcopy(value['definition'])
                    draft.pop('id', None)
                    self._workflow(draft)
                    self.panel.status.setText(f"Draft from {value['repeats']} checked runs. Review the inputs before saving.")
                return self._background(lambda: recent_draft(memory, task_id), show_draft)
            if command == 'phase_starters':
                from PyQt6.QtWidgets import QInputDialog
                from .research_workflows import phase_starters
                starters = phase_starters()
                title, selected = QInputDialog.getItem(self.panel, 'Phase starters', 'Open a draft',
                    [entry['title'] for entry in starters], editable=False)
                if selected:
                    draft = deepcopy(next(entry for entry in starters if entry['title'] == title))
                    draft.pop('id', None)
                    return self._workflow(draft)
                return
            if command in {'export_package', 'import_package'}:
                from .harness_packages_ui import HarnessPackageDialog
                dialog = HarnessPackageDialog(self.controller, mode='export' if command == 'export_package' else 'import',
                                              queue_changes=self._queue)
                dialog.exec()
                if dialog.imported: self.refresh(after_change=True)
                return
            if command in {'export_project_example', 'import_project_example'}:
                from .project_examples_ui import ProjectExampleDialog
                project_id = row.get('id') if row.get('record_type') == 'task' else None
                if row.get('record_type') == 'workflow': project_id = 'workflow:' + row['id']
                dialog = ProjectExampleDialog(self.controller,
                    mode='export' if command == 'export_project_example' else 'import',
                    project_id=project_id, queue_changes=self._queue)
                dialog.exec()
                if command == 'import_project_example' and dialog.result: self.refresh(after_change=True)
                return
            if command == 'trials':
                return self.controller.open_visual_trials()
            if command == 'limits':
                window = self.controller.window
                window._navigate('agent')
                return window.agent_sections.reveal(window.limits_panel)
            if command in {'profile', 'workspace_harness'}:
                if command == 'profile':
                    self.panel.show_editor(0)
                editor = self.panel.editor_widget
                if editor is not None and (command == 'workspace_harness' or editor._definition.get('id') == 'core-harness'):
                    self.panel.workspace_tabs.setCurrentIndex(0)
                    return
                if self._profile_loading or not self._can_replace_graph():
                    return
                self._profile_loading = True
                baseline = deepcopy(self.controller.current())
                def loaded(value, error):
                    self._profile_loading = False
                    if error:
                        self.panel.status.setText(error)
                    elif self.panel.editor_widget is editor and self._can_replace_graph():
                        self._profile(value, baseline)
                        if command == 'profile':
                            self.panel.workspace_tabs.setCurrentIndex(0)
                return self._background(lambda: profile_with_layout(baseline), loaded)
            if command == 'catalog':
                from .tools_skills_ui import show_tools_skills, capability_catalog
                return show_tools_skills(self.controller.memory, self.controller.window,
                    catalog_provider=lambda: capability_catalog(self.controller.current(), self.controller.idle.engine.policy),
                    on_edit=lambda: self.panel.open_records(1))
            if command == 'new_task':
                return self._task({})
            if command == 'checklist':
                if row.get('record_type') != 'task':
                    raise ValueError('Select a task first.')
                def show(value, error):
                    if error:
                        self.panel.status.setText(error); return
                    from .project_brief_ui import checklist_html
                    dialog = QDialog(self.panel); dialog.setWindowTitle('Completion checks'); dialog.resize(680, 540)
                    layout = QVBoxLayout(dialog); browser = QTextBrowser(); browser.setOpenExternalLinks(False)
                    browser.setHtml(checklist_html(value)); layout.addWidget(browser)
                    close = QPushButton('Close'); close.clicked.connect(dialog.accept); layout.addWidget(close)
                    dialog.exec()
                return self._background(lambda: self.controller.memory.work_brief(row['id']), show)
            if command == 'phase':
                if row.get('record_type') != 'task': raise ValueError('Select a task first.')
                return self._phase(row)
            if command == 'new_workflow':
                return self._workflow({})
            if command == 'history':
                return self._history(row)
            if command == 'fork':
                return self._fork(row)
            if command == 'move':
                found = next((r for r in self.panel.snapshot.get('tasks', []) if r['id'] == row['id']), None)
                if found:
                    return self._task(found | {'status': row['status']})
            if command == 'edit':
                if row.get('record_type') == 'task': return self._task(row)
                if row.get('record_type') == 'workflow': return self._workflow(row)
                if row.get('record_type') == 'skill':
                    # list_skills intentionally omits source/steps. Retrieve the
                    # real current revision before exposing an editable form.
                    def loaded(value, error):
                        if error or not value:
                            self.panel.status.setText(error or 'This skill is no longer available.'); return
                        if value.get('revision') != row.get('revision'):
                            self.panel.status.setText('This skill changed; showing its latest saved revision.')
                        self._skill(value)
                    return self._background(lambda: self.controller.memory.get_skill(row['id']), loaded)
                return self.inspect_record(row)
            if command == 'inspect_run':
                return self.inspect_record(row)
            if command == 'focus':
                if row.get('record_type') != 'task':
                    raise ValueError('Select a task to focus on next.')
                return self._queue({'focus': {'id': row['id'], 'expected_revision': row['revision']}})
            if command == 'execute':
                return self.execute(row)
        except Exception as exc:
            self.panel.status.setText(str(exc))

    def _task(self, row):
        from .kanban_ui import TaskDialog
        dialog = TaskDialog(row, self.panel.snapshot.get('tasks', []), self.controller.window,
                            agent_name=self.panel.agent_name)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            fields = dialog.fields()
            self._background(lambda: self.controller.memory.save_work_item(fields, expected_revision=row.get('revision', 0)))

    def _workflow(self, row):
        from .harness_editor import HarnessEditor
        if not self._can_replace_graph():
            return
        row = deepcopy(row)
        fields = {key: deepcopy(row[key]) for key in ('id', 'title', 'description', 'graph', 'lifecycle',
            'managed_by', 'origin', 'created_by', 'last_editor', 'forked_from') if key in row}
        editor = HarnessEditor(fields if row else None, self.panel, embedded=True)
        def save(value):
            definition = {key: field for key, field in value.items()
                          if key in {'id', 'title', 'description', 'graph', 'managed_by', 'lifecycle'}}
            if row.get('id'): definition['id'] = row['id']
            editor.setEnabled(False)
            def done(saved, error):
                if not error:
                    row.update(saved)
                self._graph_save_done(editor, saved, error, 'Workflow saved. Run it separately when ready.')
            self._background(lambda: self.controller.memory.save_harness_workflow(definition, expected_revision=row.get('revision', 0)), done)
        editor.saved.connect(save)
        self.panel.embed_harness_editor(editor, activate=True)

    def _fork(self, row):
        if row.get('record_type') != 'workflow':
            raise ValueError('Select a saved workflow to copy.')
        if not self._can_replace_graph(): return
        def done(value, error):
            if error:
                self.panel.status.setText(error); return
            self._workflow(value); self.refresh()
            self.panel.status.setText('Linked draft copy saved. Activate it in workflow Settings when ready; no work started.')
        self._background(lambda: self.controller.memory.fork_harness_workflow(row['id'], row['revision'], source='user'), done)

    def _history(self, row):
        from .harness_history_ui import HarnessHistoryDialog
        kind = {'task': 'tasks', 'workflow': 'workflows'}.get(row.get('record_type'))
        if kind is None: raise ValueError('Select a task or workflow to inspect its history.')
        row = deepcopy(row)
        dialog = HarnessHistoryDialog(row, self.panel, agent_name=self.panel.agent_name)
        self.dialogs.append(dialog)
        alive = [True]; ticket = [0]
        def load(offset):
            ticket[0] += 1; request = ticket[0]
            dialog.status.setText('Loading saved revisions…'); dialog.restore.setEnabled(False)
            def read():
                memory = self.controller.memory
                current = memory.harness_records(kind, ident=row['id'])
                if not current: raise ValueError('This saved record is no longer available.')
                records = memory.harness_history(kind, row['id'], offset=offset, limit=101)
                related = [receipt_card(run, 'run') for run in memory.harness_records('runs', limit=500)
                    if run.get('task_id' if kind == 'tasks' else 'workflow_id') == row['id']]
                return records, related, current[0]
            def done(value, error):
                if not alive[0] or request != ticket[0]: return
                if error: dialog.status.setText(error)
                else:
                    row.update(value[2]); dialog.row.update(value[2])
                    dialog.set_records(value[0], offset, value[1])
            self._background(read, done)
        def restore(revision):
            answer = QMessageBox.question(dialog, 'Restore saved revision',
                'Create a new draft workflow or paused task from this revision? Existing runs stay unchanged; completion evidence will not be restored.',
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
            if answer != QMessageBox.StandardButton.Yes: return
            dialog.setEnabled(False)
            def done(value, error):
                if not alive[0]: return
                dialog.setEnabled(True)
                if error:
                    dialog.status.setText(error + ' Use Refresh to review the latest saved revision before trying again.'); return
                row.update(value); dialog.row.update(value); self.refresh(); load(0)
            self._background(lambda: self.controller.memory.restore_harness_revision(kind, row['id'], revision,
                expected_revision=row['revision'], source='user'), done)
        dialog.load_requested.connect(load); dialog.restore_requested.connect(restore)
        load(0)
        try: dialog.exec()
        finally:
            alive[0] = False; self.dialogs.remove(dialog); dialog.deleteLater()

    def _phase(self, row):
        from .phase_workflow_ui import TaskPhaseDialog
        dialog = TaskPhaseDialog(row, self.panel.snapshot.get('workflows', []), self.controller.window)
        if dialog.exec() != QDialog.DialogCode.Accepted:
            return
        request = dialog.request()
        state = row.get('phase_state') or {}
        def work():
            from .harness_workflows import execute_harness
            if state.get('active_run_id'):
                runs = self.controller.memory.harness_records('runs', ident=state['active_run_id'])
                if not runs: raise ValueError('The source run is unavailable; refresh this task.')
                request.update(from_run_id=runs[0]['id'], from_run_revision=runs[0]['revision'])
            elif not state:
                runs = [r for r in self.controller.memory.harness_all_records('runs') if r.get('task_id') == row['id']]
                if runs:
                    latest = max(runs, key=lambda run: (run.get('updated_at', ''), run['id']))
                    request.update(from_run_id=latest['id'], from_run_revision=latest['revision'])
            return execute_harness(self.controller.memory, request, source='user')
        def done(value, error):
            self.panel.status.setText(error or 'Phase saved. Work is not started or interrupted.')
            if not error: self.refresh()
        self._background(work, done)

    def _profile(self, profile, baseline):
        from .harness_editor import HarnessEditor
        editor = HarnessEditor(deepcopy(profile), self.panel, mode='profile', embedded=True)
        editor.templates_requested.connect(self._templates)
        def save(definition):
            try:
                updates = profile_updates(profile, definition)
                positions = {node['id']: node['position'] for node in definition['graph']['nodes']}
                editor.setEnabled(False)
                def done(_, error):
                    if not error:
                        profile.update(deepcopy(definition)); baseline.update(updates)
                    message = ('Saved · settings wait for a safe boundary; active trials keep their settings.'
                               if updates else 'Graph layout saved. No model or trial settings changed.')
                    self._graph_save_done(editor, definition, error, message)
                def layout_done(_, error):
                    if error or not updates:
                        return done(None, error)
                    self._queue({'settings': updates, 'baseline': {k: baseline.get(k) for k in updates}}, done=done)
                self._background(lambda: atomic_json(DATA / 'harness_layout.json', positions), layout_done)
            except Exception as exc:
                self._graph_save_done(editor, None, str(exc), '')
        editor.saved.connect(save)
        self.panel.embed_harness_editor(editor, activate=False)

    def _can_replace_graph(self):
        editor = self.panel.editor_widget
        if editor is None:
            return True
        if not editor.isEnabled():
            self.panel.status.setText('Wait for this draft to finish saving.'); return False
        if editor.dirty:
            result = QMessageBox.question(self.panel, 'Unsaved Harness draft',
                'Discard the current graph draft? Choose Cancel to keep it and save first.',
                QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel)
            return result == QMessageBox.StandardButton.Discard
        return True

    def _graph_save_done(self, editor, saved, error, message):
        editor.setEnabled(True)
        if not error:
            definition = {k: deepcopy(v) for k, v in saved.items()
                          if k in {'id', 'title', 'description', 'graph', 'mode', 'managed_by', 'lifecycle',
                                   'origin', 'created_by', 'last_editor', 'forked_from'}}
            editor.mark_saved(definition)
            self.refresh()
        editor.status.setText(error or message)
        self.panel.status.setText(error or message)
        followup, self._graph_after_save = self._graph_after_save, None
        if not error and followup:
            followup()

    def _templates(self, stage=''):
        from .harness_templates_ui import TemplateLibraryDialog
        library = self.panel.template_widget
        if library is None:
            library = TemplateLibraryDialog(self.panel, stage=stage, embedded=True)
            self.panel.embed_template_library(library, activate=False)
        elif stage:
            library.open_stage(stage)
        self.panel.show_editor(1)

    def confirm_close(self, on_success):
        """Keep embedded drafts visible until saved or deliberately discarded."""
        library = self.panel.template_widget
        def templates():
            if library is not None:
                library.confirm_close(on_success)
            else:
                on_success()
        editor = self.panel.editor_widget
        if editor is not None and not editor.isEnabled():
            self.panel.status.setText('Wait for the Harness draft to finish saving before closing.'); return
        if editor is None or not editor.dirty:
            return templates()
        answer = QMessageBox.question(self.panel, 'Unsaved Harness draft',
            'Save the current Harness draft before closing?',
            QMessageBox.StandardButton.Save | QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel)
        if answer == QMessageBox.StandardButton.Save:
            self._graph_after_save = templates
            editor.accept()
            # Invalid drafts emit no save signal. Keep editing instead of closing later.
            if editor.isEnabled():
                self._graph_after_save = None
        elif answer == QMessageBox.StandardButton.Discard:
            templates()

    def _queue(self, request, done=None):
        # A single pending change bundle is explicit and durable across restarts.
        request = deepcopy(request) | {'request_id': uuid.uuid4().hex}
        def save():
            with self._pending_lock:
                current = read_json(self.pending_path, {})
                if current:
                    raise ValueError('A Harness change is already pending. Use Pending changes to review or discard it.')
                atomic_json(self.pending_path, request)
        self._background(save, done or (lambda _, error: self.panel.status.setText(error or 'Saved · applies after current work reaches a safe boundary')))

    def _safe_boundary(self):
        c = self.controller
        if getattr(c, '_closed', False) or getattr(c, '_memory_startup_pending', False):
            return False
        if callable(getattr(c, '_recovery_blocked', None)) and c._recovery_blocked():
            return False
        if getattr(c, 'job', None) and c.job.is_alive() or getattr(c, 'idle', None) and c.idle.working():
            return False
        return getattr(c, '_visual_trial_token', None) is None

    @staticmethod
    def _conflicts(request, current):
        return [key for key, value in request.get('settings', {}).items()
                if current.get(key) != value and current.get(key) != request.get('baseline', {}).get(key)]

    def _review_pending(self):
        current = deepcopy(self.controller.current())
        def show(request, error):
            if error or not request:
                self.panel.status.setText(error or 'No pending Harness changes.'); return
            dialog = QDialog(self.controller.window); dialog.setWindowTitle('Pending Harness changes'); dialog.resize(780, 560)
            layout = QVBoxLayout(dialog); text = QTextBrowser(); layout.addWidget(text)
            lines = ['<h3>Saved changes</h3><p>Current work keeps its settings. Changes wait until work finishes and the current trial batch ends.</p>']
            for key, value in request.get('settings', {}).items():
                conflict = key in self._conflicts(request, current)
                def display(v): return escape(str(v))[:5000].replace('\n', '<br>')
                lines.append(f'<h4>{escape(key)}</h4><p>{escape(setting_application(key))}</p>'
                    f'<p><b>Before:</b> {display(request.get("baseline", {}).get(key))}<br>'
                    f'<b>Current:</b> {display(current.get(key))}<br><b>Proposed:</b> {display(value)}</p>'
                    + ('<p><b>Conflict:</b> this control changed since the edit. Discard this request, then reopen the editor to revise it.</p>' if conflict else ''))
            if request.get('focus'):
                lines.append('<p><b>Next task:</b> ' + escape(request['focus']['id']) + '</p>')
            for template in request.get('templates', []):
                lines.append('<p><b>Template:</b> ' + escape(template['id']) + '<br>Source hash: '
                             + escape(template['source_hash']) + '<br>Imported revision will apply at the safe boundary.</p>')
            text.setHtml(''.join(lines)); row = QHBoxLayout(); layout.addLayout(row)
            discard = QPushButton('Discard pending request'); close = QPushButton('Close')
            discard.setToolTip('Remove only this pending request. Already saved settings, tasks and running work are kept.')
            def remove():
                if self._pending_busy:
                    self.panel.status.setText('A change is being applied; reopen Pending changes when it finishes.'); return
                self._pending_busy = True
                def work():
                    with self._pending_lock:
                        if read_json(self.pending_path, {}) != request:
                            raise ValueError('The pending request changed; review it again.')
                        atomic_json(self.pending_path, {})
                def done(value, error):
                    self._pending_busy = False; self.panel.status.setText(error or 'Pending request discarded; saved work is unchanged.')
                self._background(work, done); dialog.accept()
            discard.clicked.connect(remove); close.clicked.connect(dialog.reject)
            row.addWidget(discard); row.addStretch(); row.addWidget(close)
            self._reviewing_pending = True
            try:
                dialog.exec()
            finally:
                self._reviewing_pending = False
        self._background(lambda: read_json(self.pending_path, {}), show)

    def apply_pending(self):
        if self._pending_busy or self._reviewing_pending or not self._safe_boundary():
            return
        self._pending_busy = True
        def load():
            request = read_json(self.pending_path, {})
            self._check_templates(request.get('templates', []))
            return request
        self._background(load, self._apply_pending_loaded)

    @staticmethod
    def _check_templates(changes, *, apply=False):
        if not changes:
            return
        from . import harness_templates as templates
        rows = {row['id']: row for row in templates.inventory()}
        validated = []
        for change in changes:
            row = rows.get(change['id'])
            if not row or row['source_hash'] != change['source_hash']:
                raise ValueError('Imported template source changed: ' + change['id'])
            templates._validate(row, change['value'])
            if row['value'] == change['value']:
                continue  # Recover a previously applied part without saving twice.
            if row['override_revision'] != change['expected_revision']:
                raise ValueError('Imported template changed locally: ' + change['id'])
            validated.append(change)
        if apply:
            for change in validated:
                templates.save_override(change['id'], change['value'], change['source_hash'],
                                        expected_revision=change['expected_revision'])

    def _apply_pending_loaded(self, request, error):
        c = self.controller
        try:
            if error:
                raise ValueError(error)
            if not request or not self._safe_boundary():
                self._pending_busy = False
                return
            current = c.current()
            changes = request.get('settings', {})
            conflicts = self._conflicts(request, current)
            if conflicts:
                raise ValueError('Pending controls changed: ' + ', '.join(conflicts) + '. Open Pending changes to review or discard.')
            validate_profile_changes(current, changes)
            if set(changes) & {'agent_context', 'agent_reasoning_budget', 'agent_max_tokens', 'agent_qwen4_engine',
                               'strata_shared_lanes', 'strata_lane_version', 'strata_lane_budget', 'agent_strata_qwen4_coordinated',
                               'agent_model_engines', 'agent_qwen4_mtp', 'agent_strata_qwen4_mtp', 'agent_strata_qwen4_dflash2', 'agent_dory_self_draft', 'agent_dory_lookup_draft', 'agent_dory_plain_q4', 'agent_dory_q4_lanes', 'agent_dory_lane_count', 'agent_dory_lookahead', 'agent_dory_draft_tokens', 'agent_dory_adaptive_draft', 'agent_dory_draft_window_max', 'agent_dory_parallel_draft', 'agent_dory_parallel_window'}:
                from .harness_profiles import validate_import_context
                report = validate_import_context(current, changes)
                if not report['valid']:
                    raise ValueError('Incompatible Harness settings: ' + '; '.join(report['errors']))
            if any(current.get(k) != value for k, value in changes.items()):
                # Updating the full form emits many signals. Persist once, after it
                # is coherent, instead of allowing intermediate saves to interleave.
                blockers = [QSignalBlocker(obj) for obj in [c.window, *c.window.findChildren(QWidget)]]
                old_settings = deepcopy(getattr(c, 'settings', current))
                try:
                    c.window.apply_settings(current | changes)
                    c.save_agent(changes)
                except Exception:
                    c.settings = old_settings
                    c.window.apply_settings(current)
                    raise
                finally:
                    del blockers
                if any(c.settings.get(k) != value for k, value in changes.items()):
                    raise ValueError('The selected runtime did not accept these settings. Review the pending request.')
            if changes and getattr(c, 'idle', None):
                c.idle.update_policy()
            def finish():
                self._check_templates(request.get('templates', []), apply=True)
                if request.get('focus'):
                    from .harness_workflows import execute_harness
                    focus = request['focus']; tasks = c.memory.harness_records(ident=focus['id'])
                    agenda = c.memory.current_agenda()
                    already_focused = bool(tasks and tasks[0].get('agenda_id') and tasks[0]['agenda_id'] == agenda.get('id')
                                           and tasks[0]['status'] == 'in_progress')
                    if not already_focused:
                        execute_harness(c.memory, {'mode': 'focus_task', **focus}, source='user')
                with self._pending_lock:
                    if read_json(self.pending_path, {}) != request:
                        raise ValueError('Pending request changed while applying; review the remaining request.')
                    atomic_json(self.pending_path, {})
            def done(value, error):
                self._pending_busy = False
                restart = bool(set(changes) & RESTART_SETTINGS)
                self.panel.status.setText(error or ('Saved · restart Pandora to apply memory RAM/persistence changes; other changes use the next turn/load.' if restart else 'Harness changes saved · apply at the next turn or worker load.'))
                if not error: self.refresh()
            self._background(finish, done)
        except Exception as exc:
            self._pending_busy = False; self.panel.status.setText(str(exc))

    def execute(self, row):
        if row.get('record_type') not in {'workflow', 'run'}:
            raise ValueError('Select a saved workflow or a checkpointed workflow run.')
        c = self.controller
        if getattr(c, '_visual_trial_token', None) is not None:
            raise ValueError('Wait for the visual trial batch or stop it explicitly before executing project work.')
        request = {'mode': 'run' if row['record_type'] == 'workflow' else 'continue', 'id': row['id'], 'revision': row['revision']}
        if row['record_type'] == 'workflow':
            from .phase_workflow_ui import WorkflowRunDialog
            dialog = WorkflowRunDialog(self.panel.snapshot.get('tasks', []), c.window, graph=row.get('graph'))
            if dialog.exec() != QDialog.DialogCode.Accepted: return
            request.update(dialog.value())
        invocation = uuid.uuid4().hex
        def work(cancel):
            from .harness_workflows import execute_harness
            from .mini_task import execute_mini_task
            from .sequence_activity import record_sequence_step
            def dispatch(params, child):
                result = execute_mini_task(params, activity_id=child, cancel=cancel, controller=c,
                                           invocation_source='user')
                return record_sequence_step(c.memory, child, params, result, parent_request_activity_id=invocation)
            execute_harness(c.memory, request, dispatch=dispatch, cancel=cancel, invocation_id=invocation, source='user')
        c.run(work, 'Running saved sandbox workflow', kind='action')

    def _full_record(self, row):
        reference = row.get('_record_ref')
        if reference == 'activity':
            value = self.controller.memory.get_activity(row['id'])
        elif reference == 'run':
            values = self.controller.memory.harness_records('runs', ident=row['id'])
            value = values[0] if values else None
        else:
            return row
        if value is None:
            raise ValueError('This record is no longer available; refresh the view.')
        return value | {'record_type': reference}

    def inspect_record(self, row):
        if row.get('_record_ref'):
            return self._background(lambda: self._full_record(row),
                lambda value, error: self.panel.status.setText(error) if error else self.inspect_record(value))
        if row.get('record_type') == 'trial':
            self.controller.open_visual_trials(); return
        if row.get('graph'):
            from .harness_editor import HarnessEditor
            if self._can_replace_graph():
                editor = HarnessEditor(row, self.panel, readonly=True, embedded=True)
                self.panel.embed_harness_editor(editor, activate=True)
            return
        def display(raw, error):
            if error:
                self.panel.status.setText(error); return
            dialog = QDialog(self.controller.window); dialog.setWindowTitle('Saved execution record'); dialog.resize(850, 650)
            layout = QVBoxLayout(dialog); text = QPlainTextEdit(); text.setReadOnly(True); layout.addWidget(text); page = [0]
            def show(): text.setPlainText(raw[page[0]:page[0] + 20000])
            button = QPushButton('Next page'); button.clicked.connect(lambda: (page.__setitem__(0, (page[0] + 20000) if page[0] + 20000 < len(raw) else 0), show()))
            layout.addWidget(button); show(); dialog.exec()
        self._background(lambda: json.dumps(row, ensure_ascii=False, indent=2, default=str), display)

    def _skill(self, row):
        from .harness_editor import HarnessEditor
        if not self._can_replace_graph():
            return
        row = deepcopy(row)
        # Learned skills retain their normal revision and semantic validators.
        attrs = {'name': row.get('name', ''), 'description': row.get('description', ''), 'enabled': row.get('current_enabled', row.get('enabled', True))}
        schema = {k: {'type': 'boolean' if type(v) is bool else 'string'} for k, v in attrs.items()}
        nodes = [{'id': 'skill', 'kind': 'stage', 'title': 'Skill definition', 'attributes': attrs, 'attribute_schema': schema, 'position': [0, 0]}]
        if row.get('kind') == 'javascript':
            nodes.append({'id': 'source', 'kind': 'stage', 'title': 'Sandbox JavaScript', 'attributes': {'code': row.get('code', '')},
                          'attribute_schema': {'code': {'type': 'string', 'description': 'Source is saved only. Execution uses the existing skill sandbox; saving does not run it.'}}, 'position': [320, 0]})
        else:
            for i, step in enumerate(row.get('steps', [])):
                nodes.append({'id': f'step_{i}', 'kind': 'stage', 'title': step['action'],
                    'attributes': deepcopy(step['parameters']), 'attribute_schema': {k: {'type': 'boolean' if type(v) is bool else 'integer' if type(v) is int else 'number' if type(v) is float else 'object' if isinstance(v, dict) else 'array' if isinstance(v, list) else 'string'} for k, v in step['parameters'].items()},
                    'position': [(i + 1) * 300, 0]})
        definition = {'title': row.get('name', row['id']), 'description': 'Edit saved skill attributes. Existing skill tests and sandbox validation still apply.',
                      'graph': {'nodes': nodes, 'edges': [{'source': a['id'], 'target': b['id'], 'port': 'next'} for a, b in zip(nodes, nodes[1:])], 'start': 'skill'}}
        editor = HarnessEditor(definition, self.panel, mode='profile', embedded=True)
        def save(definition):
            values = {n['id']: n['attributes'] for n in definition['graph']['nodes']}
            meta = values['skill']; request = {'id': row['id'], 'name': meta['name'], 'description': meta['description'], 'expected_revision': row['revision']}
            if row.get('kind') == 'javascript': request['code'] = values['source']['code']
            else: request['steps'] = [{'action': step['action'], 'parameters': values[f'step_{i}']} for i, step in enumerate(row.get('steps', []))]
            editor.setEnabled(False)
            def work():
                memory = self.controller.memory
                saved = memory.update_skill(request)
                if meta['enabled'] != saved.get('enabled', True):
                    saved = memory.set_skill_enabled(row['id'], meta['enabled'], expected_revision=saved['revision'])
                return saved
            def done(saved, error):
                if not error:
                    row.update(saved)
                self._graph_save_done(editor, definition, error, 'Skill revision saved. Existing validation and execution rules apply.')
            self._background(work, done)
        editor.saved.connect(save)
        self.panel.embed_harness_editor(editor, activate=True)
