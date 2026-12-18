"""Operator editing flows with an in-memory workspace and no live preview."""
import hashlib
import os
import time
import uuid
from types import SimpleNamespace

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QMessageBox, QWidget

from pandora.project_workspace_ui import ProjectWorkspaceDialog, _project_path, _preview_url_allowed


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Files:
    def __init__(self):
        self.source = {'main.py': 'print(1)\n', 'other.py': 'print(2)\n', 'game/assets/helper.py': '# asset helper\n'}
        self.calls = []
    def capabilities(self):
        return {'profiles': {name: {'available': True} for name in ('web', 'python', 'pygame', 'editor')}, 'native': {'available': True}}
    def files(self, project=''):
        self.calls.append(('list', project))
        prefix = project + '/' if project else ''
        rows = [{'path': path[len(prefix):], 'sha256': sha(text), 'bytes': len(text.encode())}
                for path, text in sorted(self.source.items()) if path.startswith(prefix)]
        return {'project': {'revision': sha(str(rows)), 'files': rows, 'project_path': project}}
    def read(self, project, path):
        key = project + '/' + path if project else path
        return {**self.files(project), 'file': {'content': self.source[key], 'sha256': sha(self.source[key]), 'bytes': len(self.source[key])}}
    def save(self, project, path, content, expected):
        self.calls.append(('save', path, content, expected))
        key = project + '/' + path if project else path
        actual = sha(self.source[key]) if key in self.source else 'new'
        if actual != expected:
            raise RuntimeError('Source changed on disk')
        self.source[key] = content
        return {**self.files(project), 'file': {'sha256': sha(content)}}
    def launch(self, project, runtime, revision, **kwargs):
        self.calls.append(('launch', project, runtime, revision, kwargs))
        return {'run': {'run_id': str(uuid.uuid4()), 'runtime': runtime, 'revision': revision, 'state': 'running', 'preview': {'kind': 'none'}}}
    def stop(self, run_id):
        self.calls.append(('stop', run_id))
        return {'run': {'run_id': run_id, 'state': 'stopped'}}


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def idle(app, dialog):
    deadline = time.monotonic() + 3
    while dialog.busy:
        assert time.monotonic() < deadline
        app.processEvents()
        QTest.qWait(5)
    app.processEvents()


@pytest.fixture
def workspace(app, tmp_path):
    client = Files()
    dialog = ProjectWorkspaceDialog(client=client, state_path=tmp_path / 'layout.json', embed_preview=False)
    dialog.refresh()
    idle(app, dialog)
    yield dialog, client
    dialog.poll_timer.stop()
    dialog.editor.setPlainText(dialog.saved_text)
    dialog.close()
    dialog.deleteLater()
    app.processEvents()


def test_opening_workspace_only_reads_and_discovers_project_prefixes(workspace):
    dialog, client = workspace
    assert all(call[0] == 'list' for call in client.calls)
    assert dialog.projects.findData('game') >= 0
    assert dialog.projects.findData('game/assets') >= 0
    assert not dialog.save_button.isEnabled()


def test_save_uses_opened_hash_and_updates_shared_source(workspace, app):
    dialog, client = workspace
    dialog._open_file('main.py')
    idle(app, dialog)
    digest = dialog.file_sha
    dialog.editor.setPlainText('print(3)\n')
    assert dialog.dirty
    dialog.save()
    idle(app, dialog)
    assert client.source['main.py'] == 'print(3)\n'
    assert ('save', 'main.py', 'print(3)\n', digest) in client.calls
    assert not dialog.dirty


def test_external_changes_preserve_buffer_and_reject_overwrite(workspace, app):
    dialog, client = workspace
    dialog._open_file('main.py')
    idle(app, dialog)
    dialog.editor.setPlainText('my edits\n')
    client.source['main.py'] = 'agent edits\n'
    dialog.refresh()
    idle(app, dialog)
    assert not dialog.conflict.isHidden()
    assert dialog.editor.toPlainText() == 'my edits\n'
    dialog.save()
    idle(app, dialog)
    assert client.source['main.py'] == 'agent edits\n'
    assert dialog.editor.toPlainText() == 'my edits\n'
    assert dialog.dirty


def test_cancel_file_switch_keeps_unsaved_text(workspace, app, monkeypatch):
    dialog, client = workspace
    dialog._open_file('main.py')
    idle(app, dialog)
    dialog.editor.setPlainText('unsaved')
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Cancel)
    dialog._with_clean_buffer(lambda: dialog._open_file('other.py'))
    assert dialog.file_path == 'main.py'
    assert dialog.editor.toPlainText() == 'unsaved'
    monkeypatch.setattr(QMessageBox, 'question', lambda *args: QMessageBox.StandardButton.Save)
    dialog._with_clean_buffer(lambda: dialog._open_file('other.py'))
    idle(app, dialog)
    assert client.source['main.py'] == 'unsaved'
    assert dialog.file_path == 'other.py'


def test_launch_uses_reviewed_revision_and_only_stops_previous_project(workspace, app):
    dialog, client = workspace
    dialog.runtime.setCurrentIndex(dialog.runtime.findData('python'))
    revision = dialog.revision
    dialog.launch()
    idle(app, dialog)
    first = dialog.run['run_id']
    dialog.launch()
    idle(app, dialog)
    launches = [row for row in client.calls if row[0] == 'launch']
    assert launches[0][3] == revision
    assert ('stop', first) in client.calls


def test_custom_entry_is_preserved_by_refresh(workspace, app):
    dialog, client = workspace
    dialog.entry.setCurrentText('custom/start.py')
    dialog._manifest(client.files()['project'])
    assert dialog.entry.currentText() == 'custom/start.py'


def test_assets_are_passed_to_the_next_snapshot(workspace, app):
    dialog, client = workspace
    dialog.assets = [{'path': 'models/scene.glb', 'target': 'assets/scene.glb', 'expected_sha256': 'a' * 64}]
    dialog.launch()
    idle(app, dialog)
    launch = next(call for call in client.calls if call[0] == 'launch')
    assert launch[4]['assets'] == dialog.assets


def test_ide_does_not_replace_or_stop_the_playing_project(workspace, app, monkeypatch):
    dialog, client = workspace
    monkeypatch.setattr('pandora.project_workspace_ui.ProjectPreview',
        lambda *args: SimpleNamespace(url='http://127.0.0.1:1234/token/', close=lambda: None))
    popouts = []
    monkeypatch.setattr(dialog, '_popout', lambda bridge, title: popouts.append(title))
    dialog.launch()
    idle(app, dialog)
    playing = dialog.run['run_id']
    dialog.open_ide()
    idle(app, dialog)
    assert dialog.run['run_id'] == playing
    assert dialog.ide_run['runtime'] == 'editor'
    assert popouts
    assert not any(call[0] == 'stop' for call in client.calls)


def test_reopening_live_run_reconnects_without_launching_again(workspace, app, monkeypatch):
    dialog, client = workspace
    run = {'run_id': str(uuid.uuid4()), 'runtime': 'web', 'state': 'running', 'preview': {'kind': 'web', 'url_path': '/'}}
    client.logs = lambda run_id, offset: {'run': run, 'logs': {'content': '', 'next_offset': 0}}
    monkeypatch.setattr('pandora.project_workspace_ui.ProjectPreview',
        lambda *args: SimpleNamespace(url='http://127.0.0.1:1234/token/', close=lambda: None))
    dialog.run = run
    dialog._poll()
    idle(app, dialog)
    assert dialog.bridge is not None
    assert not any(call[0] == 'launch' for call in client.calls)


def test_watch_take_over_and_pop_out_use_same_run(workspace, app, monkeypatch):
    dialog, client = workspace
    run = dict(run_id=str(uuid.uuid4()), runtime='pygame', state='running', project_path='',
               preview={'kind': 'native'}, display={'ready': True, 'stage': 'display_ready'},
               input_owner='agent', visual_controls=True)
    class View(QWidget):
        def stop(self):
            pass
        def setUrl(self, url):
            pass
    dialog.embed_preview = True
    monkeypatch.setattr(dialog, '_web_view_for', lambda bridge, parent: View(parent))
    monkeypatch.setattr('pandora.project_workspace_ui.ProjectPreview',
                        lambda *args: SimpleNamespace(close=lambda: None))
    def takeover(run_id, owner):
        client.calls.append(('takeover', run_id, owner))
        return {'run': dict(run, input_owner=owner)}
    client.takeover = takeover
    dialog.runtime.setCurrentIndex(dialog.runtime.findData('pygame'))
    dialog._discover({'active_runs': [run]})
    view = dialog.web_view
    assert view and not view.isEnabled()
    assert dialog.run_button.text() == 'Show live'
    dialog.launch()
    dialog.popout()
    assert dialog.web_view is view and view.window() is dialog._preview_window
    dialog.takeover_button.click()
    idle(app, dialog)
    assert dialog.web_view is view and view.isEnabled()
    dialog._preview_window.close()
    app.processEvents()
    assert view.window() is dialog
    dialog.takeover_button.click()
    idle(app, dialog)
    assert not view.isEnabled()
    dialog._reconnect()
    assert dialog.web_view is not view and not dialog.web_view.isEnabled()
    assert [call for call in client.calls if call[0] != 'list'] == [
        ('takeover', run['run_id'], 'user'), ('takeover', run['run_id'], 'agent')]


def test_display_waits_for_ready_and_handles_legacy_manual_preview(workspace, app, monkeypatch):
    dialog, client = workspace
    run = dict(run_id=str(uuid.uuid4()), runtime='godot', state='running', project_path='game',
               preview={'kind': 'native'}, display={'ready': False, 'stage': 'starting'})
    monkeypatch.setattr('pandora.project_workspace_ui.ProjectPreview',
                        lambda *args: SimpleNamespace(close=lambda: None))
    dialog._discover({'active_runs': [run]})
    assert not dialog.bridge
    assert 'Waiting' in dialog.preview_message.text()
    run.pop('display')
    client.logs = lambda run_id, offset: {'run': run, 'logs': {}}
    dialog._poll()
    idle(app, dialog)
    assert dialog.bridge and dialog.takeover_button.isHidden()
    assert 'Manual' in dialog.display_label.text()


@pytest.mark.parametrize('url', ['https://example.invalid/', 'file:///C:/private.txt',
    'http://127.0.0.1:4568/', 'http://127.0.0.1:4567.attacker.invalid/', 'http://localhost:4567/'])
def test_preview_policy_rejects_external_or_host_file_requests(url):
    assert not _preview_url_allowed(url, 'http://127.0.0.1:4567')


def test_preview_policy_allows_only_bound_origin_and_transient_worker_resources():
    origin = 'http://127.0.0.1:4567'
    assert _preview_url_allowed(origin + '/token/index.html', origin, navigation=True)
    assert _preview_url_allowed('ws://127.0.0.1:4567/websockify', origin)
    assert _preview_url_allowed('blob:' + origin + '/worker', origin)
    assert not _preview_url_allowed('data:text/html,hello', origin, navigation=True)


@pytest.mark.parametrize('path', ['../secret', '/etc/passwd', 'C:/host', 'game/../other'])
def test_project_picker_rejects_paths_outside_work(path):
    with pytest.raises(ValueError):
        _project_path(path)


@pytest.mark.parametrize('typed,canonical', [('', ''), ('/work/', ''),
    ('/work/demo', 'demo'), ('demo/src', 'demo/src'), (' demo\\src ', 'demo/src')])
def test_project_picker_shares_the_tool_project_root(typed, canonical):
    from pandora.project_contract import project_path
    assert _project_path(typed) == canonical
    assert project_path(typed.strip().replace('\\', '/')) == canonical
