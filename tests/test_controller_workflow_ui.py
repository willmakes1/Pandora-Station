"""Offscreen authoring only; no running application, model, database or GPU."""
import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from pandora.controller_workflows import TASK_PRESETS, controller_starters, task_payload
from pandora.harness_editor import HarnessEditor, _node_title
from pandora.harness_store import validate_workflow
from pandora.research_workflows import phase_starters, starter_package
from pandora.workflow_inputs import input_fields, validate_inputs


@pytest.fixture(scope='module')
def app():
    return QApplication.instance() or QApplication([])


def definition(role='source_facts'):
    return {'title': 'Inspect evidence', 'description': '', 'lifecycle': 'draft', 'graph': {
        'start': 'inspect', 'nodes': [{'id': 'inspect', 'kind': 'operation',
            'parameters': {'operation': 'controller_task', 'payload': json.dumps(task_payload(role), indent=2)},
            'position': [0, 0]}], 'edges': []}}


def test_controller_presets_use_the_existing_graph_and_typed_payload_form(app):
    editor = HarnessEditor(definition(), embedded=True)
    try:
        choices = {editor.palette.item(i).data(Qt.ItemDataRole.UserRole): editor.palette.item(i).text()
                   for i in range(editor.palette.count())}
        assert {key for key in choices if key.startswith('controller_task:')} == {
            'controller_task:' + role for role in TASK_PRESETS}
        editor.nodes['inspect'].setSelected(True)
        assert not editor.dirty
        assert editor.form.mode.accessibleName() == 'Controller mode'
        assert {'sources', 'tasks'} <= editor.form.fields.keys()
        sources = [{'id': 'source', 'read': {'operation': 'read', 'path': 'fresh.txt'}}]
        editor.form.fields['sources'][0].setPlainText(json.dumps(sources))
        saved = editor.definition()
        assert json.loads(saved['graph']['nodes'][0]['parameters']['payload'])['sources'] == sources
        editor.add_node('controller_task:run_diagnostics')
        added = editor.selected.data
        assert added['parameters']['operation'] == 'controller_task'
        assert json.loads(added['parameters']['payload'])['tasks'][0]['role'] == 'run_diagnostics'
        assert _node_title(added) == 'Run diagnostics'
        assert editor.form.fields['sources'][0].isEnabled()
        editor.form.mode.setCurrentIndex(editor.form.mode.findData('collect'))
        assert 'payload.id' in editor.bindings_form.names
        assert 'payload.sources' not in editor.bindings_form.names
        assert editor.form.fields['id'][0].text() == '0' * 32
        editor.form.mode.setCurrentIndex(editor.form.mode.findData('run'))
        assert json.loads(editor.form.values()['payload'])['tasks'][0]['role'] == 'run_diagnostics'
    finally:
        editor.hide(); editor.deleteLater()


def test_controller_readonly_selection_does_not_change_saved_payload(app):
    original = definition('artifact_check')
    editor = HarnessEditor(original, readonly=True, embedded=True)
    try:
        editor.nodes['inspect'].setSelected(True)
        assert not editor.form.mode.isEnabled()
        assert not editor.form.fields['tasks'][0].isEnabled()
        assert editor.definition() == original and not editor.dirty
    finally:
        editor.hide(); editor.deleteLater()


def test_controller_starters_are_portable_inert_drafts_with_fresh_inputs():
    definitions = controller_starters()
    assert {row['id'] for row in definitions} == {'work_source_facts', 'work_run_diagnostics'}
    for row in definitions:
        assert row['lifecycle'] == 'draft'
        assert phase_starters(row['id']) == [row]
        graph = validate_workflow(row['graph'])
        fields, whole = input_fields(graph)
        assert not whole and {field['key'] for field in fields} == {'sources', 'tasks'}
        role = json.loads(graph['nodes'][0]['parameters']['payload'])['tasks'][0]['role']
        request = task_payload(role)
        assert {field['key']: field['default'] for field in fields} == {
            'sources': request['sources'], 'tasks': request['tasks']}
        validate_inputs(graph, {'sources': request['sources'], 'tasks': request['tasks']})
        assert graph['nodes'][-1]['kind'] == 'checkpoint'
    package = starter_package()
    assert package['requirements']['workflow_features']['controller_tasks'] == 1
    assert all(item['value']['lifecycle'] == 'draft' for item in package['items']
               if item['id'] in {'workflow:work_source_facts', 'workflow:work_run_diagnostics'})


def test_controller_portability_accepts_only_bound_neutral_source_examples():
    from pandora.harness_packages import _scan
    for role, field, private in [('source_facts', 'path', 'private-input.txt'),
                                 ('run_diagnostics', 'activity_id', 'private-activity')]:
        starter = controller_starters('work_' + role)[0]
        assert not _scan(starter)
        node = starter['graph']['nodes'][0]
        node['bindings'].pop('payload.sources')
        assert _scan(starter)
        node['bindings']['payload.sources'] = {'source': 'inputs', 'pointer': '/sources'}
        payload = json.loads(node['parameters']['payload'])
        source = payload['sources'][0]
        (source['read'] if field == 'path' else source)[field] = private
        node['parameters']['payload'] = json.dumps(payload)
        assert _scan(starter)
