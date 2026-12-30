"""Synthetic controller receipts; extraction cannot certify completion."""
import json
import threading

from pandora.controller_workflows import task_payload
from pandora.harness_bindings import bound_parameters
from pandora.workflow_inputs import input_fields, validate_inputs
from pandora.workflow_learning import suggestion
from pandora.workspace_sequences import execute_workspace_sequence


def call(root, request, dispatch, activity_id):
    return execute_workspace_sequence(request, activity_id=activity_id,
        cancel=threading.Event(), dispatch=dispatch, root=root)


def activity(identifier, request, snapshot):
    return dict(id=identifier, status='completed', harness_work_item_id='task',
        plan=dict(action='mini_task', parameters=dict(operation='action_sequence', payload=json.dumps(request))),
        result=dict(operation='action_sequence', ok=True, actor='harley-pc',
                    request_id=identifier, session_id='local', result=snapshot))


def controller_step(name):
    request = task_payload()
    request['sources'] = [{'id': name, 'activity_id': name + '_receipt'}]
    request['tasks'] = [{'id': name + '_task', 'role': 'source_facts', 'objective': name + '_objective',
                         'source_ids': [name], 'fields': [name + '_field']}]
    return {'operation': 'controller_task', 'payload': json.dumps(request)}


def repeated(tmp_path, *, final='audit_project'):
    rows = []
    for number in range(2):
        plan = {'mode': 'start', 'steps': [controller_step(f'private_{number}'),
            {'operation': 'audit_project'} if final == 'audit_project' else controller_step(f'secret_{number}')]}
        def dispatch(params, identity):
            return {'operation': params['operation'], 'ok': True, 'passed': True,
                    'result': {'verification': 'references_only', 'passed': True}}
        rows.append(activity(str(number), plan, call(tmp_path, plan, dispatch, activity_id=str(number))))
    return rows


def test_controller_sequence_promotes_only_structure_and_fresh_inputs(tmp_path):
    rows = repeated(tmp_path)
    idea = suggestion(rows)
    assert idea['repeats'] == 2 and idea['definition']['lifecycle'] == 'draft'
    assert 'private_' not in json.dumps(idea)
    from pandora.harness_packages import _scan
    assert not _scan(idea['definition'])
    graph = idea['definition']['graph']
    fields, whole = input_fields(graph)
    assert not whole and {field['key'] for field in fields} == {'sources', 'tasks'}
    request = task_payload('run_diagnostics')
    inputs = {'sources': request['sources'], 'tasks': request['tasks']}
    validate_inputs(graph, inputs)
    parameters = bound_parameters(graph['nodes'][0], inputs, {})
    assert json.loads(parameters['payload']) == request
    rows[0]['result']['result']['checkpoint_result']['receipt']['passed'] = False
    rows[0]['result']['result']['checkpoint_result']['receipt']['result']['passed'] = False
    assert suggestion(rows) is None


def test_controller_pass_claim_without_independent_check_never_promotes(tmp_path):
    assert suggestion(repeated(tmp_path, final='controller_task')) is None
