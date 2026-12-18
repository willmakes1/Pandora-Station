from copy import deepcopy

import pytest

from pandora.research_workflows import general_starters
from pandora.harness_store import validate_workflow
from pandora.harness_packages import _scan
from pandora.harness_bindings import validate_run_inputs, bound_parameters


def test_generic_recipes_are_portable_require_inputs_and_preserve_checkpoints():
    for entry in general_starters():
        validate_workflow(entry['graph'])
        assert not _scan(entry)
    graph = general_starters('work_code')[0]['graph']
    with pytest.raises(ValueError, match='missing binding'): validate_run_inputs(graph, {})
    values = {'source': 'tool.py', 'args': [], 'output': 'report.json'}
    validate_run_inputs(graph, values)
    assert bound_parameters(graph['nodes'][0], values, {})['path'] == 'tool.py'
    assert graph['nodes'][1]['kind'] == 'checkpoint'
    assert graph['nodes'][-1]['kind'] == 'checkpoint'


def test_portability_exemption_cannot_hide_project_paths_or_secret_strings():
    graph = general_starters('work_code')[0]
    unsafe = deepcopy(graph); unsafe['graph']['nodes'][0]['parameters']['path'] = 'my-private-project.py'
    assert any(r['code'] == 'fixed_project_file_reference' for r in _scan(unsafe))
    unsafe = deepcopy(graph); unsafe['graph']['nodes'][0]['bindings']['path']['pointer'] = '/owner@example.com'
    assert any(r['code'] == 'email_address' for r in _scan(unsafe))
    unsafe = deepcopy(graph); unsafe['graph']['nodes'][0]['bindings'] = {}
    assert any(r['code'] == 'fixed_project_file_reference' for r in _scan(unsafe))
    unsafe = deepcopy(graph); unsafe['graph']['nodes'][0]['parameters']['path'] = {'secret': 'private'}
    assert _scan(unsafe)  # Malformed values report, not crash the scanner.


def test_visual_starter_binds_only_the_actual_frame():
    graph = general_starters('work_visual')[0]['graph']
    values = {'request': {'mode': 'observe', 'run_id': '002edd59-d0fb-482e-971f-42c749cfbbb7'},
              'goal': 'Is the dialog visible?'}
    validate_run_inputs(graph, values)
    look = graph['nodes'][1]
    with pytest.raises(ValueError):
        bound_parameters(look, values, {'capture': {'result': {}}})
    path = 'preview-frames/' + 'a' * 64 + '.png'
    params = bound_parameters(look, values, {'capture': {'result': {'frame': {'path': path}}}})
    assert params == {'operation': 'review_artifact', 'path': path, 'goal': values['goal']}
