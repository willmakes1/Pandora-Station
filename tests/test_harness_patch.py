"""Synthetic checks of handoffs between planning, workspace state and verification."""
from copy import deepcopy
import json
import uuid

import pytest


def test_resume_pages_only_older_grounded_history():
    from pandora.idle_evidence import scoped_resume_context
    agenda = dict(id='a', source='user', text='Continue', created_at='2026-01-02T00:00:00Z')
    msg = dict(id='m', role='user', content='prior', created_at='2026-01-01T00:00:00Z',
               read_full={'action': 'read_self'})
    receipt = dict(ok=True, activity_id='old', saved_result=dict(activity_id='old', content_paged=True,
                   read={'action': 'read_self'}, fields=['a'], sha256='a'*64), research={'next_offset': 10})
    context = dict(owner_request=dict(id='a', text_in='current_goal'), user_updates=['change'],
                   source_messages=[msg, dict(msg, created_at='unknown'), dict(msg, created_at=agenda['created_at'])],
                   workspace_receipts=[receipt, dict(receipt, ok=False)])
    before = deepcopy(context)
    actual = scoped_resume_context(context, agenda)
    assert actual['source_messages'][0]['content_paged']
    assert actual['source_messages'][1:] == context['source_messages'][1:]
    assert actual['user_updates'] == context['user_updates']
    assert 'fields' not in actual['workspace_receipts'][0]['saved_result']
    assert actual['workspace_receipts'][0]['research']['next_offset'] == 10
    assert actual['workspace_receipts'][1] == context['workspace_receipts'][1]
    assert context == before


def test_repeated_assessment_and_explicit_conflict_resolution(tmp_path):
    from pandora.research_workspace import execute_research, _load, _append, _save, _path, research_root
    from pandora.research_progress import stored_research_progress
    def run(mode, rev, **args):
        return execute_research(dict(mode=mode, task_id='test', expected_revision=rev, **args),
                                data_root=tmp_path)
    run('create', 0, task=dict(id='test', title='Example'))
    run('upsert', 1, kind='candidates', records=[dict(id='one', title='First'), dict(id='two', title='Second')])
    choice = dict(id='first', candidate_id='one', status='skipped', skip_reason='unknown')
    assert run('assess', 2, records=[choice])['new_candidates_decided'] == 1
    assert run('assess', 3, records=[choice])['revision'] == 3
    with pytest.raises(ValueError, match='existing assessment ID'):
        run('assess', 3, records=[dict(choice, id='second')])
    with pytest.raises(ValueError, match='another candidate'):
        run('assess', 3, records=[dict(choice, candidate_id='two')])
    path = _path(research_root(data_root=tmp_path), 'test')
    state = _load(path)
    _append(state, 'assessments', dict(choice, id='legacy'), [], state['updated_at'])
    _save(path, state)
    assert stored_research_progress(state)['assessment_coverage']['ambiguous_candidates'] == 1
    with pytest.raises(ValueError, match='supersedes'):
        run('assess', 3, records=[choice])
    assert run('assess', 3, records=[dict(choice, supersedes=['legacy'])])['retired_duplicates'] == 1
    resolved = _load(path)
    assert resolved['records']['assessments']['legacy'][0]['payload']['status'] == 'skipped'
    assert stored_research_progress(resolved)['assessment_coverage']['ambiguous_candidates'] == 0
    assert stored_research_progress(resolved)['skipped_candidates'] == 1


def test_project_inventory_and_read_only_recovery():
    from pandora.mini_task import task_outcome
    from pandora.tool_recovery import fresh_recovery_choices
    call = {'action': 'mini_task', 'parameters': {'operation': 'project', 'payload': '{"mode":"list"}'}}
    run = dict(project_path='app', revision='f'*64, run_id=str(uuid.uuid4()), runtime='python',
               state='running', preview=dict(kind='native', socket_path='private'))
    result = dict(project=dict(project_path='app', revision=run['revision']),
                  active_runs=[run, dict(run, project_path='other')])
    outcome = task_outcome(call, dict(operation='project', ok=True, result=result))
    assert len(outcome['active_runs']) == 1 and outcome['active_runs'][0]['matches_observed_source']
    assert 'socket_path' not in str(outcome)
    result = dict(ok=False, uncertain=True, run=dict(run, display={'ready': True}))
    outcome = task_outcome(call, dict(operation='project', ok=True, result=result))
    receipt = dict(type='completed_tool_observation', ok=False, call=call, outcome=outcome)
    choices = fresh_recovery_choices([receipt], ['mini_task'])
    assert json.loads(choices[0]['call']['parameters']['payload']) == dict(mode='observe', run_id=run['run_id'])
    assert not fresh_recovery_choices([receipt, dict(receipt, outcome={}, call=choices[0]['call'])], ['mini_task'])


def test_schema_reuse_retains_validation_and_separate_values():
    from pandora.strata_tools import _single_contract, _schema_copy, _checked_contract, LocalServiceError
    contract = dict(type='object', properties={'id': dict(type='string')})
    literal = json.dumps(contract, separators=(',', ':'))
    msg = [{'role': 'system', 'content': 'Plan one call for the step you just chose. Arguments for mini_task: '
            + literal + '. More.'}, {'role': 'user', 'content': literal}]
    result = _single_contract(msg, contract)
    assert literal not in result[0]['content'] and result[1] == msg[1]
    _schema_copy(contract)['properties'].clear()
    hits = _checked_contract.cache_info().hits
    assert _schema_copy(contract) == contract and _checked_contract.cache_info().hits > hits
    with pytest.raises(LocalServiceError):
        _schema_copy(dict(contract, properties={'id': dict(type='invalid')}))
