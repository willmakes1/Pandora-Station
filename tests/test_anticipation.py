"""No GPU, profile, VM, real controller or network required."""
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from threading import Event, Lock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from pandora import anticipation as ahead
from pandora.cached_llama import CachedLlamaClient, CachedLlamaServer
from pandora.project_experience import ReceiptWindow


def setup_job():
    context = dict(working_agenda_id='a', project_brief=dict(task_id='t', status='in_progress',
        brief={'milestone': 'Review a local result'}, revision=1),
        decision_context=dict(agenda_id='a', work_item_id='t'))
    activity = dict(context=context, run_token='r', id='work', step=1, status='running',
                    plan=dict(action='mini_task', intent='Run a check', parameters=dict(
                        operation='run_python', path='private.py'), summary='Check local results', appraisal={}))
    settings = dict(agent_model='local', agent_provider='llama_cached', memory_context_enabled=True)
    idle = SimpleNamespace(controller=SimpleNamespace(settings=settings, emit=Mock(), cached_llama=Mock()),
        _pending_user_updates=lambda *_: False, closed=False,
        engine=SimpleNamespace(policy=SimpleNamespace(continuous=True, enabled=True)))
    receipt = dict(ok=True, actor='harley-pc', request_id='req', session_id='ses', operation='run_python',
                   exit_code=0, execution_started=True, stdout='private output')
    return idle, activity, settings, receipt


def test_local_worker_borrow_is_exclusive_never_reloads_or_evicts_reused_prefix(monkeypatch, tmp_path):
    model = 'qwen36-35b-a3b-q4'
    server = CachedLlamaServer()
    server.identity = (model, 8192, False, 8)
    server.process = SimpleNamespace(poll=lambda: None)
    server.secret, server.endpoint = 'x'*32, 'http://127.0.0.1:9876'
    monkeypatch.setattr('pandora.cached_llama.cached_models', lambda: {model: tmp_path / 'stub'})
    monkeypatch.setattr(server, '_start', lambda *_: pytest.fail('unexpected reload'))
    client = CachedLlamaClient(server, gpu=False, threads=8, model_id=model, context_size=8192)
    with client._connect(model, Event()) as resident:
        resident.last_metrics = {'agent_output_tokens': 41}
    ticket = server.text_ticket(model)
    assert ticket
    with server.borrow_text(ticket, Event()) as borrowed:
        assert type(borrowed) is type(resident) and borrowed is not resident
        assert borrowed.sampling == resident.sampling and server.text_ticket(model) is None
        with server.borrow_text(ticket, Event()) as busy:
            assert busy is None
    assert server.text_ticket(model) is None
    with client._connect(model, Event()) as resident:
        resident.last_metrics = {'agent_output_tokens': 34, 'agent_reused_prefix_tokens': 512}
    assert server.text_ticket(model) is None
    with server.borrow_text(ticket, Event()) as stale:
        assert stale is None


def test_prompt_cache_protects_cold_fill_hits_and_unknown_reuse():
    server = CachedLlamaServer()
    server.prompt_cache = True
    miss = dict(agent_reused_prefix_tokens=0)
    assert not server._can_spare_prefix(miss)
    assert not server._can_spare_prefix(dict(agent_reused_prefix_tokens=512))
    assert not server._can_spare_prefix(miss)
    assert not server._can_spare_prefix({})
    assert not server._can_spare_prefix(miss)
    assert server._can_spare_prefix(miss)


def test_vm_and_planner_overlap_and_only_matching_committed_question_survives(monkeypatch):
    from tests.test_idle_work_status import StatusIdle
    from PyQt6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication([])
    fake, activity, settings, receipt = setup_job()
    idle = StatusIdle()
    idle.controller.settings = settings
    idle.controller.cached_llama = fake.controller.cached_llama
    idle.activity = activity
    idle.engine.policy = SimpleNamespace(enabled=True, allow_skills=True, allow_learning=True, continuous=True)
    idle.engine._lock, idle.engine._active = Lock(), Mock()
    idle.engine.complete = lambda _, token, result: dict(activity, status='completed', result=result)
    idle._needs_user_update_plan = lambda _: False
    idle._pending_user_updates = fake._pending_user_updates
    monkeypatch.setattr(ahead, '_GRACE', 0)
    monkeypatch.setattr('pandora.idle_runtime.capture_provenance', lambda *a, **kw: {})
    monkeypatch.setattr('pandora.idle_runtime.capture_context', lambda *a, **kw: nullcontext())
    monkeypatch.setattr('pandora.reflection.allowed_actions', lambda policy: ['mini_task'])
    running, planned = Event(), Event()

    def generate(model, messages, stop, schema):
        assert running.wait(1) and not stop.is_set() and 'private' not in str(messages)
        return dict(completed='What remains unverified?', problem='What input changed?')

    @contextmanager
    def borrow(*_):
        yield SimpleNamespace(sampling=dict(max_tokens=1024), _structured_json=generate)
        planned.set()

    def execute(params, *, authorize, **kwargs):
        authorize()
        running.set()
        assert planned.wait(2)
        authorize()
        return receipt

    idle.controller.cached_llama.borrow_text = Mock(side_effect=borrow)
    monkeypatch.setattr('pandora.mini_task.execute_mini_task', execute)
    idle._execute_with_limits()
    idle.worker.join(4)
    assert not idle.worker.is_alive() and not idle.failures
    done = next(event for event in idle.events if event['type'] == 'idle_complete')
    idle.handle(done)
    question = idle._next_question
    assert question and question.text == 'What remains unverified?'
    idle.controller.cached_llama.borrow_text.assert_called_once()
    assert 'private' not in repr(question) and 'question' not in str(receipt)
    context = deepcopy(activity['context'])
    context['recent_activities'] = [dict(activity_id='work', status='completed')]
    context['decision_context']['operations_newest_first'] = [dict(activity_id='work')]
    assert question.attach(context, idle.controller)['decision_context']['tentative_question'] == question.text
    for changed in [dict(user_updates=[{}]), dict(working_agenda_id='other'),
                    dict(project_brief=dict(context['project_brief'], revision=2)), dict(recent_activities=[])]:
        ctx = dict(context, **changed)
        assert question.attach(ctx, idle.controller) is ctx
    idle.controller.chat_epoch += 1
    assert question.attach(context, idle.controller) is context
    idle.deleteLater()
    app.processEvents()


def test_cancel_fast_operation_and_malformed_suggestion_never_affect_real_work(monkeypatch):
    idle, activity, settings, receipt = setup_job()
    server = idle.controller.cached_llama
    cancel = Event()
    worker = ahead.prepare(idle, activity, settings, cancel)
    worker.arm()
    worker.drain()
    server.borrow_text.assert_not_called()
    assert not cancel.is_set()
    monkeypatch.setattr(ahead, '_GRACE', 0)
    arrived = Event()
    def reject(*args):
        arrived.set()
        args[2].wait(2)
        return dict(completed='late', problem='', actions=[{}])
    server.borrow_text.return_value = nullcontext(SimpleNamespace(sampling={'max_tokens': 1024}, _structured_json=reject))
    worker = ahead.prepare(idle, activity, settings, cancel)
    worker.arm()
    assert arrived.wait(1)
    cancel.set()
    worker.thread.join(1)
    assert not worker.thread.is_alive() and worker.committed(dict(activity, result=receipt, status='completed')) is None
    assert ahead.prepare(idle, activity, dict(settings, agent_provider='other'), Event()) is None
    assert ahead.prepare(idle, dict(activity, manual=True), settings, Event()) is None
    assert not ahead._eligible(dict(operation='visual_interact'))
    assert not ahead._eligible(dict(operation='review_artifact'))


def test_question_is_discarded_before_reducing_real_evidence():
    from pandora.idle_runtime import IdleCoordinator, ReflectionError
    context = dict(decision_context=dict(prior_inspections=['saved'], tentative_question='Check?'),
                   user_updates=['latest'])
    seen = []

    def submit(item):
        seen.append(item)
        if 'tentative_question' in item['decision_context']:
            raise ReflectionError('JSON data exceeds budget')
        return 'ready'

    bounded, result = IdleCoordinator._with_context_budget(None, context, submit)
    assert len(seen) == 2 and result == 'ready'
    assert bounded == dict(decision_context=dict(prior_inspections=['saved']), user_updates=['latest'])
    assert context['decision_context']['tentative_question'] == 'Check?'


def test_terminal_projection_cold_rebuilds_only_for_scope_or_changed_stamps(monkeypatch):
    import pandora.project_experience as experience
    _, activity, _, receipt = setup_job()
    row = dict(activity, status='completed', updated_at='time', run_token='', result=receipt)
    observe = Mock(wraps=experience._observation)
    monkeypatch.setattr(experience, '_observation', observe)
    window = ReceiptWindow()
    first = window.events([row], ('task', 1))
    assert first and window.events([deepcopy(row)], ('task', 1)) == first
    assert observe.call_count == 1 and 'private' not in str(window._window)
    window.events([row], ('task', 2))
    window.events([dict(row, updated_at='later')], ('task', 2))
    assert observe.call_count == 3
    assert window.events([], ('task', 2)) == []
    assert window.events([row], ('task', 2)) == first and observe.call_count == 4
