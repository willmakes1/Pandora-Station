"""Borrow existing local workers for isolated, bounded rehearsal inference."""
from contextlib import contextmanager
from copy import copy, deepcopy
import json
import threading


def _borrow_client(source):
    client = copy(source)
    client.last_metrics = {}
    if hasattr(client, '_active_cancel'):
        client._active_cancel = None
    for key in ('generation_progress_callback', 'generation_progress_context', 'runtime_status_callback',
                'last_generation_id'):
        if hasattr(client, key):
            setattr(client, key, None)
    if hasattr(client, 'last_generation_text'):
        client.last_generation_text = ''
    if hasattr(client, 'sampling'):
        client.sampling = deepcopy(client.sampling)
    return client


class InferencePriority:
    """Foreground priority between calls; never interrupt active inference."""
    def __init__(self):
        self._condition = threading.Condition()
        self._active = False
        self._foreground_waiting = 0

    @contextmanager
    def acquire(self, cancel, *, foreground=False):
        acquired = False
        with self._condition:
            if foreground:
                self._foreground_waiting += 1
            try:
                while not cancel.is_set():
                    if not self._active and (foreground or not self._foreground_waiting):
                        self._active = acquired = True
                        break
                    self._condition.wait(.05)
            finally:
                if foreground:
                    self._foreground_waiting -= 1
        try:
            yield acquired
        finally:
            if acquired:
                with self._condition:
                    self._active = False
                    self._condition.notify_all()


class RehearsalProposer:
    """Separate controller state, shared resident workers, public images only."""
    def __init__(self, bridge, priority):
        from .fast_controller import FastController
        from .trial_models import ImageObserver
        source = bridge.controller
        self._bridge = bridge
        self.pool = getattr(source, 'pool', None)
        self._source_controller = source
        self._source_observer = bridge.main.perception.observer
        self.controller = self.pool.new_controller() if self.pool is not None else FastController(_borrow_client(source.client), source.model_id,
            max_input_chars=source.max_input_chars, max_output_chars=source.max_output_chars,
            effort_mode=getattr(source, 'effort_mode', 'user'), effort_level=getattr(source, 'effort_level', 'off'))
        from .rehearsal_contract import make_controller_effort_policy
        self.controller_effort_policy = make_controller_effort_policy(self.controller)
        perception = bridge.main.perception
        self.observer = ImageObserver(_borrow_client(perception.observer), observer_id=perception.observer_id,
                                     compact_pixels=perception.compact_pixels)
        self.sampling = dict(bridge.sampling)
        self.prepare = getattr(source, 'prepare_residency', None)
        self.priority = priority
        self._scope = None
        self._borrowed_ready = False
        self.inference_calls = 0

    def fork(self):
        """Independent guidance, request metrics and vision cache for one branch."""
        return type(self)(self._bridge, self.priority)

    def __call__(self, state, assignment, feedback, cancel):
        from .controller_delegation import restricted_action_schema
        from .fast_controller import ControllerRequest
        from .fast_controller_runtime import controller_action_schema, visual_observation
        from .visual_decision import _frame
        plan = assignment.get('controller')
        if plan is None:
            if 'controller_effort' in assignment:
                raise ValueError('Rehearsal controller_effort requires a controller assignment.')
            return {'handoff': 'No adaptive assignment.'}
        if 'controller_effort' in assignment:
            if assignment['controller_effort'] is None:
                raise ValueError('Omit unused rehearsal controller_effort rather than using null.')
            from .fcm_effort import resolve_effort
            resolve_effort(self.controller.model_id, self.controller.effort_mode,
                           self.controller.effort_level, requested=assignment['controller_effort'])
        image, identity = _frame(state['observation'])
        scope = str(feedback['branch_id'])
        if self._scope != scope:
            self.controller.reset()
            self.inference_calls = 0
            guidance = deepcopy(plan)
            for key in ('question', 'expected'):
                if key in assignment:
                    guidance[key] = assignment[key]
            self.controller.set_guidance(scope=scope, version=1,
                text=json.dumps(guidance, separators=(',', ':'), ensure_ascii=False))
            self._scope = scope
        schema = restricted_action_schema(state['action_schema'], plan)
        parts = [{'type': 'text', 'text': 'Current isolated rehearsal observation.'}, image]
        frames = state.get('observation_frames') or []
        if len(frames) > 1:
            from .visual_decision import _temporal_sheet
            sheet, _ = _temporal_sheet(frames, identity)
            parts = [{'type': 'text', 'text': 'Ordered rehearsal frames, then current frame.'}, sheet, image]
        # Replay/branch stepping can run concurrently; shared inference cannot.
        with self.priority.acquire(cancel) as acquired:
            if not acquired:
                return {'handoff': 'Cancelled.'}
            if callable(self.prepare) and not self.prepare(cancel):
                return {'handoff': 'Controller residency unavailable.'}
            # Residency may set a startup reserve on the source client. Borrow
            # its fitted request configuration, not a pre-load stale copy.
            if not self._borrowed_ready:
                if self.pool is not None:
                    self.controller.client = self.pool.new_controller().client
                else:
                    self.controller.client = _borrow_client(self._source_controller.client)
                self.observer.observer = _borrow_client(self._source_observer)
                self._borrowed_ready = True
            transformed, _ = self.observer.observe_messages(
                [{'role': 'user', 'content': parts}], cancel, sampling=self.sampling)
        if transformed is None or cancel.is_set():
            return {'handoff': 'Cancelled.'}
        observation = visual_observation(transformed)
        feedback = deepcopy(feedback)
        memory = feedback.pop('origin_context', {})
        request = ControllerRequest(scope=scope, revision=identity['rgba_sha256'],
            objective=plan['goal'], observation=observation,
            response_schema=controller_action_schema(schema), action_affordances=schema,
            beliefs=deepcopy(memory.get('beliefs', ())), notes=memory.get('notes', ''),
            feedback=feedback, require_guidance=True,
            reasoning_effort=assignment.get('controller_effort'),
            instructions='Isolated rehearsal only. Follow the assigned question and stop conditions. '
                         'Notes and beliefs are frozen premises from the branch origin. '
                         'Report uncertainty; these observations do not describe the live environment.')
        # The shared pool admits this background call at an inference boundary;
        # its separate worker does not hold the shared vision lease.
        try:
            verdict = self.controller.propose(request, cancel, is_current=lambda: not cancel.is_set())
        finally:
            self.inference_calls += int(self.controller.last_metrics.get('agent_fcm_inference_started') is True)
        if verdict.route != 'act':
            return {'handoff': verdict.reason or 'Controller returned control.'}
        return deepcopy(verdict.response)


def wire_rehearsal_models(planner, bridge):
    """Opt-in per run; default decisions pay no scheduling overhead."""
    priority = InferencePriority()
    planner.rehearsal_priority = priority
    planner.rehearsal_proposer = RehearsalProposer(bridge, priority) if bridge is not None else None
    if bridge is not None:
        bridge.main.perception.inference_priority = priority
        reasoner = bridge.main.reasoner
        observer = bridge.main.perception.observer
        shared_worker = (getattr(reasoner, 'server', None) is not None
                         and getattr(reasoner, 'server', None) is getattr(observer, 'server', None))
        if shared_worker or bridge.main.model_id == bridge.main.observer_id:
            bridge.main.rehearsal_reasoner_priority = priority
    planner.rehearsal_controller_effort_policy = (
        deepcopy(planner.rehearsal_proposer.controller_effort_policy) if planner.rehearsal_proposer is not None else None)
