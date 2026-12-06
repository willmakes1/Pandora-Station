"""Start and observe an unassigned PC/Mini session from the running GUI."""
import json
import threading
import uuid

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDialog, QHBoxLayout, QLabel, QPlainTextEdit, QPushButton, QVBoxLayout

from .config import DATA
from .group_control import GroupControlStore, default_path
from .peer_planning import read_context
from .peer_work import WorkRemote, configured_sandbox_client, run_work_session
from .persona import build_system_prompt


def turn_text(row):
    action = row.get('action') or {}
    params = action.get('parameters') or {}
    result = row.get('result') or {}
    name = action.get('action', 'Turn')
    detail = next((params[k] for k in ('text', 'reason', 'summary') if params.get(k)), action.get('summary', ''))
    lines = [f"{name} · {params['path']}" if params.get('path') else name, detail]
    if not result.get('ok'):
        lines.append(result.get('message') or result.get('error_type') or 'Action did not complete.')
    elif name in {'run_python', 'run_blender'}:
        lines.append(f"Exit code {result.get('exit_code')}")
        lines.append(str(result.get('stdout', '') or result.get('stderr', ''))[:500])
    elif name == 'write':
        lines.append('Saved changes' if result.get('before_manifest') != result.get('after_manifest') else 'File already matched')
    elif name == 'list':
        lines.append(', '.join(result.get('files', []))[:500] or 'Workspace is empty')
    elif name == 'read':
        lines.append(str(result.get('content', ''))[:500])
    tokens = (row.get('metrics') or {}).get('agent_reasoning_tokens')
    if tokens:
        lines.append(f'Extended reasoning · {tokens} tokens')
    return '\n'.join(str(value) for value in lines if value)


class JointWorkView:
    def __init__(self, controller):
        self.controller = controller
        self.session = None
        self.dialog = None
        # The UI thread owns the checkbox. The model thread samples this flag
        # once per PC turn, including while this monitor is hidden.
        self.thinking = threading.Event()
        checkbox = controller.window.enable_thinking
        checkbox.toggled.connect(self._set_thinking)
        self._set_thinking(checkbox.isChecked())

    def _set_thinking(self, enabled):
        if enabled:
            self.thinking.set()
        else:
            self.thinking.clear()

    def _show(self):
        if self.dialog is None:
            self.dialog = QDialog(self.controller.window)
            self.dialog.setWindowTitle('Harley & Mini')
            self.dialog.resize(640, 460)
            layout = QVBoxLayout(self.dialog)
            top = QHBoxLayout()
            self.phase = QLabel()
            self.phase.setTextFormat(Qt.TextFormat.PlainText)
            self.phase.setWordWrap(True)
            top.addWidget(self.phase, 1)
            self.stop = QPushButton('Stop session')
            self.stop.clicked.connect(self._stop)
            top.addWidget(self.stop)
            layout.addLayout(top)
            self.feed = QPlainTextEdit()
            self.feed.setReadOnly(True)
            self.feed.setMaximumBlockCount(1200)
            self.feed.setAccessibleName('Joint work activity')
            layout.addWidget(self.feed)
        self.dialog.show()
        self.dialog.raise_()
        self.dialog.activateWindow()

    def _stop(self):
        if self.session and self.controller.job_kind == 'peer_work':
            self.controller.cancel.set()
            self.stop.setEnabled(False)
            self.phase.setText('Stopping session…')

    def open(self):
        c = self.controller
        from .workspace_backend import collaboration_enabled
        if not collaboration_enabled():
            c.window.set_status('Mini is disabled. Activate runs Harley independently in her local workspace.')
            return
        if self.session:
            self._show()
            return
        if c._closed or c._recovery_blocked():
            return
        if c._activation is not None or c.recording or (c.job and c.job.is_alive()):
            c.window.set_status('Wait for the current action to finish, then click Work together.')
            return
        if self.open in c.idle.pending or c.idle.defer(self.open):
            return
        settings = c.current()
        if settings.get('agent_provider') not in {'native_steering', 'llama_cached', 'ollama', 'llama_cpp', 'qwen3_omni'}:
            c.window.set_status('Select a reasoner with structured tool support in AI Agents.')
            return
        store = GroupControlStore(default_path(DATA))
        policy = store.status()
        if policy['mode'] != 'awake' or policy.get('review_required') is not False:
            c.window.set_status('Work together needs the group awake and autonomous work enabled.')
            return
        if (policy.get('headless') or {}).get('running'):
            c.window.set_status('A joint runner already owns the group. Open the red diamond for its status.')
            return
        session = str(uuid.uuid4())
        self._show()
        self.session = session
        self.feed.clear()
        self.stop.setEnabled(True)
        self.phase.setText('Reading saved goals and connecting to Mini…')
        def work(cancel):
            outcome = 'Session stopped'
            def notice(**values):
                c.emit('joint_progress', session=session, **values)
            def progress(actor, turn, row):
                label = 'Harley' if actor == 'harley-pc' else 'Mini'
                if row is None:
                    notice(phase=f'{label} is choosing what to do · turn {turn}')
                else:
                    notice(line=f'{label} · {turn_text(row)}')
            try:
                config_path = DATA / 'collaboration/pc_config.json'
                config = json.loads(config_path.read_text('utf8'))
                from .workspace_backend import require_collaboration
                require_collaboration(config)
                sandbox = configured_sandbox_client(config_path)
                status = sandbox.status()
                if not status.get('execution_available'):
                    raise RuntimeError("Mini's sandbox is unavailable.")
                existing = status.get('active_work_session')
                if existing:
                    if existing != sandbox.session_id or sandbox.result(existing).get('running') != 0:
                        raise RuntimeError('Mini already has a work session in progress.')
                    sandbox.close(existing)  # Release the idle tool's admission. Its files persist.
                if cancel.is_set():
                    return
                context = read_context(settings, DATA, activity_limit=8, memory=c.memory)
                directory = DATA / 'collaboration/work_sessions' / session / 'artifacts'
                from .persona import autonomy_instruction
                system_prompt = build_system_prompt(settings)
                decision_policy = autonomy_instruction(settings)
                if decision_policy and decision_policy not in system_prompt:
                    system_prompt += '\n\n' + decision_policy
                report = run_work_session(c.reasoning_client(settings), WorkRemote(config['remote_argv'], timeout=None),
                    sandbox, context=context, system_prompt=system_prompt, group_store=store,
                    artifact_dir=directory, session_id=session, operator_cancel=cancel, progress=progress,
                    application_client=True, budget=c.idle.storage, turn_thinking=self.thinking.is_set,
                    specialist_settings=settings, memory=c.memory,
                    expected_mini_context_sha256=status['context_snapshot_sha256'])
                last_actor = report['turns'][-1]['actor'] if report['turns'] else None
                who = 'Mini' if last_actor == 'mini-harley' else 'Harley'
                outcome = {'model_chose_wait': f'{who} chose to wait.', 'interrupted': 'Session stopped.',
                           'finished_with_execution_evidence': 'Finished with verification.'}.get(
                               report['outcome'], report['outcome'].replace('_', ' ').capitalize())
                if report['errors']:
                    notice(line=report['errors'][-1].get('message', 'Session reported an error.'))
                if not report['admission_closed']:
                    outcome += ' Mini has not confirmed closure.'
                notice(line=f"Transcript saved in {directory}")
                if report['admission_closed']:
                    from scripts.record_peer_work import record_review
                    record_review(directory / 'work_transcript.json', memory=c.memory, report=report)
            except Exception as exc:
                outcome = f'{outcome} · {exc}'
            finally:
                notice(done=True, phase=outcome)
        if c.run(work, 'Starting a joint session', kind='peer_work'):
            c.window.joint_work_button.setText('Watch session')
        else:
            self.observe({'session': session, 'done': True, 'phase': 'Session did not start.'})

    def observe(self, event):
        if event['session'] != self.session:
            return
        if 'line' in event:
            self.feed.appendPlainText(event['line'] + '\n')
        if 'phase' in event:
            self.phase.setText(event['phase'])
        if event.get('done'):
            self.stop.setEnabled(False)
            self.session = None
            self.controller.window.joint_work_button.setText('Work together')
            self.controller.window.set_status(event['phase'])
