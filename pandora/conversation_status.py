"""Public work state from host receipts, independent of model prose/stream text."""
from dataclasses import dataclass, field
import re


@dataclass(frozen=True)
class SelectionRecovery:
    """One scheduling preference, never a prompt, a plan or a tool permission."""
    epoch: int
    agenda_id: str
    task_id: str
    revision: int

    @classmethod
    def capture(cls, memory, epoch, request, task_id=''):
        """Bind before inference. Never match a different task by title or recency."""
        from .workspace_progress import explicit_build_resume
        if not task_id and not explicit_build_resume(request):
            return None
        if not callable(getattr(type(memory), 'work_brief', None)):
            return None
        try:
            agenda = memory.current_agenda()
            if not agenda.get('id') or not agenda.get('text', '').strip():
                return None
            task = memory.work_brief(agenda_id=agenda['id'])
            if (task.get('status') != 'in_progress' or not task.get('task_id')
                    or type(task.get('revision')) is not int):
                return None
            if task_id:
                if task_id != task['task_id']:
                    return None
            else:
                # An explicit continuation may predate the first saved tool
                # receipt. Only the already focused goal can be reconsidered.
                lead = request.splitlines()[0].strip()
                if not (re.fullmatch(r'(?:please\s+)?(?:continue|resume|keep going|carry on)[.!]?', lead, re.I)
                        or re.search(r'\b(?:current|active|focused)\s+(?:project|task|agenda|work)\b', lead, re.I)
                        or re.search(r'(?<![\w-])' + re.escape(task['task_id']) + r'(?![\w-])', lead)):
                    return None
            return cls(epoch, agenda['id'], task['task_id'], task['revision'])
        except (ValueError, RuntimeError, OSError):
            # This optional optimization must never prevent a normal chat turn.
            return None

    def current(self, memory, epoch, *, message_id=None):
        from .work_eligibility import assert_work_eligible
        if self.epoch != epoch:
            return False
        try:
            agenda = memory.current_agenda()
            if agenda.get('id') != self.agenda_id or not agenda.get('text', '').strip():
                return False
            tasks = memory.harness_records('tasks', ident=self.task_id, include_phase=False)
            if (len(tasks) != 1 or tasks[0].get('status') != 'in_progress'
                    or tasks[0].get('agenda_id') != self.agenda_id
                    or tasks[0].get('revision') != self.revision):
                return False
            assert_work_eligible(memory, work_item_id=self.task_id,
                                 source_refs=[message_id] if message_id else ())
            return True
        except (ValueError, RuntimeError, OSError):
            return False


@dataclass(frozen=True)
class ChatRetry:
    """One in-memory user request. Never retain a tool call or a generated response."""
    epoch: int
    prompt_id: str
    session_id: str
    speaker_id: str
    speaker_source: str
    task_id: str
    text: str = field(repr=False)
    recovery: SelectionRecovery | None = None

    def matches(self, epoch, turn, session_id, speaker_id):
        return bool(self.epoch == epoch and self.prompt_id == turn.get('prompt_id')
                    and self.session_id == (session_id or '') == turn.get('session_id')
                    and self.speaker_id == speaker_id and not turn.get('completed')
                    and not turn.get('cancelled'))

    def check_saved_work(self, memory, message_id):
        """A removed, parked or completed project cannot be recreated by Retry."""
        from .work_eligibility import assert_work_eligible
        if self.task_id:
            from .project_intake import find_build_request
            found = find_build_request(memory, self.text, session_id=self.session_id, prompt_id=self.prompt_id)
            if (found.get('work_item_id') != self.task_id or
                    found.get('task_status') not in ('queued', 'in_progress')):
                raise ValueError('The saved task is no longer active. Review it in Kanban before continuing.')
        if self.task_id or message_id:
            assert_work_eligible(memory, work_item_id=self.task_id,
                                 source_refs=[message_id] if message_id else ())


class ConversationWorkStatus:
    def __init__(self, emit, *, automatic=False):
        self.emit = emit
        self.automatic = automatic
        self.last_success = ''
        self.task_id = ''
        self.pending = False
        self.terminal = False

    def show(self, state, summary, *, next_step='', action='activity'):
        self.emit({'state': state, 'summary': summary, 'last_success': self.last_success,
                   'next_step': next_step, 'action': action,
                   **({'task_id': self.task_id} if self.task_id else {})})

    def start(self):
        self.show('working', 'Preparing the request.', action='prompt')

    def checkpoint(self, task_id, *, focused=False):
        self.task_id = task_id
        self.pending = True
        self.show('working', 'Task saved. Choosing the next step.',
                  next_step=('Progress and checkpoints are in Kanban.' if focused else
                             'Saved in Kanban; the current agenda was not replaced.'), action='kanban')

    def route_failed(self, *, first, corrected=False, validator=''):
        reason = {
            'additionalProperties': 'Extra field in the action selection.',
            'required': 'Missing action name.',
            'enum': 'Unrecognized action.',
        }.get(validator, 'Invalid action format.')
        summary = reason + (' No tool ran.' if first else ' Earlier steps may have run.')
        why = 'Correction failed. ' if corrected else ''
        self.stop(summary, next_step=why + ('Review the saved task.' if self.task_id else 'Review the request.'),
                  action='kanban' if self.task_id else 'prompt')

    def observed(self, call, result):
        if not isinstance(result, dict) or result.get('status') != 'completed':
            return
        inner = result.get('result')
        if isinstance(inner, dict) and (inner.get('ok') is False or inner.get('error')
                or type(inner.get('exit_code')) is int and inner['exit_code'] != 0):
            return
        action = call.get('action', '')
        operation = (call.get('parameters') or {}).get('operation', '')
        # Operation names are host-validated IDs; do not repeat code or stdout.
        label = (operation or action).replace('_', ' ')
        self.last_success = label + ' returned successfully; project verification is separate.'
        self.show('working', 'Reviewing the last result and choosing the next step.')

    def stop(self, summary, *, state='error', next_step='', action=None):
        self.terminal = True
        if not next_step:
            next_step = ('Review the error in Activity, then resume the saved task from Kanban.'
                         if self.task_id else 'Review the error in Activity, then send a continuation prompt.')
        self.show(state, summary, next_step=next_step, action=action or 'activity')

    def finish(self, *, cancelled=False):
        if self.terminal:
            return
        if cancelled:
            self.stop('Work was interrupted; no completion was recorded.', state='paused',
                      next_step='Review saved progress before continuing.', action='kanban' if self.task_id else 'prompt')
        elif self.pending:
            self.stop('This turn ended; the project is still open.', state='waiting',
                      next_step=('Automatic Activity is enabled. Check the active task in Kanban.' if self.automatic else
                                 'Automatic Activity is off. Continue in Prompt, or focus the task in Kanban and enable Activity.'),
                      action='kanban' if self.task_id else 'prompt')
        else:
            self.terminal = True
            self.show('finished', 'The reply is complete.', action='prompt')
