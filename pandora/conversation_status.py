"""Public work state from host receipts, independent of model prose/stream text."""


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
                   'next_step': next_step, 'action': action})

    def start(self):
        self.show('working', 'Preparing the request.', action='prompt')

    def checkpoint(self, task_id, *, focused=False):
        self.task_id = task_id
        self.pending = True
        self.show('working', 'Task saved. Choosing the next step.',
                  next_step=('Progress and checkpoints are in Kanban.' if focused else
                             'Saved in Kanban; the current agenda was not replaced.'), action='kanban')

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
