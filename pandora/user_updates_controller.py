"""Operator-authored updates, delivered only at ordinary agent boundaries.

The inbox is local task state, never benchmark input or a permission grant.
"""
from copy import deepcopy
import json
from pathlib import Path


class UserUpdatePending(Exception):
    """A completed generation must be reconsidered before another action."""


def append_user_updates(messages, records, *, json_context=False):
    """Extend the current request once; keep images, receipts and speaker identity."""
    result = list(messages)
    indices = [i for i, row in enumerate(result)
               if row.get('role') == 'user' and not row.get('_tool_receipt')]
    anchored = [i for i in indices if result[i].get('_request_anchor')]
    if not indices or not records:
        return result
    index = (anchored or indices)[-1]
    row = deepcopy(result[index])
    known = set(row.get('_user_update_ids', []))
    added = [r for r in records if r['id'] not in known]
    if not added:
        return result
    updates = [{'id': r['id'], 'text': r['text']} for r in added]
    addition = ('\n\nUser updates to this same task, in order. Retain the original goal and completed results; '
                'reconsider unexecuted actions where needed. Existing permissions still apply.\n' +
                json.dumps(updates, ensure_ascii=False, separators=(',', ':')))
    content = row.get('content', '')
    if isinstance(content, str):
        try:
            value = json.loads(content)
        except (ValueError, TypeError):
            value = None
        if isinstance(value, dict) and (json_context or value.get('type') == 'speaker_turn'):
            if value.get('type') == 'speaker_turn' and isinstance(value.get('text'), str):
                value['text'] += addition
            else:
                value['user_updates'] = [*value.get('user_updates', []), *updates]
            row['content'] = json.dumps(value, ensure_ascii=False, separators=(',', ':'))
        else:
            row['content'] = content + addition
    elif isinstance(content, list):
        row['content'] = [*content, {'type': 'text', 'text': addition}]
    else:
        raise ValueError('The active user message cannot receive text updates.')
    row['_request_anchor'] = True
    row['_user_update_ids'] = list(dict.fromkeys([*row.get('_user_update_ids', []), *(r['id'] for r in added)]))
    result[index] = row
    return result


class UserUpdatesControllerMixin:
    def initialize_user_updates(self):
        self._user_update_inbox = None
        self._chat_user_update_target = None
        signal = getattr(self.window, 'user_updates_requested', None)
        if signal is not None:
            signal.connect(self.open_user_updates)
        from PyQt6.QtCore import QTimer
        QTimer.singleShot(0, self.refresh_user_update_ui)

    def _updates(self):
        if self._user_update_inbox is None:
            from .config import DATA
            from .user_updates import UserUpdateInbox
            root = getattr(self.memory, '_owned_data_root', None) or DATA
            self._user_update_inbox = UserUpdateInbox(Path(root), budget=getattr(self, 'storage', None))
        return self._user_update_inbox

    @staticmethod
    def user_update_target_for_activity(activity, context=None):
        context = context if context is not None else (activity or {}).get('context', {})
        inherited = context.get('user_update_target') if isinstance(context, dict) else None
        if isinstance(inherited, str) and inherited:
            return inherited
        agenda = context.get('working_agenda_id') if isinstance(context, dict) else None
        if isinstance(agenda, str) and agenda:
            return 'agenda:' + agenda
        return 'activity:' + activity['id'] if activity else None

    def active_user_update_target(self):
        if getattr(self, '_closed', False) or getattr(self, '_visual_trial_token', None) is not None:
            return None
        job = getattr(self, 'job', None)
        if job and job.is_alive():
            return self._chat_user_update_target if self.job_kind == 'chat' else None
        idle = getattr(self, 'idle', None)
        return self.user_update_target_for_activity(idle.activity) if idle and idle.activity else None

    def pending_user_updates(self, target):
        return bool(target and self._updates().pending(target))

    def user_update_records(self, target):
        if not target:
            return []
        inbox = self._updates()
        direct = inbox.included(target)
        resolver = getattr(self.memory, 'agenda_user_update_ids', None)
        bound = (inbox.included_by_ids(resolver(target[len('agenda:'):]))
                 if target.startswith('agenda:') and callable(resolver) else [])
        rows = {row['id']: row for row in (*bound, *direct)}
        return sorted(rows.values(), key=lambda row: (row['created_at'], row['id']))

    def take_user_updates(self, target):
        rows = self._updates().include_pending(target) if target else []
        if rows:
            self.emit('user_update_status', text='Update included in next decision')
        return rows

    def conversation_user_update_boundary(self, epoch):
        if epoch == self.chat_epoch and self.pending_user_updates(self._chat_user_update_target):
            raise UserUpdatePending()

    def complete_user_update_turn(self, epoch):
        target = self._chat_user_update_target
        return not target or epoch != self.chat_epoch or self._updates().complete_target(target)

    def queue_user_update_if_busy(self, text, *, metadata=None, speaker_id='', speaker_source=''):
        target = self.active_user_update_target() or getattr(self.window, '_user_update_target', None)
        if not target:
            return False
        if not isinstance(text, str) or not text.strip():
            return True
        if (metadata or {}).get('file_paths') or (metadata or {}).get('image_paths'):
            self.window.set_status('Queued updates support text only; keep attachments for a separate turn.')
            return True
        try:
            row = self._updates().enqueue(target, text, session_id=self.memory_session_id or '',
                                           speaker_id=speaker_id or '', speaker_source=speaker_source or '')
        except (ValueError, RuntimeError, OSError) as exc:
            self.window.reject_user_update('Update was not queued: ' + str(exc))
            return True
        # Do not interrupt idle work, change the chat epoch or touch cancellation.
        self.window.append_message('You · queued update', text, preserve_stream=True)
        self.window.set_user_update_status('Queued for next step' if row['status'] == 'queued' else 'Update waiting · Memory → Queued updates')
        return True

    def refresh_user_update_ui(self):
        if getattr(self, '_closed', False):
            return
        self.window.set_user_update_target(self.active_user_update_target())
        try:
            records = self._updates().records()
        except (ValueError, RuntimeError, OSError) as exc:
            self.window.set_user_update_status('Updates unavailable: ' + str(exc))
            return
        active = self.active_user_update_target()
        pending = [r for r in records if r['status'] in {'queued', 'waiting', 'included'}
                   and (r['status'] != 'included' or r['target'] != active)]
        if pending:
            self.window.set_user_update_status(f'{len(pending)} pending update(s) · Memory → Queued updates')
        elif not active:
            self.window.set_user_update_status('')

    def finish_user_update_turn(self):
        target = self._chat_user_update_target
        if target:
            try:
                self._updates().mark_target_closed(target)
            except (ValueError, RuntimeError, OSError) as exc:
                self.window.set_status('Could not checkpoint update status: ' + str(exc))
            finally:
                self._chat_user_update_target = None
        self.refresh_user_update_ui()

    def open_user_updates(self):
        from PyQt6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QListWidget,
                                    QPlainTextEdit, QPushButton, QLabel)
        dialog = QDialog(self.window)
        dialog.setWindowTitle('Queued updates')
        dialog.resize(640, 440)
        layout = QVBoxLayout(dialog)
        caption = QLabel()
        layout.addWidget(caption)
        listing, detail = QListWidget(), QPlainTextEdit()
        detail.setReadOnly(True)
        layout.addWidget(listing, 1); layout.addWidget(detail, 2)
        actions = QHBoxLayout(); layout.addLayout(actions)
        draft = self.window.prompt.toPlainText()
        copy_button = QPushButton('Append to Prompt' if draft.strip() else 'Copy to Prompt')
        copy_button.setToolTip('Return to Prompt without sending. The original update stays with its task.')
        dismiss_button, close = QPushButton('Dismiss'), QPushButton('Close')
        for button in (copy_button, dismiss_button, close): actions.addWidget(button)
        rows = []
        def populate():
            latest = reversed(self._updates().records())
            rows[:] = sorted(latest, key=lambda row: row['status'] not in {'queued', 'waiting'})
            pending = sum(row['status'] in {'queued', 'waiting'} for row in rows)
            caption.setText(f'{pending} pending' if pending else 'No pending updates')
            listing.clear()
            for row in rows:
                listing.addItem(f"{row['status']} · {row['text'][:90].replace(chr(10), ' ')}")
            if rows:
                listing.setCurrentRow(0)
            else:
                show()
        def selected():
            index = listing.currentRow()
            return rows[index] if 0 <= index < len(rows) else None
        def show():
            row = selected()
            copy_button.setEnabled(bool(row))
            dismiss_button.setEnabled(bool(row) and row['status'] not in {'completed', 'dismissed'})
            detail.setPlainText((row['target'] + '\n\n' + row['text']) if row else '')
        def copy():
            row = selected()
            if row:
                prompt = self.window.prompt
                if prompt.toPlainText().strip():
                    from PyQt6.QtGui import QTextCursor
                    prompt.moveCursor(QTextCursor.MoveOperation.End)
                    prompt.insertPlainText('\n\n' + row['text'])
                else:
                    prompt.setPlainText(row['text'])
                dialog.accept()
                self.window._work_status_action('prompt')
        def dismiss():
            row = selected()
            if row:
                self._updates().dismiss(row['id']); populate(); self.refresh_user_update_ui()
        listing.currentRowChanged.connect(show)
        copy_button.clicked.connect(copy); dismiss_button.clicked.connect(dismiss); close.clicked.connect(dialog.accept)
        populate()
        dialog.exec()
