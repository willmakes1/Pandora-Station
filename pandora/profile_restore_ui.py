"""Read-only restore checklist shared by profile management and active review."""
from PyQt6.QtWidgets import QGridLayout, QLabel, QWidget


class RestoreChecklist(QWidget):
    """Display verified state; navigation never marks a review complete."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAccessibleName('Agent restore checklist')
        self.setMinimumWidth(0)
        self.rows = {}
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(12)
        self.grid.setVerticalSpacing(9)
        self.grid.setColumnStretch(1, 1)
        for index, (key, title) in enumerate((
                ('archive', 'Archive'), ('sandbox', 'Sandbox'), ('model', 'Model'),
                ('connections', 'Connections'), ('activity', 'Saved work'))):
            label, status = QLabel(title), QLabel()
            status.setWordWrap(True)
            status.setAccessibleName(title + ' restore status')
            self.grid.addWidget(label, index, 0)
            self.grid.addWidget(status, index, 1)
            self.rows[key] = status

    def add_action(self, key, button):
        self.grid.addWidget(button, list(self.rows).index(key), 2)

    def _status(self, key, text, kind='pending', tip=''):
        label = self.rows[key]
        label.setText(text)
        color = {'done': '#86D5B5', 'pending': '#B9C8EF', 'blocked': '#EFB46E', 'neutral': '#A9B2C4'}[kind]
        label.setStyleSheet('color: ' + color + ';')
        label.setToolTip(tip)
        label.setToolTipDuration(18000)

    def set_state(self, *, imported, sandbox_state, current=False, review_confirmed=False,
                  sandbox_verified=None):
        self._status('archive', 'Imported' if imported else 'Check import',
                     'done' if imported else 'neutral', 'Import verifies the archive before creating a separate profile.')
        if sandbox_state in {'restore_pending', 'setup_incomplete'}:
            self._status('sandbox', 'Restore needed' if sandbox_state == 'restore_pending' else 'Setup incomplete',
                         'blocked', 'Finish Set up sandbox before opening this imported profile.')
        elif sandbox_state == 'ready' and sandbox_verified is not False:
            self._status('sandbox', 'Ready', 'done', 'A separate sandbox has been set up for this profile.')
        elif sandbox_state == 'not_configured':
            self._status('sandbox', 'Not included', 'neutral',
                         'This backup has no sandbox to restore. Set one up separately for code and file tools.')
        else:
            self._status('sandbox', 'Needs attention', 'blocked', 'Review the current sandbox message before resuming.')
        for key in ('model', 'connections'):
            self._status(key, 'Review confirmed' if review_confirmed else 'Review needed' if current else 'Review after opening',
                         'done' if review_confirmed else 'pending',
                         'The Resume saved work confirmation records your review. Opening settings alone does not complete it.')
        self._status('activity', 'Import pause released' if review_confirmed else 'Paused for review',
                     'done' if review_confirmed else 'pending',
                     'Resume removes the import pause only. Permissions and Run autonomous activity remain separate choices.')
