"""Operator VM file browser for the active agent workspace."""
from datetime import datetime
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import threading
import uuid

from PyQt6.QtCore import Qt, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QPixmap
from PyQt6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QPlainTextEdit,
    QPushButton, QScrollArea, QSplitter, QStackedWidget, QStyle, QTreeWidget,
    QTreeWidgetItem, QVBoxLayout,
    QWidget,
)

from .vm_file_client import VMFileClient, site_preview
from .mini_workspace_view import workspace_path
from .workspace_backend import workspace_label
from .website_catalog import SITES


def _managed_site_url(key):
    from .website_publisher import managed_site_url
    return managed_site_url(key)


def _size_label(size):
    for unit in ('B', 'KiB', 'MiB', 'GiB'):
        if size < 1024 or unit == 'GiB':
            return f'{size:,} B' if unit == 'B' else f'{size:.1f} {unit}'
        size /= 1024


class _FileItem(QTreeWidgetItem):
    """Sort sizes numerically rather than by their formatted labels."""
    def __lt__(self, other):
        column = self.treeWidget().sortColumn()
        left = self.data(column, Qt.ItemDataRole.UserRole)
        right = other.data(column, Qt.ItemDataRole.UserRole)
        if column in (1, 3):
            return (left or 0) < (right or 0)
        return self.text(column).casefold() < other.text(column).casefold()


class VMFilesDialog(QDialog):
    result = pyqtSignal(object, object, str)
    site_status = pyqtSignal(str, bool)

    def __init__(self, parent):
        super().__init__(parent)
        self.setObjectName('vmFiles')
        self.setWindowTitle('VM Files')
        self.resize(1100, 650)
        self.setStyleSheet("""
            QDialog#vmFiles { background: #10131A; }
            QLabel { color: #CFD8EA; }
            QComboBox, QLineEdit, QPushButton { background: #1B2433; color: #E0E7F5;
                border: 1px solid #39465C; border-radius: 4px; padding: 6px; }
            QPushButton:hover { background: #2A3B55; }
            QPushButton:disabled, QComboBox:disabled { color: #718098; }
            QComboBox QAbstractItemView { background: #151B26; color: #E0E7F5;
                selection-background-color: #30446B; }
            QHeaderView::section { background: #202B3B; color: #CFD8EA; border: 0;
                padding: 6px; }
            QTreeWidget { background: #151B26; color: #CFD8EA; border: 1px solid #2D374B;
                          selection-background-color: #30446B; selection-color: #F1F3FA; }
            QPlainTextEdit { background: #111722; color: #E0E7F5; border: 1px solid #313C51;
                             selection-background-color: #465FA1; selection-color: #F1F3FA; }
            QStackedWidget#vmFilePreview { background: #111722; }
            QScrollArea, QScrollArea > QWidget > QWidget { background: #111722; }
        """)
        self.client = None
        self.preview = None
        self.site_previews = {}
        self._preview_lock = threading.RLock()
        self._previews_stopped = False
        self.backend_label = workspace_label()
        self.busy = False
        self.folder = ''
        self.next_offset = None
        self.total_entries = None
        self.history = []
        self.location = None
        self.loaded_location = None
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(180)
        self.preview_timer.timeout.connect(lambda: self._open(self.files.currentItem(), navigate=False))
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.sessions = QComboBox()
        self.sessions.setAccessibleName('Workspace session')
        self.sessions.setToolTip('The agent’s persistent workspace and earlier task workspaces. Each has separate files.')
        self.areas = QComboBox()
        self.areas.setAccessibleName('Workspace area')
        self.areas.addItem('Artifacts · /data', 'data')
        self.areas.addItem('Source code · /work', 'work')
        self.areas.setToolTip('/data: saved Blender, CAD, images and other output. /work: saved source files.')
        controls.addWidget(self.sessions, 1)
        controls.addWidget(self.areas)
        self.refresh_button = self._button(controls, 'Refresh', self.refresh)
        self.import_button = self._button(controls, 'Import files…', self._import_files)
        self.import_button.setToolTip('Copy selected CAD files/documents into this workspace. Originals are retained; archives are not executed or extracted.')
        self.refresh_button.setToolTip('Reconnect and refresh this folder without returning to its root.')
        self.back = self._button(controls, 'Back', self._back)
        self.back.setToolTip('Return to the previous folder visited in this browser.')
        self.up = self._button(controls, 'Up', self._up)
        self.up.setToolTip('Open the parent folder within the selected workspace area.')
        self.root = self._button(controls, 'Root', self._root)
        self.root.setToolTip('Return to the root of the selected /data or /work area.')
        self.more = self._button(controls, 'More files', self._more)
        self.more.setToolTip('Load the next page of this folder’s entries. The name filter applies to loaded entries only.')
        layout.addLayout(controls)
        address = QHBoxLayout()
        self.path = QLineEdit('/data')
        self.path.setAccessibleName('VM path')
        self.path.setToolTip('Enter a folder path beginning with /data or /work, then press Enter.')
        self.path.returnPressed.connect(self._go)
        address.addWidget(self.path, 3)
        self.go = self._button(address, 'Go', self._go)
        self.go.setToolTip('Open the folder entered in the VM path field.')
        self.filter = QLineEdit()
        self.filter.setPlaceholderText('Filter this folder')
        self.filter.setAccessibleName('Filter file names')
        self.filter.setClearButtonEnabled(True)
        self.filter.setToolTip('Filter the loaded entries by name. More files loads additional entries.')
        self.filter.textChanged.connect(self._filter)
        address.addWidget(self.filter, 1)
        self.apps_button = self._button(address, 'VM Apps', self.open_vm_apps)
        self.apps_button.setToolTip('View live runs, open code-server or choose a runtime for the active Code workspace.')
        self.apps_button.setAutoDefault(False)
        self.apps_button.setStyleSheet('QPushButton { color: #96f1c7; border-color: #35866c; }')
        self.apps_dialog = None
        layout.addLayout(address)
        self.connection = QLabel('Not connected · ' + self.backend_label)
        self.connection.setTextFormat(Qt.TextFormat.PlainText)
        self.connection.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.connection)
        panes = QSplitter()
        self.files = QTreeWidget()
        self.files.setHeaderLabels(['Name', 'Size', 'Type', 'Modified'])
        self.files.setRootIsDecorated(False)
        self.files.setColumnWidth(0, 250)
        self.files.setColumnWidth(1, 80)
        self.files.setColumnWidth(2, 75)
        self.files.setColumnWidth(3, 140)
        self.files.setSortingEnabled(True)
        self.files.sortItems(0, Qt.SortOrder.AscendingOrder)
        self.files.setAlternatingRowColors(True)
        self.files.setStyleSheet('QTreeWidget { alternate-background-color: #192130; }')
        self.files.setToolTip('Select a file to preview it. Double-click a folder to open it.')
        self.files.itemDoubleClicked.connect(lambda item, _: self._open(item))
        self.files.itemSelectionChanged.connect(self._selected)
        panes.addWidget(self.files)
        self.viewer = QStackedWidget()
        self.viewer.setObjectName('vmFilePreview')
        self.viewer.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setToolTip('Read-only preview of the selected file. Use Save copy to edit a separate local copy; this viewer does not run source code.')
        self.text.setPlaceholderText('Connect with Refresh to browse saved VM files.')
        self.viewer.addWidget(self.text)
        image_scroll = QScrollArea()
        self.image = QLabel()
        image_scroll.setWidget(self.image)
        self.viewer.addWidget(image_scroll)
        panes.addWidget(self.viewer)
        panes.setStretchFactor(0, 1)
        panes.setStretchFactor(1, 1)
        panes.setSizes([560, 500])
        layout.addWidget(panes, 1)
        footer = QHBoxLayout()
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        footer.addWidget(self.status, 1)
        self.view = self._button(footer, 'View', lambda: self._open(self.files.currentItem()))
        self.view.setToolTip('Preview the selected file or open the selected folder. Source code is displayed, not executed.')
        self.save_copy = self._button(footer, 'Save copy…', self._save_copy)
        self.open_site = self._button(footer, 'Open site preview', self._open_site)
        self.open_site.setToolTip('Preview this HTML file locally on this PC. Nothing is published online.')
        self.save_copy.setToolTip('Download a copy without changing the VM file.')
        layout.addLayout(footer)
        self.sessions.currentIndexChanged.connect(self._root)
        self.areas.currentIndexChanged.connect(self._root)
        self.result.connect(self._done)
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)
        self._buttons()

    @staticmethod
    def _button(layout, text, callback):
        button = QPushButton(text)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def _start(self, status, work, apply, *, announce_site=False):
        if self.busy:
            if announce_site:
                self.site_status.emit('Workspace busy · finish the current file request, then try again.', False)
            return
        self.preview_timer.stop()
        self.busy = True
        self._active_status = status
        self._announce_site = announce_site
        self.status.setText(status)
        if announce_site:
            self.site_status.emit(status, True)
        self._buttons()
        def background():
            try:
                value = work()
            except Exception as exc:
                self.result.emit(apply, None, str(exc))
            else:
                self.result.emit(apply, value, '')
        threading.Thread(target=background, name='Pandora VM files', daemon=True).start()

    def _done(self, apply, value, error):
        self.busy = False
        self._buttons()
        if error:
            if self._active_status == 'Connecting to workspace…':
                self.connection.setText('Connection failed · ' + self.backend_label)
            elif self._active_status == 'Reading folder…':
                self.connection.setText('Folder unavailable · ' + self.path.text())
            self.status.setText('Unable to complete request: ' + error)
            if self._announce_site:
                self.site_status.emit('Unable to open site: ' + error, False)
            if not self.files.topLevelItemCount():
                self.viewer.setCurrentWidget(self.text)
                self.text.setPlainText('VM files are unavailable.\n\n' + error + '\n\nUse Refresh to reconnect.')
            return
        self.status.clear()
        apply(value)

    def _selection(self):
        item = self.files.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item is not None and not item.isHidden() else None

    def open_vm_apps(self):
        # Apps belong to the active Code workspace, even when browsing older files.
        from .vm_apps_dialog import VMAppsDialog
        if self.apps_dialog is None:
            self.apps_dialog = VMAppsDialog(self.parentWidget() or self)
        dialog = self.apps_dialog
        if dialog.isMinimized():
            dialog.setWindowState(dialog.windowState() & ~Qt.WindowState.WindowMinimized)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        dialog.refresh()
        return dialog

    def _import_files(self):
        from .prompt_files import PICKER_FILTER, stage_file
        from .reference_library import open_reference_asset
        if self.busy or self.client is None or not self.sessions.currentData():
            return
        paths, _ = QFileDialog.getOpenFileNames(self, 'Import into workspace', '', PICKER_FILTER)
        if not paths: return
        session = self.sessions.currentData()
        budget = getattr(self.parent(), 'attachment_storage', None)
        def work():
            imported = []
            for path in paths:
                record = stage_file(path, budget=budget)
                with open_reference_asset(record['id']) as (source, info):
                    from .asset_import import safe_asset_name
                    receipt = self.client.upload(session, source, name=safe_asset_name(info['name']),
                        size=info['bytes'], sha256=info['sha256'], request_id=str(uuid.uuid4()))
                imported.append(receipt)
            return imported
        def apply(receipts):
            self.areas.blockSignals(True)
            self.areas.setCurrentIndex(self.areas.findData('data'))
            self.areas.blockSignals(False)
            self.folder = receipts[-1]['path'].rpartition('/')[0]
            self._list()
        self._start('Importing selected files…', work, apply)

    def _buttons(self):
        item = self._selection()
        enabled = not self.busy
        self.sessions.setEnabled(enabled)
        self.areas.setEnabled(enabled)
        self.files.setEnabled(enabled)
        self.refresh_button.setEnabled(enabled)
        self.import_button.setEnabled(enabled and self.client is not None and self.sessions.currentData() is not None)
        self.back.setEnabled(enabled and bool(self.history))
        self.root.setEnabled(enabled and self.sessions.currentData() is not None)
        self.go.setEnabled(enabled and self.sessions.currentData() is not None)
        self.path.setEnabled(enabled and self.sessions.currentData() is not None)
        self.up.setEnabled(enabled and bool(self.folder))
        self.more.setEnabled(enabled and self.next_offset is not None)
        self.view.setEnabled(enabled and item is not None)
        self.save_copy.setEnabled(enabled and item is not None and not item['directory'])
        self.open_site.setEnabled(enabled and item is not None and not item['directory']
                                  and PurePosixPath(item['name']).suffix.lower() in {'.html', '.htm'})

    def refresh(self):
        if self.busy:
            return
        selected = self.sessions.currentData()
        folder = self.folder
        self.connection.setText('Connecting · ' + self.backend_label)
        def fetch():
            client = self.client or VMFileClient()
            return client, client.sessions()
        def apply(result):
            self.client, rows = result
            self.sessions.blockSignals(True)
            try:
                self.sessions.clear()
                for row in rows:
                    stamp = row['last_used']
                    date = datetime.fromtimestamp(stamp).strftime('%b %d %H:%M') if stamp is not None else ''
                    title = 'Agent workspace' if row['id'] == self.client.default_workspace else 'Earlier workspace'
                    self.sessions.addItem(f"{title} · {row['id'][:8]}" + (f' · {date}' if date else ''), row['id'])
                    self.sessions.setItemData(self.sessions.count() - 1, row['id'], Qt.ItemDataRole.ToolTipRole)
                index = self.sessions.findData(selected or self.client.default_workspace)
                self.sessions.setCurrentIndex(max(index, 0))
            finally:
                self.sessions.blockSignals(False)
            if not rows:
                self.files.clear()
                self.next_offset = None
                self.total_entries = None
                self.loaded_location = None
                self.connection.setText('Connected · ' + self.backend_label + ' · No saved workspaces')
                self.text.setPlainText('No saved VM workspaces. Files appear after your agent saves work in the VM.')
                self.viewer.setCurrentWidget(self.text)
                self.status.setText('No saved VM workspaces.')
                self._buttons()
                return
            self.connection.setText('Connected · ' + self.backend_label)
            self.folder = folder if selected == self.sessions.currentData() else ''
            self._list()
        self._start('Connecting to workspace…', fetch, apply)

    def _scope(self):
        return self.sessions.currentData(), self.areas.currentData()

    def _root(self):
        if self.busy:
            return
        self.folder = ''
        self._list()

    def _back(self):
        if self.busy or not self.history:
            return
        session, area, folder = self.history.pop()
        while self.sessions.findData(session) < 0 and self.history:
            session, area, folder = self.history.pop()
        if self.sessions.findData(session) < 0:
            self._buttons()
            return
        self.sessions.blockSignals(True)
        self.areas.blockSignals(True)
        self.sessions.setCurrentIndex(self.sessions.findData(session))
        self.areas.setCurrentIndex(self.areas.findData(area))
        self.sessions.blockSignals(False)
        self.areas.blockSignals(False)
        self.folder = folder
        self._list(remember=False)

    def _go(self):
        if self.busy or not self.sessions.currentData():
            return
        try:
            raw = self.path.text().strip().replace('\\', '/')
            area, separator, path = raw.lstrip('/').partition('/')
            if not raw.startswith('/') or area not in ('work', 'data'):
                raise ValueError('Use a path beginning with /data or /work.')
            path = workspace_path(path.rstrip('/'), allow_empty=True)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.areas.blockSignals(True)
        self.areas.setCurrentIndex(self.areas.findData(area))
        self.areas.blockSignals(False)
        self.folder = path
        self._list()

    def _up(self):
        self.folder = self.folder.rpartition('/')[0]
        self._list()

    def _more(self):
        if self.next_offset is not None:
            self._list(self.next_offset)

    def _list(self, offset=0, *, remember=True):
        session, area = self._scope()
        folder = self.folder
        location = (session, area, folder)
        if remember and self.location is not None and self.location != location:
            self.history.append(self.location)
        self.location = location
        self.path.setText('/' + area + ('/' + folder if folder else ''))
        self.connection.setText(f'{self.backend_label} · Workspace {session or "none"} · /{area}')
        selected = self._selection() if self.loaded_location == location else None
        if not offset:
            self.next_offset = None
            self.total_entries = None
            if self.loaded_location != location:
                self.files.clear()
                self.filter.clear()
                self.text.setPlainText('Reading folder…')
            self.viewer.setCurrentWidget(self.text)
        if not session:
            self._buttons()
            return
        def apply(result):
            self.next_offset = result['next_offset']
            self.total_entries = result.get('total_entries')
            self.files.blockSignals(True)
            self.files.setSortingEnabled(False)
            if not offset:
                self.files.clear()
            selection = None
            for entry in result['entries']:
                modified = entry.get('modified', entry.get('mtime'))
                try:
                    stamp = float(modified) if modified is not None else 0
                    date = datetime.fromtimestamp(stamp).strftime('%Y-%m-%d %H:%M') if stamp else '—'
                except (TypeError, ValueError, OSError, OverflowError):
                    stamp, date = 0, '—'
                kind = 'Folder' if entry['directory'] else (PurePosixPath(entry['name']).suffix.lstrip('.').upper() or 'File')
                item = _FileItem([entry['name'] + ('/' if entry['directory'] else ''),
                                  '' if entry['directory'] else _size_label(entry['bytes']), kind, date])
                icon = QStyle.StandardPixmap.SP_DirIcon if entry['directory'] else QStyle.StandardPixmap.SP_FileIcon
                item.setIcon(0, self.style().standardIcon(icon))
                item.setData(0, Qt.ItemDataRole.UserRole, entry)
                item.setData(1, Qt.ItemDataRole.UserRole, entry['bytes'])
                item.setData(3, Qt.ItemDataRole.UserRole, stamp)
                item.setToolTip(0, '/' + area + '/' + self._file_path(entry))
                item.setToolTip(1, f"{entry['bytes']:,} bytes" if not entry['directory'] else 'Folder')
                item.setToolTip(3, 'Modification time unavailable' if not stamp else date)
                self.files.addTopLevelItem(item)
                if selected and selected['name'] == entry['name']:
                    selection = item
            self.files.setSortingEnabled(True)
            if selection is not None:
                self.files.setCurrentItem(selection)
            self.files.blockSignals(False)
            self.loaded_location = location
            self.connection.setText(f'Connected · {self.backend_label} · Workspace {session} · /{area}')
            self._filter()
            if not self.files.topLevelItemCount():
                other = '/work' if area == 'data' else '/data'
                self.text.setPlainText(f'This folder is empty.\n\nTry {other} or choose another workspace above.\n'
                                       '/data contains saved output; /work contains source files.')
            elif not selection:
                self.text.setPlainText('Select a file to preview it.\nDouble-click a folder to open it.')
            self._buttons()
        self._start('Reading folder…', lambda: self.client.entries(session, area, folder, offset), apply)

    def _filter(self):
        needle = self.filter.text().strip().casefold()
        visible = 0
        for index in range(self.files.topLevelItemCount()):
            item = self.files.topLevelItem(index)
            match = needle in item.text(0).casefold()
            item.setHidden(not match)
            visible += match
        if self.files.currentItem() is not None and self.files.currentItem().isHidden():
            self.files.setCurrentItem(None)
        count = self.files.topLevelItemCount()
        if not self.busy:
            summary = f'{visible} of {count} entries' if needle else f'{count} entries'
            if self.total_entries is not None and self.total_entries > count:
                summary += f' · {self.total_entries} total'
            self.status.setText(summary + (' · More files available' if self.next_offset is not None else ''))
        self._buttons()

    def _selected(self):
        self._buttons()
        self.preview_timer.stop()
        entry = self._selection()
        if entry and not self.busy:
            if entry['directory']:
                self.viewer.setCurrentWidget(self.text)
                self.text.setPlainText('/' + self._scope()[1] + '/' + self._file_path(entry) + '\n\nDouble-click to open this folder.')
            else:
                self.preview_timer.start()

    def _file_path(self, item):
        return f"{self.folder}/{item['name']}" if self.folder else item['name']

    def _open(self, item, *, navigate=True):
        if item is None or self.busy:
            return
        entry = item.data(0, Qt.ItemDataRole.UserRole)
        path = self._file_path(entry)
        if entry['directory']:
            if not navigate:
                return
            self.folder = path
            self._list()
            return
        session, area = self._scope()
        suffix = PurePosixPath(path).suffix.lower()
        image_file = suffix in {'.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp'}
        def apply(result):
            size, body = result
            if image_file and size == len(body):
                pixmap = QPixmap()
                if pixmap.loadFromData(body):
                    self.image.setPixmap(pixmap)
                    self.image.resize(pixmap.size())
                    self.viewer.setCurrentIndex(1)
                    self.status.setText(f'{path} · {_size_label(size)}')
                    return
            self.viewer.setCurrentWidget(self.text)
            try:
                if b'\x00' in body:
                    raise ValueError()
                self.text.setPlainText(body.decode('utf-8-sig'))
            except (ValueError, UnicodeError):
                self.text.setPlainText('Use Save copy to open this file in another app.')
            self.status.setText(f"Showing the first {len(body):,} of {size:,} bytes." if size > len(body) else path)
        if image_file:
            read = lambda: self.client.read(session, area, path, 16 * 1024**2)
        else:
            read = lambda: self.client.read(session, area, path)
        self._start('Reading file…', read, apply)

    def _save_copy(self):
        entry = self._selection()
        if not entry:
            return
        session, area = self._scope()
        path = self._file_path(entry)
        name = re.sub(r'[<>:"|?*]', '_', entry['name'])
        selected, _ = QFileDialog.getSaveFileName(self, 'Save VM file', name)
        if not selected:
            return
        destination = Path(selected)
        def save():
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                    temporary = Path(output.name)
                    size = self.client.copy(session, area, path, output)
                    if output.tell() != size:
                        raise OSError('File transfer was incomplete.')
                os.replace(temporary, destination)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        self._start('Saving copy…', save, lambda _: self.status.setText(f'Saved {destination}'))

    def _open_site(self):
        entry = self._selection()
        if not entry:
            return
        self._show_site(*self._scope(), self._file_path(entry))

    def open_named_site(self, key):
        """Open a generated site without connecting or changing the VM browser."""
        if key not in SITES:
            raise ValueError('Unknown project website.')
        title = 'Progress' if key == 'status' else 'Profile'
        def prepare():
            return _managed_site_url(key)
        def opened(url):
            if self._previews_stopped:
                return
            try:
                if not QDesktopServices.openUrl(QUrl(url)):
                    raise OSError('The default browser could not open the local site.')
                text = title + ' opened locally · nothing published online.'
            except Exception as exc:
                text = 'Unable to open site: ' + str(exc)
            self.status.setText(text)
            self.site_status.emit(text, False)
        self._start('Opening ' + title.lower() + '…', prepare, opened, announce_site=True)

    def _site_url(self, client, session, area, entry):
        """Prepare a reusable preview off-thread, preserving shutdown ownership."""
        key = (session, area, entry)
        with self._preview_lock:
            if self._previews_stopped:
                raise RuntimeError('Site previews are shutting down.')
            if key in self.site_previews:
                return self.site_previews[key][1]
        preview = site_preview(client, session, area, entry)
        url = preview.__enter__()
        with self._preview_lock:
            stopped = self._previews_stopped
            prior = self.site_previews.get(key)
            if not stopped and prior is None:
                self.site_previews[key] = (preview, url)
                return url
        preview.__exit__(None, None, None)
        if stopped:
            raise RuntimeError('Site previews are shutting down.')
        return prior[1]

    def _show_site(self, session, area, entry):
        try:
            url = self._site_url(self.client, session, area, entry)
        except (OSError, ValueError, RuntimeError) as exc:
            self.status.setText(str(exc))
            return
        QDesktopServices.openUrl(QUrl(url))
        self.status.setText('Static preview opened on this PC.')

    def stop_preview(self):
        with self._preview_lock:
            self._previews_stopped = True
            previews = list(self.site_previews.values())
            self.site_previews.clear()
        for preview, _ in previews:
            preview.__exit__(None, None, None)
        if self.preview is not None:
            self.preview.__exit__(None, None, None)
            self.preview = None
