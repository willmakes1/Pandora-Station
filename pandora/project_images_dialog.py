"""Non-modal gallery for the image generator and sandbox project output."""
from datetime import datetime
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import tempfile
import threading

from PyQt6.QtCore import QByteArray, QBuffer, QIODevice, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QImageReader, QPixmap
from PyQt6.QtWidgets import (QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel,
                            QLineEdit, QPushButton, QSplitter, QTreeWidget,
                            QTreeWidgetItem, QVBoxLayout)

from .config import DATA
from .project_images import image_key, local_image_path, local_images, read_preview, workspace_images, design_images
from .vm_file_client import VMFileClient


def decode_preview(body):
    # QImage can be decoded off the GUI thread; QPixmap is created only in the GUI.
    buffer = QBuffer()
    buffer.setData(QByteArray(body))
    buffer.open(QIODevice.OpenModeFlag.ReadOnly)
    reader = QImageReader(buffer)
    reader.setDecideFormatFromContent(True)
    reader.setAutoTransform(True)
    size = reader.size()
    if size.isValid() and (size.width() > 2048 or size.height() > 2048):
        reader.setScaledSize(size.scaled(QSize(2048, 2048), Qt.AspectRatioMode.KeepAspectRatio))
    result = reader.read()
    if result.isNull():
        raise ValueError('Cannot preview this image: ' + reader.errorString())
    return result


class ProjectImagesDialog(QDialog):
    result = pyqtSignal(str, object, object, str)

    def __init__(self, parent=None, *, root=None):
        super().__init__(parent)
        from .gui import STYLE, _FullscreenImageCanvas
        self.setWindowTitle('Pandora · Image library')
        self.setStyleSheet(STYLE + '''
            QTreeWidget { background: #111722; alternate-background-color: #192131;
                          color: #DFE6F2; border: 1px solid #313C51;
                          selection-background-color: #344D70; selection-color: #FFFFFF; }
            QTreeWidget::item { padding: 6px; }
            QTreeWidget::item:selected { background: #344D70; color: #FFFFFF; }
            QHeaderView::section { background: #202A3B; color: #CFDBED;
                                  border: none; padding: 8px; }
        ''')
        self.resize(1120, 720)
        self.root = Path(root) if root is not None else DATA / 'generated_images'
        from .design_history import DesignHistory
        self.designs = DesignHistory(self.root.parent / 'design_history')
        self.design_editable = parent is not None  # Standalone library is read-only across processes.
        self.client = None
        self.busy = False
        self.preview_busy = False
        self.saving = False
        self.cancelled = threading.Event()
        self.scan_id = 0
        self.preview_id = 0
        self.fullscreen = None
        layout = QVBoxLayout(self)
        controls = QHBoxLayout()
        self.sources = QComboBox()
        self.sources.setAccessibleName('Image source')
        self.sources.addItem('Harley’s projects + generated images', 'current')
        self.sources.addItem('Image generator only', 'generated')
        self.sources.setToolTip('Browse saved images without loading a model. Earlier workspaces are listed separately.')
        controls.addWidget(self.sources, 1)
        self.filter = QLineEdit()
        self.filter.setPlaceholderText('Find image or folder…')
        self.filter.setToolTip('Filter the loaded list by image name or location. This does not search image contents or run a model.')
        controls.addWidget(self.filter, 1)
        self.refresh_button = QPushButton('Refresh')
        self.refresh_button.setToolTip('Rescan image filenames. Only the selected image is transferred and decoded.')
        controls.addWidget(self.refresh_button)
        layout.addLayout(controls)
        splitter = QSplitter()
        self.files = QTreeWidget()
        self.files.setAlternatingRowColors(True)
        self.files.setHeaderLabels(['Image', 'Location', 'Modified'])
        self.files.setColumnWidth(0, 220)
        self.files.setColumnWidth(1, 200)
        self.files.setSortingEnabled(True)
        self.files.setToolTip('Select an image to preview it; double-click to open it fullscreen. The location column identifies its source.')
        splitter.addWidget(self.files)
        right = QVBoxLayout()
        from PyQt6.QtWidgets import QWidget
        panel = QWidget()
        panel.setLayout(right)
        self.canvas = _FullscreenImageCanvas()
        right.addWidget(self.canvas, 1)
        self.reference_canvas = _FullscreenImageCanvas()
        self.reference_canvas.setToolTip('Active design reference. A concept is not evidence of built geometry.')
        right.addWidget(self.reference_canvas, 1)
        self.reference_canvas.hide()
        self.detail = QLabel('Select an image')
        self.detail.setTextFormat(Qt.TextFormat.PlainText)
        self.detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.detail.setWordWrap(True)
        right.addWidget(self.detail)
        actions = QHBoxLayout()
        self.open_button = QPushButton('Open fullscreen')
        self.open_button.setToolTip('Open the selected image in the fullscreen viewer.')
        self.open_button.setEnabled(False)
        self.save_button = QPushButton('Save copy…')
        self.save_button.setToolTip('Save a copy of the selected original image to a folder you choose, leaving the source unchanged.')
        self.save_button.setEnabled(False)
        self.active_button = QPushButton('Use as reference')
        self.active_button.setToolTip('Use this image for future image generation; comparison targets stay unchanged.')
        self.remove_design_button = QPushButton('Remove from project')
        self.remove_design_button.setToolTip('Delete this project snapshot. Original generated and workspace files remain.')
        self.active_button.hide(); self.remove_design_button.hide()
        actions.addWidget(self.active_button); actions.addWidget(self.remove_design_button)
        actions.addStretch()
        actions.addWidget(self.open_button)
        actions.addWidget(self.save_button)
        right.addLayout(actions)
        splitter.addWidget(panel)
        splitter.setSizes([450, 650])
        layout.addWidget(splitter, 1)
        self.status = QLabel('')
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(180)
        self.preview_timer.timeout.connect(self._load_preview)
        self.result.connect(self._done)
        self.refresh_button.clicked.connect(self.refresh)
        self.sources.currentIndexChanged.connect(self.refresh)
        self.filter.textChanged.connect(self._filter)
        self.files.itemSelectionChanged.connect(self._selected)
        self.files.itemDoubleClicked.connect(lambda *_: self._open_fullscreen())
        self.open_button.clicked.connect(self._open_fullscreen)
        self.save_button.clicked.connect(self._save_copy)
        self.active_button.clicked.connect(lambda: self._edit_design(False))
        self.remove_design_button.clicked.connect(lambda: self._edit_design(True))
        for widget in self.findChildren(QWidget):
            if widget.toolTip():
                widget.setToolTipDuration(15000)

    def _background(self, kind, token, function):
        def work():
            try:
                value, error = function(), ''
            except Exception as exc:
                value, error = None, str(exc)
            try:
                self.result.emit(kind, token, value, error)
            except RuntimeError:
                pass  # Application closed while a read-only request was finishing.
        threading.Thread(target=work, name='Pandora image library', daemon=True).start()

    def refresh(self):
        scope = self.sources.currentData()
        if self.busy and scope == getattr(self, 'scan_scope', None):
            return
        self.cancelled.set()
        self.cancelled = cancelled = threading.Event()
        self.scan_id += 1
        token = self.scan_id
        self.scan_scope = scope
        client = self.client
        root = self.root
        self.busy = True
        self.sources.setEnabled(False)
        self.refresh_button.setEnabled(False)
        self.status.setText('Finding saved images…')
        def scan():
            errors, sessions, rows = [], [], []
            projects = self.designs.list()
            connection = client
            if scope in ('current', 'generated'):
                rows.extend(local_images(root, cancelled))
            if scope == 'current' and not cancelled.is_set():
                # Local concepts and project choices do not need to wait for
                # a recursive sandbox inventory. The final scan merges rows.
                self.result.emit('scan_local', token, (list(rows), projects), '')
            if isinstance(scope,str) and scope.startswith('design:'):
                rows.extend(design_images(self.designs,scope.split(':',1)[1]))
            elif scope != 'generated':
                try:
                    connection = connection or VMFileClient()
                    sessions = connection.sessions()
                    session = connection.default_workspace if scope == 'current' else scope
                    if session:
                        rows.extend(workspace_images(connection, session, cancelled, errors))
                except Exception as exc:
                    errors.append('Workspace unavailable: ' + str(exc))
            return connection, sessions, rows, errors, projects
        self._background('scan', token, scan)

    def _done(self, kind, token, value, error):
        if kind == 'scan_local':
            if token != self.scan_id or self.cancelled.is_set():
                return
            rows, projects = value
            self._update_sources([], projects)
            self._show_rows(rows)
            self.sources.setEnabled(True)
            self.status.setText(f'{len(rows)} local images · finding workspace images…')
        elif kind == 'scan':
            if token != self.scan_id:
                return
            self.busy = False
            self.sources.setEnabled(True)
            self.refresh_button.setEnabled(True)
            if error:
                self.status.setText('Could not list images: ' + error)
                return
            self.client, sessions, rows, errors = value[:4]
            projects = value[4] if len(value)>4 else []
            self._update_sources(sessions, projects)
            self._show_rows(rows)
            count = len(errors)
            self.status.setText(f'{len(rows)} images' + (f' · {count} folders unavailable (see tooltip)' if errors else '')
                                + (' · No saved images here; try an earlier workspace.' if not rows and not errors else ''))
            self.status.setToolTip('\n'.join(errors))
        elif kind == 'preview':
            self.preview_busy = False
            if token != self.preview_id:
                if self._selection() is not None and not self.cancelled.is_set():
                    self.preview_timer.start()
                return
            if error:
                self.detail.setText(error)
                return
            row, decoded, *reference = value
            self.canvas.source = QPixmap.fromImage(decoded)
            self.canvas.update()
            self.reference_canvas.source = QPixmap()
            self.reference_canvas.hide()
            self.open_button.setEnabled(True)
            self.detail.setText(self._location(row) + f"\n{row['bytes']:,} bytes")
            if row['source']=='Design':
                self.detail.setText(self.detail.text()+'\n'+row['kind'].title()+' · '+row['notes']+
                    ('\n'+row['reviews'][-1].get('summary','') if row['reviews'] else ''))
                if row.get('reference_note'):
                    self.detail.setText(self.detail.text()+'\n'+row['reference_note'])
                self.reference_canvas.setToolTip(
                    row.get('reference_label', 'Active design reference')
                    + '. A concept is not evidence of built geometry.')
                if reference and reference[0] is not None:
                    self.reference_canvas.source = QPixmap.fromImage(reference[0])
                    self.reference_canvas.update(); self.reference_canvas.show()
        elif kind == 'save':
            self.saving = False
            self.save_button.setEnabled(self._selection() is not None)
            self.status.setText('Could not save image: ' + error if error else 'Saved ' + str(value))
        elif kind == 'design_edit':
            self.active_button.setEnabled(True); self.remove_design_button.setEnabled(True)
            if error: self.status.setText(error)
            else: self.refresh()

    def _update_sources(self, sessions, projects):
        if not sessions and not projects:
            return
        scope = self.sources.currentData()
        self.sources.blockSignals(True)
        while self.sources.count() > 2:
            self.sources.removeItem(2)
        for project in projects:
            self.sources.addItem('Design · '+project['title'], 'design:'+project['id'])
        for session in sessions:
            stamp = session.get('last_used')
            date = datetime.fromtimestamp(stamp).strftime('%b %d %H:%M') if stamp else ''
            title = 'Harley’s workspace' if self.client and session['id'] == self.client.default_workspace else 'Earlier workspace'
            self.sources.addItem(f"{title} · {session['id'][:8]} · {date}", session['id'])
        self.sources.setCurrentIndex(max(0, self.sources.findData(scope)))
        self.sources.blockSignals(False)

    @staticmethod
    def _location(row):
        if row['source']=='Design': return row['project']+' / '+row['label']
        return ('Generated / ' if row['source'] == 'Generated' else '/' + row['area'] + '/') + row['path']

    def _selection(self):
        item = self.files.currentItem()
        return item.data(0, Qt.ItemDataRole.UserRole) if item is not None and not item.isHidden() else None

    def _show_rows(self, rows):
        selected = self._selection()
        self.files.blockSignals(True)
        self.files.setSortingEnabled(False)
        self.files.clear()
        keep = None
        # No artificial 50-image cutoff. File discovery contains metadata only.
        design = bool(rows and rows[0]['source']=='Design')
        self.files.setHeaderLabels(['Image','Role' if design else 'Location','Order' if design else 'Modified'])
        for row in sorted(rows, key=lambda r: r.get('position',0) if design else (-(r.get('modified') or 0),r['path'])):
            date = datetime.fromtimestamp(row['modified']).strftime('%Y-%m-%d %H:%M:%S') if row.get('modified') else ''
            item = QTreeWidgetItem([PurePosixPath(row['path']).name, self._location(row), date])
            if design:
                item.setText(0,('★ ' if row['active'] else '')+row['label'])
                item.setText(1,row['kind'].title()+(' · Active reference' if row['active'] else ''))
                item.setText(2,f"{row['position']+1:06d}")
            item.setData(0, Qt.ItemDataRole.UserRole, row)
            item.setToolTip(1, self._location(row) + ('\nWorkspace: ' + row['session'] if row['session'] else ''))
            self.files.addTopLevelItem(item)
            if selected and image_key(row) == image_key(selected):
                keep = item
        self.files.setSortingEnabled(True)
        self.files.sortItems(2, Qt.SortOrder.AscendingOrder if design else Qt.SortOrder.DescendingOrder)
        if keep is not None:
            self.files.setCurrentItem(keep)
        self.files.blockSignals(False)
        self._filter()
        self._selected()

    def _filter(self):
        needle = self.filter.text().casefold().strip()
        for index in range(self.files.topLevelItemCount()):
            item = self.files.topLevelItem(index)
            item.setHidden(needle not in (item.text(0)+' '+item.text(1)).casefold())
        if self.files.currentItem() is not None and self.files.currentItem().isHidden():
            self.files.setCurrentItem(None)
            self._selected()

    def _selected(self):
        self.preview_id += 1
        self.preview_timer.stop()
        self.canvas.source = QPixmap()
        self.canvas.update()
        self.reference_canvas.source = QPixmap(); self.reference_canvas.hide()
        self.open_button.setEnabled(False)
        row = self._selection()
        design = row is not None and row['source']=='Design'
        self.active_button.setVisible(design); self.remove_design_button.setVisible(design)
        self.save_button.setEnabled(row is not None and not self.saving)
        self.detail.setText(self._location(row) if row else 'Select an image')
        if row is not None:
            self.preview_timer.start()

    def _load_preview(self):
        row = self._selection()
        if row is None or self.preview_busy or self.cancelled.is_set():
            return
        self.preview_busy = True
        token, client, root = self.preview_id, self.client, self.root
        self.detail.setText('Loading ' + self._location(row))
        def preview():
            selected = self._design_preview_row(row)
            decoded = decode_preview(read_preview(client,root,selected))
            reference = None
            if selected.get('reference_path') and selected['reference_path'] != selected['path']:
                reference = decode_preview(read_preview(client,root,dict(selected,path=selected['reference_path'],bytes=selected['reference_bytes'])))
            return selected,decoded,reference
        self._background('preview', token, preview)

    def _design_preview_row(self, row):
        """A named render compares with its objective view, not ideation state."""
        if row['source'] != 'Design' or row['kind'] != 'render':
            return row
        from .design_quality import target_for_view
        board = self.designs.read(row['project'])
        image = self.designs.entry(board, row['image_id'])
        view = image.get('view')
        if not view:
            return row  # Preserve the existing untagged image-library behavior.
        reference = target_for_view(board, view)
        distinct = reference is not None and reference['id'] != image['id']
        note = ('' if distinct else view.title() + (' reference is this image; choose another.'
                if reference else ' reference not set.'))
        return dict(row, view=view, reference_note=note, reference_label=view.title()+' objective reference',
                    reference_path=row['project']+'/'+reference['file'] if distinct else None,
                    reference_bytes=reference['bytes'] if distinct else None,
                    reference_generated_id=(reference.get('source') or {}).get('id')
                        if distinct and reference.get('source', {}).get('kind') == 'generated' else None)

    def _edit_design(self, remove):
        if not self.design_editable:
            self.status.setText('Open the image library inside Pandora to edit this project.')
            return
        row = self._selection()
        if not row or row['source']!='Design': return
        self.active_button.setEnabled(False); self.remove_design_button.setEnabled(False)
        def edit():
            if remove: return self.designs.remove(row['project'],row['image_id'])
            return self.designs.update(dict(project=row['project'],image_id=row['image_id'],active=True))
        self._background('design_edit',None,edit)

    def _open_fullscreen(self):
        if not self.open_button.isEnabled():
            return
        from .gui import GeneratedImageViewer
        if self.fullscreen is None:
            self.fullscreen = GeneratedImageViewer()
            self.destroyed.connect(self.fullscreen.deleteLater)
        self.fullscreen.canvas.source = self.canvas.source
        self.fullscreen.canvas.update()
        self.fullscreen.showFullScreen()
        self.fullscreen.raise_()

    def _save_copy(self):
        row = self._selection()
        if row is None or self.saving:
            return
        name = re.sub(r'[<>:"|?*]', '_', PurePosixPath(row['path']).name)
        destination, _ = QFileDialog.getSaveFileName(self, 'Save image copy', name)
        if not destination:
            return
        destination, client, root = Path(destination), self.client, self.root
        self.saving = True
        self.save_button.setEnabled(False)
        self.status.setText('Saving copy…')
        def save():
            temporary = None
            try:
                with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as output:
                    temporary = Path(output.name)
                    if row['source'] in {'Generated','Design'}:
                        image_root = root.parent/'design_history' if row['source']=='Design' else root
                        with local_image_path(image_root, row).open('rb') as source:
                            shutil.copyfileobj(source, output)
                    else:
                        size = client.copy(row['session'], row['area'], row['path'], output)
                        if output.tell() != size:
                            raise OSError('File transfer was incomplete')
                os.replace(temporary, destination)
                return destination
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        self._background('save', None, save)

    def forget_generated(self, identifier=None):
        """Evict deleted output from this gallery and any in-flight preview."""
        self.cancelled.set()
        self.scan_id += 1
        self.busy = False
        self.sources.setEnabled(True)
        self.refresh_button.setEnabled(True)
        if self.fullscreen is not None:
            self.fullscreen.close()
            self.fullscreen.canvas.source = QPixmap()
        rows = []
        for index in range(self.files.topLevelItemCount()):
            row = self.files.topLevelItem(index).data(0, Qt.ItemDataRole.UserRole)
            if row['source']=='Design':
                if not identifier or row.get('generated_id')==identifier:
                    continue
                if row.get('reference_generated_id')==identifier:
                    row = dict(row,reference_path=None,reference_bytes=None)
            if row['source'] != 'Generated' or (identifier and PurePosixPath(row['path']).stem != identifier):
                rows.append(row)
        self._show_rows(rows)
        self.status.setText(f'{len(rows)} images · Refresh to rescan')

    def closeEvent(self, event):
        self.cancelled.set()
        self.scan_id += 1
        self.preview_id += 1
        self.preview_timer.stop()
        self.busy = False
        self.sources.setEnabled(True)
        self.refresh_button.setEnabled(True)
        if self.fullscreen is not None:
            self.fullscreen.close()
        super().closeEvent(event)


if __name__ == '__main__':
    # The read-only library can also run alongside an older, still-active app.
    from PyQt6.QtWidgets import QApplication
    application = QApplication([])
    application.setApplicationName('Pandora Image Library')
    library = ProjectImagesDialog()
    library.show()
    QTimer.singleShot(0, library.refresh)
    raise SystemExit(application.exec())
