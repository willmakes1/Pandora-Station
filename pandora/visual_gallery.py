"""The Visual Monitor's project and build timeline. GUI thread only."""
from datetime import datetime
from pathlib import PurePosixPath

from PyQt6.QtCore import Qt, QSize, QTimer, QRectF, QPointF, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (QAbstractItemView, QComboBox, QFileDialog, QHBoxLayout,
    QLabel, QListView, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QVBoxLayout, QWidget)


def button(text, tip, slot=None):
    b = QPushButton(text)
    b.setToolTip(tip)
    b.setAutoDefault(False)
    if slot is not None:
        b.clicked.connect(slot)
    return b


def label(text=''):
    w = QLabel(text)
    w.setTextFormat(Qt.TextFormat.PlainText)
    return w


def _group(item):
    return (item.get('session_id', ''), item.get('project_path', '') or
            ('Generated images' if item.get('source') == 'generated' else '/work'))


def _time(item):
    return datetime.fromtimestamp(item['time']).strftime('%b %d · %H:%M:%S')


class Picture(QWidget):
    """Keep the full cached image for export and resize without changing aspect ratio."""
    def __init__(self):
        super().__init__()
        self.pixmap = QPixmap()
        self.trace = None
        self.setMinimumSize(1, 80)
        self.setObjectName('visualSurface')

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), Qt.GlobalColor.black)
        if not self.pixmap.isNull():
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            target = self.pixmap.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            rect = self.rect()
            rect.setSize(target)
            rect.moveCenter(self.rect().center())
            painter.drawPixmap(rect, self.pixmap)
            if self.trace and rect.width() and rect.height():
                self._overlay(painter, rect)

    def _overlay(self, painter, rect):
        """Paint in preview coordinates only. Save PNG always uses the original pixels."""
        painter.setClipRect(rect)
        painter.translate(rect.topLeft())
        sx, sy = rect.width() / self.pixmap.width(), rect.height() / self.pixmap.height()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = QPen(QColor(5, 16, 28, 180), 3.5)
        accent = QPen(QColor('#51ead2'), 1.5)
        for x, y, width, height in self.trace.get('boxes', ()):
            box = QRectF(x * sx, y * sy, width * sx, height * sy)
            painter.setPen(outline)
            painter.drawRect(box)
            painter.setPen(accent)
            painter.drawRect(box)
        if 'point' in self.trace:
            x, y = self.trace['point']
            point = QPointF(x * sx, y * sy)
            painter.setPen(QPen(QColor('#ffbf63'), 2))
            painter.setBrush(QColor(255, 191, 99, 72))
            painter.drawEllipse(point, 8, 8)
        if self.trace.get('input'):
            metrics = painter.fontMetrics()
            text = self.trace['input']
            badge = QRectF(8, 8, metrics.horizontalAdvance(text) + 20, metrics.height() + 8)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(7, 15, 26, 220))
            painter.drawRoundedRect(badge, 5, 5)
            painter.setPen(QColor('#ffcf8a'))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, text)

    def load(self, pixmap):
        self.pixmap = pixmap
        self.update()


class Gallery(QWidget):
    request = pyqtSignal(str, object)
    source = pyqtSignal(dict)
    browsing = pyqtSignal()
    selected = pyqtSignal(dict)

    def __init__(self):
        super().__init__()
        self.items, self.filtered, self.current, self.pinned = [], [], {}, {}
        self.follow = True
        box = QVBoxLayout(self)
        box.setContentsMargins(0, 0, 0, 0)
        top = QHBoxLayout()
        box.addLayout(top)
        self.project, self.run = QComboBox(), QComboBox()
        for picker, tip in ((self.project, 'Filter by workspace folder'), (self.run, 'Jump to a specific run')):
            picker.setMinimumContentsLength(8)
            picker.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            picker.setToolTip(tip)
            top.addWidget(picker, 1)
        self.project.activated.connect(self._project_changed)
        self.run.activated.connect(self._filter_changed)
        self.open_source = button('Code', 'Open the current project files. Earlier previews are snapshots.', self._code)
        self.save = button('Save PNG', 'Save the original preview without overlays at its cached resolution.', self._save)
        self.clear = button('Clear', 'Remove all cached visuals for this agent. Project files stay in place.', self._clear)
        for b in (self.open_source, self.save, self.clear):
            top.addWidget(b)
        self.empty = label('No previews yet\n\nRun a graphical project or generate a render to start a timeline.')
        self.empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty.setWordWrap(True)
        self.empty.setObjectName('monitorEmpty')
        box.addWidget(self.empty, 1)
        self.deck = QWidget()
        frames = QHBoxLayout(self.deck)
        frames.setContentsMargins(0, 0, 0, 0)
        box.addWidget(self.deck, 1)
        self.left, self.right = Picture(), Picture()
        self.before, self.after = label(), label()
        self.before_box = QWidget()
        for frame, caption, parent in ((self.left, self.before, self.before_box), (self.right, self.after, QWidget())):
            col = QVBoxLayout(parent)
            col.setContentsMargins(0, 0, 0, 0)
            col.addWidget(frame, 1)
            caption.setMinimumWidth(1)
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            col.addWidget(caption)
            frames.addWidget(parent, 1)
        controls = QHBoxLayout()
        box.addLayout(controls)
        self.prev = button('‹', 'Previous image', lambda: self.move(-1))
        self.play = button('Play', 'Replay this timeline in order.', self._toggle_play)
        self.next = button('›', 'Next image', lambda: self.move(1))
        self.compare = button('Compare', 'Pin a frame on the left, then browse on the right.', self._compare)
        self.compare.setCheckable(True)
        self.overlay = button('Overlay', 'Show controller detections and input markers on saved test frames. '
                              'Detections are estimates. Original images stay unchanged.')
        self.overlay.setCheckable(True)
        self.overlay.toggled.connect(self._sync_overlay)
        self.count = label()
        self.latest = button('Latest', 'Go to the most recent image and follow new captures.', self._latest)
        for w in (self.prev, self.play, self.next, self.count):
            controls.addWidget(w)
        controls.addStretch()
        controls.addWidget(self.overlay)
        controls.addWidget(self.compare)
        controls.addWidget(self.latest)
        self.strip = QListWidget()
        self.strip.setObjectName('monitorFilm')
        self.strip.setViewMode(QListView.ViewMode.IconMode)
        self.strip.setFlow(QListView.Flow.LeftToRight)
        self.strip.setMovement(QListView.Movement.Static)
        self.strip.setWrapping(False)
        self.strip.setIconSize(QSize(111, 63))
        self.strip.setGridSize(QSize(122, 88))
        self.strip.setFixedHeight(112)
        self.strip.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.currentRowChanged.connect(self._picked)
        box.addWidget(self.strip)
        self.timer = QTimer(self)
        self.timer.setInterval(1900)
        self.timer.timeout.connect(self._advance)
        self.set_items([])

    def set_items(self, items):
        self.items = items
        group = self.project.currentData()
        self.project.clear()
        self.project.addItem('All projects', None)
        for key in dict.fromkeys(_group(i) for i in reversed(items)):
            self.project.addItem(key[1], key)
            if group == key:
                self.project.setCurrentIndex(self.project.count()-1)
        self._build_runs(self.run.currentData())
        self._populate(self.current.get('id') if not self.follow else None)

    def _build_runs(self, selection=None):
        self.run.clear()
        self.run.addItem('All runs', None)
        seen = set()
        group = self.project.currentData()
        for i in reversed(self.items):
            rid = i.get('run_id')
            if not rid or rid in seen or group and _group(i) != group:
                continue
            seen.add(rid)
            self.run.addItem(_time(i) + ' · ' + rid[:6], rid)
            if rid == selection:
                self.run.setCurrentIndex(self.run.count()-1)
        self.run.setVisible(bool(seen))

    def _project_changed(self):
        self._build_runs()
        self._filter_changed()

    def _filter_changed(self):
        self.browsing.emit()
        self.stop()
        self.follow = False
        self._unpin()
        self._populate()

    def _populate(self, selected=None):
        group, rid = self.project.currentData(), self.run.currentData()
        self.filtered = [i for i in self.items if (not group or _group(i) == group)
                         and (not rid or rid == i.get('run_id'))]
        self.strip.blockSignals(True)
        self.strip.clear()
        pos = len(self.filtered)-1
        for index, item in enumerate(self.filtered):
            pix = QPixmap()
            pix.loadFromData(item['thumb'], 'PNG')
            w = QListWidgetItem(QIcon(pix), item.get('label', 'Test') if item.get('test_id')
                                else datetime.fromtimestamp(item['time']).strftime('%H:%M:%S'))
            w.setToolTip(self._caption(item))
            self.strip.addItem(w)
            if item['id'] == selected:
                pos = index
        self.strip.blockSignals(False)
        have = bool(self.filtered)
        self.deck.setVisible(have)
        self.empty.setVisible(not have)
        self.strip.setVisible(have)
        for w in (self.prev, self.play, self.next, self.compare):
            w.setEnabled(len(self.filtered) > 1)
        self.clear.setEnabled(bool(self.items))
        self.latest.setEnabled(have)
        if self.pinned.get('id') not in {i['id'] for i in self.filtered}:
            self._unpin()
        if not have:
            self.stop()
        self._select(pos)

    @staticmethod
    def _caption(item):
        parts = [item.get('label') or 'Preview', _time(item)]
        if item.get('revision'):
            parts.append('Build ' + item['revision'][:7])
        if item.get('reviewed'):
            parts.append('Reviewed')
        if item.get('end_state'):
            parts.append(item['end_state'].capitalize())
        return '  ·  '.join(parts)

    def _select(self, pos):
        self.strip.blockSignals(True)
        self.strip.setCurrentRow(pos)
        self.strip.blockSignals(False)
        self.current = self.filtered[pos] if 0 <= pos < len(self.filtered) else {}
        self.selected.emit(self.current)
        self.open_source.setEnabled(bool(self.current.get('source_path') or self.current.get('run_id')))
        self.save.setEnabled(False)
        self.right.load(QPixmap())
        self._sync_overlay()
        if not self.current:
            self.count.setText('')
            return
        self.count.setText(f'  {pos+1} / {len(self.filtered)}')
        self.strip.scrollToItem(self.strip.item(pos))
        self.after.setText(self._caption(self.current))
        self.after.setToolTip('\n'.join(filter(None, (self.current.get('project_path'),
            self.current.get('path'), self.current.get('revision'), self.current.get('test_id'),
            self.current.get('activity_id')))))
        self.request.emit('image', self.current['id'])

    def loaded(self, ident, image):
        if self.current.get('id') == ident:
            self.right.load(QPixmap.fromImage(image))
            self.save.setEnabled(not image.isNull())
        if self.pinned.get('id') == ident:
            self.left.load(QPixmap.fromImage(image))

    def _sync_overlay(self):
        on = self.overlay.isChecked()
        self.overlay.setVisible(bool(self.current.get('test_id') or self.pinned.get('test_id')))
        self.overlay.setEnabled(bool(self.current.get('trace') or self.pinned.get('trace')))
        for frame, row in ((self.left, self.pinned), (self.right, self.current)):
            selected = row.get('trace') if on else None
            if frame.trace is not selected:
                frame.trace = selected
                frame.update()

    def _picked(self, pos):
        if pos >= 0:
            self.browsing.emit()
            self.follow = False
            self.stop()
            self._select(pos)

    def move(self, delta):
        if self.filtered:
            self._picked((self.strip.currentRow() + delta) % len(self.filtered))

    def _latest(self):
        self.browsing.emit()
        self.stop()
        self.follow = True
        self._select(len(self.filtered)-1)

    def _toggle_play(self):
        self.browsing.emit()
        self.follow = False
        if self.timer.isActive():
            self.stop()
        elif self.filtered:
            if self.strip.currentRow() >= len(self.filtered)-1:
                self._select(0)
            self.timer.start()
            self.play.setText('Pause')

    def _advance(self):
        pos = self.strip.currentRow()+1
        if pos >= len(self.filtered):
            self.stop()
        else:
            self._select(pos)

    def stop(self):
        self.timer.stop()
        self.play.setText('Play')

    def _unpin(self):
        self.before_box.hide()
        self.left.load(QPixmap())
        self.pinned = {}
        self.compare.setChecked(False)
        self._sync_overlay()

    def _compare(self, enabled):
        self.browsing.emit()
        self.stop()
        self.follow = False
        if not enabled or len(self.filtered) < 2:
            self._unpin()
            return
        pos = self.strip.currentRow()
        self.pinned = self.filtered[max(0, pos-1)]
        self.left.load(QPixmap())
        self._sync_overlay()
        self.before.setText(self._caption(self.pinned))
        self.before_box.show()
        self.request.emit('image', self.pinned['id'])
        if pos == 0:
            self._select(1)

    def _code(self):
        self.browsing.emit()
        self.stop()
        self.source.emit(self.current)

    def _save(self):
        self.browsing.emit()
        self.stop()
        pixmap = self.right.pixmap
        name = PurePosixPath(self.current.get('path', 'preview')).stem[:70] or 'preview'
        path, _ = QFileDialog.getSaveFileName(self, 'Save preview', name+'.png', 'PNG image (*.png)')
        if path and not pixmap.save(path, 'PNG'):
            QMessageBox.warning(self, 'Preview', 'Could not save this image.')

    def _clear(self):
        self.browsing.emit()
        self.stop()
        if QMessageBox.question(self, 'Clear visual history?',
                'Remove all cached previews for this agent? Original project files will stay in place.',
                defaultButton=QMessageBox.StandardButton.No) == QMessageBox.StandardButton.Yes:
            self.request.emit('clear', None)
