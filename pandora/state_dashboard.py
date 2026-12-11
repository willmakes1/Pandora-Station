"""Live, bounded, in-memory character telemetry beside the local avatar."""
from collections import deque
import math
import time

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal, QSignalBlocker
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox,
    QScrollArea, QComboBox, QPushButton, QTabWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QAbstractItemView)

from .character_state import NUMERIC_FIELDS
from .state_graph import TraitGraph3D, TraitReading

COLORS = ('#E5A2CC', '#91B5FF', '#7ED9CB')
AXES = (('valence', 'Mood'), ('energy', 'Energy'), ('engagement', 'Engagement'),
        ('curiosity', 'Curiosity'), ('confidence', 'Confidence'), ('patience', 'Patience'))


def normalized(snapshot, key):
    value = snapshot.get(key)
    if type(value) not in (float, int) or not math.isfinite(value):
        return None
    return max(0., min(1., (value + 1.) / 2. if key == 'valence' else value))


class StatePlot(QWidget):
    def __init__(self, *, radar=False, parent=None):
        super().__init__(parent)
        self.radar = radar
        self.axes = AXES
        self.snapshot = {}
        self.history = deque(maxlen=240)
        self.setMinimumHeight(215 if radar else 108)
        self.setToolTip('Live presentation state, not factual certainty. Mood maps −1…+1 to 0…100%. '
                        'The chart retains at most 240 changed samples in RAM; viewing does not enable logging.')

    def set_snapshot(self, snapshot, timestamp=None):
        values = {key: snapshot.get(key) for key in set(NUMERIC_FIELDS) | {key for key, _ in self.axes}}
        if values != self.snapshot:
            self.snapshot = values
            self.history.append((time.monotonic() if timestamp is None else timestamp, values))
            self.update()

    def paintEvent(self, event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QColor('#344158'))
        if self.radar:
            cx, cy = self.width() / 2, self.height() / 2
            radius = max(20., min((self.width() / 2 - 54) / 1.32, (self.height() / 2 - 22) / 1.32))
            def point(index, scale):
                a = -math.pi / 2 + index * math.tau / len(self.axes)
                return QPointF(cx + math.cos(a) * radius * scale, cy + math.sin(a) * radius * scale)
            for level in (.25, .5, .75, 1.):
                path = QPainterPath(point(0, level))
                for i in range(1, len(self.axes)): path.lineTo(point(i, level))
                path.closeSubpath(); p.drawPath(path)
            for i, (_, name) in enumerate(self.axes):
                p.setPen(QColor('#344158')); p.drawLine(QPointF(cx, cy), point(i, 1.))
                end = point(i, 1.32)
                p.setPen(QColor('#AEBBD0'))
                p.drawText(QRectF(end.x()-48, end.y()-10, 96, 20), Qt.AlignmentFlag.AlignCenter, name)
            if all(normalized(self.snapshot, key) is not None for key, _ in self.axes):
                path = QPainterPath(point(0, normalized(self.snapshot, self.axes[0][0])))
                for i, (key, _) in enumerate(self.axes[1:], 1): path.lineTo(point(i, normalized(self.snapshot, key)))
                path.closeSubpath()
                p.fillPath(path, QColor(134, 157, 247, 55)); p.setPen(QPen(QColor('#A5B5FF'), 2.)); p.drawPath(path)
        else:
            area = QRectF(5, 9, self.width()-10, self.height()-25)
            for level in (0., .5, 1.):
                y = area.bottom() - area.height()*level
                p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            if self.history:
                first, last = self.history[0][0], self.history[-1][0]
                span = max(1., last-first)
                for key, color in zip(('valence', 'energy', 'engagement'), COLORS):
                    path = QPainterPath(); begun = False
                    for stamp, state in self.history:
                        value = normalized(state, key)
                        if value is None: begun = False; continue
                        point = QPointF(area.left()+(stamp-first)/span*area.width(), area.bottom()-value*area.height())
                        if begun: path.lineTo(point)
                        else: path.moveTo(point); begun = True
                    p.setPen(QPen(QColor(color), 1.7)); p.drawPath(path)
                    if begun:
                        p.setBrush(QColor(color)); p.drawEllipse(point, 2.2, 2.2)
                        p.setBrush(Qt.BrushStyle.NoBrush)
                p.setPen(QColor('#8290A8'))
                p.drawText(QRectF(5, self.height()-16, self.width()-10, 16), Qt.AlignmentFlag.AlignRight,
                           f'{max(0, round(last-first))}s · current visit')


class StateDashboard(QWidget):
    logging_toggled = pyqtSignal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumWidth(280)
        self.setObjectName('stateDashboard')
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet('QWidget#stateDashboard { background: #181D28; }')
        self._state = {}; self._persona = {}
        layout = QVBoxLayout(self); layout.setContentsMargins(12, 10, 12, 10); layout.setSpacing(6)
        heading = QHBoxLayout()
        self.mood = QLabel('Live state'); self.mood.setObjectName('section'); heading.addWidget(self.mood)
        self.summary = self._text('Waiting for state…'); heading.addWidget(self.summary, 1)
        layout.addLayout(heading)
        controls = QHBoxLayout()
        self.plot_kind = QComboBox()
        for title, key in (('All properties', 'all'), ('Live state', 'state'), ('Persona', 'persona')):
            self.plot_kind.addItem(title, key)
        self.plot_kind.setAccessibleName('Properties shown')
        self.plot_kind.setToolTip('Show every live state property and configured persona slider, or focus on one group. '
            'Persona sliders are configuration, not changing emotions; a custom initialization prompt can bypass them. '
            'Blue is live state; pink is persona. Viewing never changes either.')
        self.plot_kind.currentIndexChanged.connect(self._refresh_radar)
        controls.addWidget(self.plot_kind); controls.addStretch()
        self.graph_labels = QCheckBox('Labels'); self.graph_labels.setChecked(True)
        self.graph_labels.setToolTip('Show axis labels where they fit. Hover any point for its name and value; '
                                     'Values lists every property even when labels overlap in 3D.')
        controls.addWidget(self.graph_labels)
        self.reset_view = QPushButton('Reset view'); self.reset_view.setObjectName('quiet')
        self.reset_view.setProperty('headerAction', True)
        self.reset_view.setToolTip('Restore graph rotation and zoom. State and persona values are unchanged.')
        controls.addWidget(self.reset_view); layout.addLayout(controls)
        self.views = QTabWidget(); self.views.setDocumentMode(True)
        self.views.tabBar().setDrawBase(False)
        self.views.setMinimumHeight(0)
        layout.addWidget(self.views, 1)
        graph_page = QWidget(); graph_layout = QVBoxLayout(graph_page)
        graph_layout.setContentsMargins(0, 4, 0, 0); graph_layout.setSpacing(3)
        self.radar = TraitGraph3D(); graph_layout.addWidget(self.radar, 1)
        self.graph_hint = self._text('Drag to rotate · scroll to zoom · hover for values')
        self.graph_hint.setWordWrap(False)
        self.graph_hint.setToolTip(self.radar.toolTip())
        graph_layout.addWidget(self.graph_hint)
        self.radar.focused.connect(self.graph_hint.setText)
        self.graph_labels.toggled.connect(self.radar.set_labels_visible)
        self.reset_view.clicked.connect(self.radar.reset_view)
        self.views.addTab(graph_page, '3D traits')
        self.views.setTabToolTip(0, 'All selected properties, each on its own radial axis. Rotate to inspect either side.')
        values_page = QWidget(); values_layout = QVBoxLayout(values_page)
        values_layout.setContentsMargins(0, 4, 0, 0)
        self.values = self._text(''); values_layout.addWidget(self.values)
        self.value_table = QTableWidget(0, 3)
        self.value_table.setHorizontalHeaderLabels(['Property', 'Group', 'Value'])
        self.value_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in (1, 2):
            self.value_table.horizontalHeader().setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        self.value_table.verticalHeader().hide()
        self.value_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.value_table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.value_table.setAlternatingRowColors(True)
        self.value_table.setMinimumHeight(0)
        self.value_table.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.value_table.setToolTip('Exact read-only values. Mood (valence) is −1 to +1; other properties are percentages. '
            'The graph maps mood to 0–100%. Confidence is presentation style, not factual certainty. '
            'A dash means the value is unavailable, not zero.')
        values_layout.addWidget(self.value_table, 1)
        self.views.addTab(values_page, 'Values')
        self.views.setTabToolTip(1, 'Read exact values without perspective, overlap or color interpretation.')
        trends_page = QWidget(); trends_layout = QVBoxLayout(trends_page)
        self.timeline = StatePlot(); trends_layout.addWidget(self.timeline, 1)
        legend = QHBoxLayout()
        for name, color in zip(('Mood', 'Energy', 'Engagement'), COLORS):
            item = QLabel('● '+name); item.setStyleSheet('color:'+color+'; font-size:11px'); legend.addWidget(item)
        trends_layout.addLayout(legend)
        self.views.addTab(trends_page, 'Trends')
        self.views.setTabToolTip(2, 'Recent state changes: at most 240 changed snapshots in RAM. No disk recording is required.')
        self.reply = self._text(''); self.reply.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.reply.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.reply.setToolTip('Latest assistant response preview; the complete conversation remains on Prompt.')
        reply_scroll = QScrollArea(); reply_scroll.setWidgetResizable(True)
        reply_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        reply_scroll.setWidget(self.reply)
        self.views.addTab(reply_scroll, 'Reply')
        self.views.setTabToolTip(3, 'Latest reply preview. The full reply is in Prompt.')
        self.views.currentChanged.connect(self._view_changed)
        capture = QHBoxLayout()
        self.logging = QCheckBox('Record changes'); self.logging.setChecked(False)
        self.logging.setToolTip('Off at every launch. Checking saves a start snapshot, then records changes; unchecking saves an end snapshot. Live charts always work.')
        self.logging.toggled.connect(self.logging_toggled)
        capture.addWidget(self.logging)
        self.capture_status = self._text('Live only'); capture.addWidget(self.capture_status, 1)
        layout.addLayout(capture)
        self._refresh_radar()

    @staticmethod
    def _text(text):
        result = QLabel(text); result.setWordWrap(True); result.setTextFormat(Qt.TextFormat.PlainText)
        result.setObjectName('muted'); return result

    def set_snapshot(self, snapshot):
        self._state = dict(snapshot)
        self._refresh_radar(); self.timeline.set_snapshot(snapshot)
        mood = str(snapshot.get('mood', 'unknown')).capitalize()
        event = str(snapshot.get('last_event', 'idle')).replace('_', ' ')
        self.mood.setText(mood + (' · held' if snapshot.get('frozen') else ''))
        available = [(float(snapshot[k]), k) for k in ('engagement', 'curiosity', 'energy', 'patience')
                     if normalized(snapshot, k) is not None]
        strengths = ', '.join(k for _, k in sorted(available, reverse=True)[:2])
        self.summary.setText(event.capitalize())
        self.summary.setToolTip(event.capitalize() + (f' · strongest: {strengths}' if strengths else ''))

    def set_persona(self, values):
        self._persona = {key: value / 100. for key, value in values.items()
                         if type(value) in (int, float) and math.isfinite(value)}
        self._refresh_radar()

    def _refresh_radar(self, *_):
        if not hasattr(self, 'radar'): return
        mode = self.plot_kind.currentData()
        traits = []
        if mode in ('all', 'state'):
            for key in NUMERIC_FIELDS:
                value = normalized(self._state, key)
                text = '—' if value is None else (f'{self._state[key]:+.2f}' if key == 'valence' else f'{value*100:.0f}%')
                traits.append(TraitReading('state:'+key, 'Mood' if key == 'valence' else key.capitalize(), 'State', value, text))
        if mode in ('all', 'persona'):
            for key in sorted(self._persona):
                value = max(0., min(1., self._persona[key]))
                traits.append(TraitReading('persona:'+key, key.replace('_', ' ').capitalize(), 'Persona', value, f'{value*100:.0f}%'))
        if tuple(traits) == self.radar.traits:
            return
        self.radar.set_traits(traits)
        self.graph_hint.setText('Blue: state · pink: persona · drag / scroll / hover')
        self.value_table.setRowCount(len(traits))
        for row, trait in enumerate(traits):
            for column, text in enumerate((trait.label, trait.group, trait.display)):
                cell = QTableWidgetItem(text)
                cell.setToolTip(trait.group + ' · ' + trait.label + ': ' + trait.display)
                self.value_table.setItem(row, column, cell)
        missing = sum(trait.value is None for trait in traits)
        self.values.setText(f'{len(traits)} properties' + (f' · {missing} unavailable (—)' if missing else ''))

    def _view_changed(self, index):
        self.graph_labels.setVisible(index == 0)
        self.reset_view.setVisible(index == 0)
        self.plot_kind.setEnabled(index in (0, 1))

    def set_response(self, text):
        self.reply.setText(text[:700] + ('…' if len(text) > 700 else ''))

    def set_capture_status(self, enabled, text=''):
        with QSignalBlocker(self.logging): self.logging.setChecked(bool(enabled))
        self.capture_status.setText(text or ('Recording' if enabled else 'Live only'))
        self.capture_status.setToolTip(text or ('Saving changes between start and end snapshots.' if enabled else 'Charts update in RAM; disk recording is off.'))
