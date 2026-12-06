"""Live, bounded, in-memory character telemetry beside the local avatar."""
from collections import deque
import math
import time

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal, QSignalBlocker
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QLabel, QCheckBox, QScrollArea, QComboBox

from .character_state import NUMERIC_FIELDS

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
        self.setMinimumWidth(310)
        self.setMaximumWidth(430)
        self._state = {}; self._persona = {}
        outer = QVBoxLayout(self); outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea(); scroll.setWidgetResizable(True)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        outer.addWidget(scroll)
        content = QWidget(); scroll.setWidget(content)
        layout = QVBoxLayout(content); layout.setContentsMargins(15, 12, 15, 12); layout.setSpacing(9)
        self.mood = QLabel('Live state'); self.mood.setObjectName('section'); layout.addWidget(self.mood)
        self.summary = self._text('Waiting for state…'); layout.addWidget(self.summary)
        self.plot_kind = QComboBox(); self.plot_kind.addItems(['State', 'Persona sliders'])
        self.plot_kind.setToolTip('Persona shows configured slider values. A custom initialization prompt can bypass these sliders; see Agent settings.')
        self.plot_kind.currentIndexChanged.connect(self._refresh_radar)
        layout.addWidget(self.plot_kind)
        self.radar = StatePlot(radar=True); layout.addWidget(self.radar)
        self.values = self._text(''); layout.addWidget(self.values)
        self.timeline = StatePlot(); layout.addWidget(self.timeline)
        legend = QHBoxLayout()
        for name, color in zip(('Mood', 'Energy', 'Engagement'), COLORS):
            item = QLabel('● '+name); item.setStyleSheet('color:'+color+'; font-size:11px'); legend.addWidget(item)
        layout.addLayout(legend)
        self.reply = self._text(''); self.reply.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.reply.setToolTip('Latest assistant response; the complete conversation remains on Chat.')
        layout.addWidget(self.reply)
        self.logging = QCheckBox('Record changes'); self.logging.setChecked(False)
        self.logging.setToolTip('Off at every launch. Checking saves a start snapshot, then records changes; unchecking saves an end snapshot. Live charts always work.')
        self.logging.toggled.connect(self.logging_toggled)
        layout.addWidget(self.logging)
        self.capture_status = self._text('Live only · not recording'); layout.addWidget(self.capture_status)
        layout.addStretch()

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
        self.summary.setText(event.capitalize() + (f' · strongest: {strengths}' if strengths else ''))
        lines = []
        for key in NUMERIC_FIELDS:
            value = normalized(snapshot, key)
            text = '—' if value is None else (f'{snapshot[key]:+.2f}' if key == 'valence' else f'{value*100:.0f}%')
            lines.append(f'{key.capitalize()} {text}')
        self.values.setText('  ·  '.join(lines))
        self.values.setToolTip('Actual modeled state values. Valence is −1 to +1; other values are 0–100%. Confidence controls presentation, not whether an answer is true.')

    def set_persona(self, values):
        self._persona = {key: value / 100. for key, value in values.items()
                         if type(value) in (int, float) and math.isfinite(value)}
        self._refresh_radar()

    def _refresh_radar(self, *_):
        if not hasattr(self, 'radar'): return
        persona = self.plot_kind.currentIndex() == 1
        self.radar.axes = tuple((key, key.capitalize()) for key in self._persona) if persona and self._persona else AXES
        self.radar.set_snapshot(self._persona if persona else self._state)
        self.radar.update()

    def set_response(self, text):
        self.reply.setText(text[:700] + ('…' if len(text) > 700 else ''))

    def set_capture_status(self, enabled, text=''):
        with QSignalBlocker(self.logging): self.logging.setChecked(bool(enabled))
        self.capture_status.setText(text or ('Recording changes' if enabled else 'Live only · not recording'))
