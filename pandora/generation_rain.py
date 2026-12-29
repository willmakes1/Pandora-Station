"""Raster-painted generation waterfall, docked or floating over the avatar."""
from __future__ import annotations

import math
import re
import time
from weakref import finalize
from collections import deque
from itertools import groupby, islice

from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import (QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPen,
                        QTextCharFormat, QTextLayout, QTextOption)
from PyQt6.QtWidgets import QMenu, QSizePolicy, QToolButton, QWidget

from .generation_stream import generation_source_label, live_stream
from .reasoning_labels import generation_effort_label

_TOKENS = re.compile(r'#[^\n]*|"[^"\n]*"|\x27[^\x27\n]*\x27|\b[^\W\d]\w*\b|\b\d+(?:\.\d+)?\b|[^\w\s]|\s+')
_KEYWORDS = set('and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield'.split())
_BUILTINS = set('self print len range str dict list set tuple int float bool open super enumerate zip sum min max read_self mini_task blender render'.split())
_WHITE = QColor('#e4e8f0')
_RED = QColor('#ff6078')
_BLUE = QColor('#69aeff')
_DIM = QColor('#64768f')
_NOTICE = QColor('#ffbf74')
_SOURCES = {'reasoning': ('Think', QColor('#c3a6ff')),
            'output': ('Gen', _BLUE),
            'team': ('Team', QColor('#53dac8')),
            'peer': ('Peer', QColor('#b0baff')),
            'source': ('Source', QColor('#78c9cc')),
            'system': ('System', _NOTICE)}


class GenerationRain(QWidget):
    """Actual streamed text only; decorative motion never invents model activity."""
    HEADER = 30
    LINE = 17
    MAX_ROWS = 96
    MAX_CHARACTERS = 32768
    MAX_SOURCE_LINES = 1024

    def __init__(self, parent=None, *, stream=None, floating=True):
        super().__init__(parent)
        self._floating = floating
        self.stream = stream if stream is not None else live_stream
        self._viewer = id(self)
        self._rows = deque(maxlen=self.MAX_ROWS)
        # Retain logical lines independently of their current screen wrapping.
        # Narrowing the panel must not destroy text that fits after widening it.
        self._source = deque()
        self._source_characters = 0
        self._status = {}
        self._team_active = False
        self._last_key = None
        self._last_generation = None
        self._hover = self._paused = self._collapsed = False
        self._observed_window = None
        self.setObjectName('generationRain')
        self.setAccessibleName('Live local model generation waterfall')
        self.setToolTip('The header and Source rows identify the active role and local model. '
                        'Think shows local reasoning. Gen shows raw generated text, which can include invented errors. '
                        'System shows failures detected by the app.\n'
                        'Hover to freeze the display. Right-click for controls. '
                        'The readout keeps up to 32K characters in memory while visible.')
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.font_ = QFont('Consolas', 9)
        self.font_.setStyleHint(QFont.StyleHint.Monospace)
        self.font_.setFixedPitch(True)
        self._header_font = QFont(self.font_)
        self._tag_font = QFont(self.font_)
        self._tag_font.setPointSize(8)
        self._tag_font.setBold(True)
        self._tag_width = self._measure_tags()
        self.setFont(self.font_)
        self._font_metrics = QFontMetricsF(self.font_, self)
        self._timer = QTimer(self)
        self._timer.setInterval(33)  # 30 fps; one bounded GUI poll, no per-token Qt queue.
        self._timer.timeout.connect(self._tick)
        self.collapse_button = QToolButton(self)
        self.collapse_button.setText('−' if floating else 'Ⅱ')
        self.collapse_button.setToolTip('Collapse or expand the generation waterfall' if floating else 'Pause or resume the readout. The agent keeps working.')
        self.collapse_button.setStyleSheet('QToolButton { color: #9cacbf; background: transparent; border: none; font-size: 16px; } QToolButton:hover { color: #ff6078; }')
        self.collapse_button.setFixedSize(24, 24)
        self.collapse_button.clicked.connect(self._toggle_collapsed)
        if not floating:
            self.setMinimumWidth(260)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        if parent is not None and floating:
            parent.installEventFilter(self)
        # No closure over this widget: deleting it must release its subscription.
        # Qt can destroy a child during Python cycle collection, after a
        # lambda's default arguments have been cleared. Keep a single cleanup
        # independent of the widget, callable by either lifecycle.
        release = finalize(self, self.stream.watch, self._viewer, False)
        self.destroyed.connect(release)
        self._place()

    def _place(self):
        if not self._floating:
            self.collapse_button.move(self.width() - 29, 3)
            return
        host = self.parentWidget()
        if host is None:
            return
        width = min(430, max(210, int(host.width() * .46)), max(1, host.width() - 16))
        height = self.HEADER if self._collapsed else min(248, max(150, int(host.height() * .62)), max(self.HEADER, host.height() - 16))
        self.setGeometry(max(0, host.width() - width - 8), 8, width, height)
        self.collapse_button.move(width - 29, 3)
        self.raise_()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.collapse_button.move(self.width() - 29, 3)
        self._reflow()

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.ApplicationFontChange):
            self.font_ = self.font()
            if hasattr(self, '_font_metrics'):
                self._reflow()

    def eventFilter(self, watched, event):
        if watched is self.parentWidget() and event.type() == QEvent.Type.Resize:
            self._place()
        elif event.type() == QEvent.Type.WindowStateChange:
            QTimer.singleShot(0, self._sync_activity)
        return super().eventFilter(watched, event)

    def showEvent(self, event):
        super().showEvent(event)
        if self._observed_window is None:
            self._observed_window = self.window()
            self._observed_window.installEventFilter(self)
        self._place()
        self._sync_activity()

    def hideEvent(self, event):
        self._timer.stop()
        self.stream.watch(self._viewer, False)
        super().hideEvent(event)

    def _sync_activity(self):
        visible = self.isVisible() and not self.window().isMinimized() and not self._collapsed
        self.stream.watch(self._viewer, visible)
        if visible and not (self._hover or self._paused):
            self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def enterEvent(self, event):
        self._hover = True
        self._sync_activity()
        super().enterEvent(event)

    def leaveEvent(self, event):
        self._hover = False
        self._sync_activity()
        super().leaveEvent(event)

    def _toggle_collapsed(self):
        if not self._floating:
            self._paused = not self._paused
            self.collapse_button.setText('▶' if self._paused else 'Ⅱ')
            self._sync_activity()
            return
        self._collapsed = not self._collapsed
        self.collapse_button.setText('+' if self._collapsed else '−')
        self._place()
        self._sync_activity()

    def contextMenuEvent(self, event):
        menu = QMenu(self)
        pause = menu.addAction('Resume animation' if self._paused else 'Pause animation')
        clear = menu.addAction('Clear display')
        chosen = menu.exec(event.globalPos())
        if chosen is pause:
            self._paused = not self._paused
            if not self._floating:
                self.collapse_button.setText('▶' if self._paused else 'Ⅱ')
        elif chosen is clear:
            self._rows.clear()
            self._source.clear()
            self._source_characters = 0
            self._last_key = None
            self._last_generation = None
            self.stream.take()
        self._sync_activity()

    def _append(self, identifier, channel, text, *, reflow=True):
        # This is a display copy only. Never interpret markup or modify the
        # generator's text. Keep the full bounded tail, not hard-wrapped rows.
        text = ''.join(c for c in text[-self.MAX_CHARACTERS:] if c in '\n\t' or c.isprintable())
        if not text:
            return
        key = (identifier, channel)
        if key != self._last_key or not self._source:
            self._new_source_line(key)
            self._last_key = key
        for piece_index, piece in enumerate(text.split('\n')):
            if piece_index:
                self._new_source_line(key)
            self._source[-1]['text'] += piece
            self._source[-1]['layout'] = None
            self._source_characters += len(piece)
        while (self._source_characters > self.MAX_CHARACTERS or
               len(self._source) > self.MAX_SOURCE_LINES):
            first = self._source[0]
            excess = self._source_characters - self.MAX_CHARACTERS
            if len(self._source) <= self.MAX_SOURCE_LINES and 0 < excess <= len(first['text']):
                first['text'] = first['text'][excess:]
                first['layout'] = None
                self._source_characters -= excess
            else:
                self._source_characters -= len(self._source.popleft()['text']) + bool(self._source)
        if reflow:
            self._reflow()

    def _new_source_line(self, key):
        # Count separators even at channel boundaries, keeping empty lines bounded.
        self._source_characters += bool(self._source)
        self._source.append(dict(text='', key=key, channel=key[1], layout=None))

    def _measure_tags(self):
        metrics = QFontMetricsF(self._tag_font, self)
        return math.ceil(max(metrics.horizontalAdvance(label) for label, _ in _SOURCES.values())) + 10

    def _reflow(self):
        self._font_metrics = QFontMetricsF(self.font_, self)
        self._tag_width = self._measure_tags()
        self.LINE = max(type(self).LINE, math.ceil(self._font_metrics.height() + 3),
                        math.ceil(QFontMetricsF(self._tag_font, self).height() + 4))
        width = max(1., self.width() - self._tag_width - 34.)
        layout_key = (width, self.font_.toString(), self.logicalDpiX(), self.logicalDpiY())
        rows = deque(maxlen=self.MAX_ROWS)
        for source in reversed(self._source):
            layout = source['layout']
            if layout is None or source['layout_key'] != layout_key:
                layout = QTextLayout(source['text'], self.font_, self)
                option = QTextOption()
                # A single giant token has no word boundary to prefer. Avoid
                # Qt repeatedly scanning its remaining suffix for one per row.
                option.setWrapMode(QTextOption.WrapMode.WrapAtWordBoundaryOrAnywhere
                                   if re.search(r'\s', source['text']) else QTextOption.WrapMode.WrapAnywhere)
                option.setTabStopDistance(self._font_metrics.horizontalAdvance('  '))
                layout.setTextOption(option)
                formats, offset = [], 0
                for token in _TOKENS.findall(source['text']):
                    item = QTextLayout.FormatRange()
                    item.start = offset
                    # QTextLayout uses UTF-16 positions, including for emoji.
                    item.length = len(token.encode('utf-16-le')) // 2
                    item.format = QTextCharFormat()
                    item.format.setForeground(_SOURCES[source['channel']][1]
                        if source['channel'] in ('system', 'source') else self._color(token))
                    formats.append(item)
                    offset += item.length
                layout.setFormats(formats)
                layout.setCacheEnabled(True)
                layout.beginLayout()
                while True:
                    line = layout.createLine()
                    if not line.isValid():
                        break
                    line.setLineWidth(width)
                layout.endLayout()
                source['layout'], source['layout_key'] = layout, layout_key
            text_utf16 = source['text'].encode('utf-16-le')
            for index in reversed(range(layout.lineCount())):
                line = layout.lineAt(index)
                start, end = line.textStart(), line.textStart() + line.textLength()
                rows.append(dict(text=text_utf16[start * 2:end * 2].decode('utf-16-le'),
                                 layout=layout, line=line, channel=source['channel'], key=source['key']))
                if len(rows) == self.MAX_ROWS:
                    break
            if len(rows) == self.MAX_ROWS:
                break
        self._rows = rows
        self.LINE = max(self.LINE, math.ceil(max((row['line'].height() + 3 for row in rows), default=0)))
        self.update()

    def _tick(self):
        if not self.isVisible() or self.window().isMinimized():
            self._sync_activity()
            return
        chunks, status = self.stream.take()
        # The mailbox already bounds this batch. Reflow once per poll, and reuse
        # unchanged logical-line layouts between tokens and animation frames.
        for identifier, channel, text in chunks:
            if channel in ('reasoning', 'output') and identifier != self._last_generation:
                source = status.get('sources', {}).get(identifier, {})
                label = generation_source_label(source)
                effort = generation_effort_label(source)
                if label and effort != '—':
                    label += ' · Effort: ' + effort
                if label:
                    self._append(identifier, 'source', label, reflow=False)
                self._last_generation = identifier
            self._append(identifier, channel, text, reflow=False)
        if chunks:
            self._reflow()
        changed = bool(chunks) or status != self._status
        self._status = status
        interval = 33 if status.get('state') == 'running' or chunks else 120
        if self._timer.interval() != interval:
            self._timer.setInterval(interval)
        if changed or status.get('state') == 'running':
            self.update()

    @staticmethod
    def _color(token):
        if token.startswith('#'):
            return _DIM
        if token in _KEYWORDS:
            return _RED
        if token in _BUILTINS or token[:1] in ('"', "'") or token[:1].isdigit():
            return _BLUE
        return _WHITE

    def set_team_active(self, active):
        self._team_active = bool(active)
        self.update()

    def _display_state(self):
        if self._collapsed:
            return 'HIDDEN', _DIM
        if self._hover or self._paused:
            return 'PAUSED', _WHITE
        state, activity = self._status.get('state'), self._status.get('activity')
        if state == 'failed':
            return ('REJECTED' if activity == 'validation' else 'FAILED'), _NOTICE
        if state == 'running':
            return {'reasoning': 'REASONING', 'waiting': 'WAITING'}.get(activity, 'GENERATING'), _BLUE
        if self._team_active:
            return 'TEAM ACTIVE', _SOURCES['team'][1]
        return 'IDLE', _DIM

    def _header_title(self, available):
        title = generation_source_label(self._status) or 'STREAM'
        effort = generation_effort_label(self._status)
        if effort != '—':
            title += ' · Effort: ' + effort
        return QFontMetricsF(self._header_font, self).elidedText(
            title, Qt.TextElideMode.ElideRight, max(0, int(available)))

    def _visible_rows(self):
        # Keep the newest lines at the top and the tail of oversize lines
        # visible. Read each wrapped line from beginning to end within that tail.
        count = max(0, (self.height() - self.HEADER - 14) // self.LINE)
        for _, wrapped in groupby(islice(self._rows, count), key=lambda row: row['layout']):
            yield from reversed(list(wrapped))

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        painter.setPen(QPen(QColor('#344358'), 1))
        painter.setBrush(QColor(7, 10, 17, 244))
        painter.drawRoundedRect(bounds, 9, 9)
        painter.setFont(self._header_font)
        painter.setPen(_RED)
        painter.drawText(QPointF(12, 20), '♦')
        frozen = self._hover or self._paused
        running = self._status.get('state') == 'running'
        state, color = self._display_state()
        metrics = QFontMetricsF(self._header_font, self)
        available = self.width() - 70 - metrics.horizontalAdvance(state)
        title = self._header_title(available)
        if metrics.horizontalAdvance(title) <= available:
            painter.setPen(_WHITE)
            painter.drawText(QPointF(29, 20), title)
        painter.setPen(color)
        painter.drawText(QRectF(29, 5, max(0, self.width() - 63), 21),
                         Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, state)
        if self._collapsed:
            return
        painter.setFont(self.font_)
        gradient = QLinearGradient(0, 0, self.width(), 0)
        gradient.setColorAt(0, QColor('#d93d59'))
        gradient.setColorAt(1, QColor('#2365ad'))
        painter.fillRect(QRectF(10, self.HEADER, self.width() - 20, 1), gradient)
        painter.setClipRect(QRectF(9, self.HEADER + 5, self.width() - 18, self.height() - self.HEADER - 12))
        if not self._rows:
            painter.setPen(_DIM)
            painter.drawText(QPointF(16, self.HEADER + 26), 'Awaiting local generation…')
        previous = None
        for index, row in enumerate(self._visible_rows()):
            # Anchor the newest line inside the clip. Sliding fresh rows in from
            # above it used to hide their tail during a fast stream.
            top = self.HEADER + 7 + index * self.LINE
            y = top + row['line'].ascent()
            if y < self.HEADER or y > self.height() + self.LINE:
                continue
            painter.setOpacity(max(.16, 1 - max(0, y - 55) / max(1, self.height() - 30)))
            # The gutter is outside the model's text layout. A generated
            # "System" prefix or JSON error can never draw its own badge.
            label, color = _SOURCES[row['channel']]
            if row['key'] != previous:
                tag = QRectF(11, top, self._tag_width, self.LINE - 1)
                painter.setFont(self._tag_font)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(color.red(), color.green(), color.blue(), 32))
                painter.drawRoundedRect(tag, 4, 4)
                painter.setPen(color)
                painter.drawText(tag, Qt.AlignmentFlag.AlignCenter, label)
                painter.setFont(self.font_)
            else:
                painter.fillRect(QRectF(11 + self._tag_width - 3, top, 1, self.LINE), color)
            previous = row['key']
            row['line'].draw(painter, QPointF(19. + self._tag_width, top))
        painter.setOpacity(1)
        if running and not frozen:
            # A subtle scan line; the text itself always comes from the model.
            y = self.HEADER + 6 + (time.monotonic() * 25) % max(1, self.height() - self.HEADER - 12)
            painter.fillRect(QRectF(10, y, self.width() - 20, 1), QColor(75, 145, 235, 32))
