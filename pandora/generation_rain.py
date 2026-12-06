"""Raster-painted generation waterfall, docked or floating over the avatar."""
from __future__ import annotations

import math
import re
import time
from collections import deque

from PyQt6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QLinearGradient, QPainter, QPen
from PyQt6.QtWidgets import QMenu, QSizePolicy, QToolButton, QWidget

from .generation_stream import live_stream

_TOKENS = re.compile(r'#[^\n]*|"[^"\n]*"|\x27[^\x27\n]*\x27|\b[^\W\d]\w*\b|\b\d+(?:\.\d+)?\b|[^\w\s]|\s+')
_KEYWORDS = set('and as assert async await break class continue def del elif else except False finally for from global if import in is lambda None nonlocal not or pass raise return True try while with yield'.split())
_BUILTINS = set('self print len range str dict list set tuple int float bool open super enumerate zip sum min max read_self mini_task blender render'.split())
_WHITE = QColor('#e4e8f0')
_RED = QColor('#ff6078')
_BLUE = QColor('#69aeff')
_DIM = QColor('#64768f')


class GenerationRain(QWidget):
    """Actual streamed text only; decorative motion never invents model activity."""
    HEADER = 30
    LINE = 17
    MAX_ROWS = 96

    def __init__(self, parent=None, *, stream=None, floating=True):
        super().__init__(parent)
        self._floating = floating
        self.stream = stream if stream is not None else live_stream
        self._viewer = id(self)
        self._rows = deque(maxlen=self.MAX_ROWS)
        self._status = {}
        self._last_key = None
        self._hover = self._paused = self._collapsed = False
        self._last_tick = time.monotonic()
        self._observed_window = None
        self.setObjectName('generationRain')
        self.setAccessibleName('Live local model generation waterfall')
        self.setToolTip('Live local-model reasoning and generated text. Hover to freeze; right-click for controls. '
                        'Display only: never saved to chat or memory. Older display lines are discarded. '
                        'A hidden or minimized view stops collecting text.')
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.font_ = QFont('Consolas', 9)
        self.font_.setStyleHint(QFont.StyleHint.Monospace)
        self.font_.setFixedPitch(True)
        self._font_metrics = QFontMetricsF(self.font_)
        self._glyph = self._font_metrics.horizontalAdvance('M')
        self._timer = QTimer(self)
        self._timer.setInterval(33)  # 30 fps; one bounded GUI poll, no per-token Qt queue.
        self._timer.timeout.connect(self._tick)
        self.collapse_button = QToolButton(self)
        self.collapse_button.setText('−' if floating else 'Ⅱ')
        self.collapse_button.setToolTip('Collapse or expand the generation waterfall' if floating else 'Pause or resume the readout; Harley keeps working')
        self.collapse_button.setStyleSheet('QToolButton { color: #9cacbf; background: transparent; border: none; font-size: 16px; } QToolButton:hover { color: #ff6078; }')
        self.collapse_button.setFixedSize(24, 24)
        self.collapse_button.clicked.connect(self._toggle_collapsed)
        if not floating:
            self.setMinimumWidth(260)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        if parent is not None and floating:
            parent.installEventFilter(self)
        # No closure over this widget: deleting it must release its subscription.
        self.destroyed.connect(lambda _=None, bus=self.stream, viewer=self._viewer: bus.watch(viewer, False))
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
            self._last_tick = time.monotonic()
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
            self._last_key = None
            self.stream.take()
        self._sync_activity()

    def _append(self, identifier, channel, text):
        # Never interpret markup or execute generated text. Bound work after a
        # paused view resumes, and strip controls that cannot be painted safely.
        text = ''.join(c for c in text[-8192:] if c in '\n\t' or c.isprintable()).replace('\r', '').replace('\t', '  ')
        columns = max(16, int((self.width() - 43) / self._glyph))
        key = (identifier, channel)
        if key != self._last_key:
            self._new_row(channel)
            self._last_key = key
        for piece_index, piece in enumerate(text.split('\n')):
            if piece_index:
                self._new_row(channel)
            while piece:
                if not self._rows or len(self._rows[0]['text']) >= columns:
                    self._new_row(channel)
                row = self._rows[0]
                room = max(1, columns - len(row['text']))
                row['text'] += piece[:room]
                piece = piece[room:]
                row['tokens'] = [(token, self._font_metrics.horizontalAdvance(token))
                                 for token in _TOKENS.findall(row['text'])]

    def _new_row(self, channel):
        self._rows.appendleft(dict(text='', tokens=[], channel=channel, y=-float(self.LINE)))

    def _tick(self):
        if not self.isVisible() or self.window().isMinimized():
            self._sync_activity()
            return
        now = time.monotonic()
        elapsed = min(.1, now - self._last_tick)
        self._last_tick = now
        chunks, status = self.stream.take()
        # Latest 8K is ample for a 430px panel even after a long hover/pause.
        selected, remaining = [], 8192
        for identifier, channel, text in reversed(chunks):
            selected.append((identifier, channel, text[-remaining:]))
            remaining -= len(selected[-1][2])
            if remaining <= 0:
                break
        for identifier, channel, text in reversed(selected):
            self._append(identifier, channel, text)
        changed = bool(chunks) or status != self._status
        self._status = status
        interval = 33 if status.get('state') == 'running' or chunks else 120
        if self._timer.interval() != interval:
            self._timer.setInterval(interval)
        for index, row in enumerate(self._rows):
            target = float(index * self.LINE)
            if abs(target - row['y']) > .15:
                row['y'] += (target - row['y']) * (1 - math.exp(-elapsed * 13))
                changed = True
            else:
                row['y'] = target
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

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        bounds = QRectF(self.rect()).adjusted(.5, .5, -.5, -.5)
        painter.setPen(QPen(QColor('#344358'), 1))
        painter.setBrush(QColor(7, 10, 17, 244))
        painter.drawRoundedRect(bounds, 9, 9)
        painter.setFont(self.font_)
        painter.setPen(_RED)
        painter.drawText(QPointF(12, 20), '♦')
        painter.setPen(_WHITE)
        painter.drawText(QPointF(29, 20), 'STREAM')
        frozen = self._hover or self._paused
        running = self._status.get('state') == 'running'
        state = 'PAUSED' if frozen else ('REASONING' if self._status.get('activity') == 'reasoning' else 'GENERATING') if running else 'IDLE'
        if running and self._status.get('activity') == 'waiting' and not frozen:
            state = 'WAITING'
        if self._collapsed:
            state = 'HIDDEN'
        painter.setPen(_BLUE if running else _DIM)
        painter.drawText(QRectF(95, 5, max(0, self.width() - 129), 21), Qt.AlignmentFlag.AlignRight, state)
        if self._collapsed:
            return
        gradient = QLinearGradient(0, 0, self.width(), 0)
        gradient.setColorAt(0, QColor('#d93d59'))
        gradient.setColorAt(1, QColor('#2365ad'))
        painter.fillRect(QRectF(10, self.HEADER, self.width() - 20, 1), gradient)
        painter.setClipRect(QRectF(9, self.HEADER + 5, self.width() - 18, self.height() - self.HEADER - 12))
        if not self._rows:
            painter.setPen(_DIM)
            painter.drawText(QPointF(16, self.HEADER + 26), 'Awaiting local generation…')
        for index, row in enumerate(self._rows):
            y = self.HEADER + 20 + row['y']
            if y < self.HEADER or y > self.height() + self.LINE:
                continue
            painter.setOpacity(max(.16, 1 - max(0, y - 55) / max(1, self.height() - 30)))
            painter.setPen(_RED if row['channel'] == 'reasoning' else _BLUE)
            painter.drawText(QPointF(13, y), '›')
            x = 27.
            for token, advance in row['tokens']:
                painter.setPen(self._color(token))
                painter.drawText(QPointF(x, y), token)
                x += advance
        painter.setOpacity(1)
        if running and not frozen:
            # A subtle scan line; the text itself always comes from the model.
            y = self.HEADER + 6 + (time.monotonic() * 25) % max(1, self.height() - self.HEADER - 12)
            painter.fillRect(QRectF(10, y, self.width() - 20, 1), QColor(75, 145, 235, 32))
