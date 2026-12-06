"""Explicit, bounded browser co-control; no shell or model-selected host code.

Screenshots stay in memory. Windows input is confined to the selected supported
browser and pauses input when that window loses focus. The native bridge is injectable
so tests never capture the desktop, register hotkeys, or send OS input.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import ctypes
from ctypes import wintypes
import io
import math
import os
from pathlib import Path
import re
import threading
import time
import unicodedata
from urllib.parse import urlsplit
import uuid

from PyQt6.QtCore import QObject, QAbstractNativeEventFilter, QThread, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QWidget, QPushButton, QHBoxLayout


class DesktopControlError(RuntimeError):
    pass


class DesktopControlStopped(DesktopControlError):
    pass


class DesktopFrameStale(DesktopControlError):
    """Observe again; the user or window changed after the supplied frame."""


class DesktopControlPaused(DesktopControlError):
    """The permission session remains on, but native input is currently blocked."""


_MODIFIERS = frozenset({'ctrl', 'alt', 'shift'})
ALLOWED_KEYS = frozenset((*_MODIFIERS, 'enter', 'escape', 'tab', 'space', 'backspace', 'delete',
    'home', 'end', 'pageup', 'pagedown', 'left', 'right', 'up', 'down',
    *(f'f{i}' for i in range(1, 12)), *'abcdefghijklmnopqrstuvwxyz0123456789'))
_BLOCKED_CHORDS = frozenset(map(frozenset, (
    ('alt', 'tab'), ('alt', 'f4'), ('alt', 'space'), ('ctrl', 'escape'),
    ('ctrl', 'alt', 'delete'), ('ctrl', 'shift', 'escape'),
    ('ctrl', 'shift', 'i'), ('ctrl', 'shift', 'j'), ('ctrl', 'shift', 'c'),
    ('ctrl', 'shift', 'k'), ('shift', 'f4'), ('shift', 'escape'),
    ('ctrl', 'c'), ('ctrl', 'x'), ('ctrl', 'v'), ('shift', 'delete'),
)))
_ALIASES = {'control': 'ctrl', 'esc': 'escape', 'return': 'enter', 'pgup': 'pageup', 'pgdn': 'pagedown'}
_BROWSERS = {'chrome.exe': 'Chrome', 'msedge.exe': 'Edge', 'firefox.exe': 'Firefox'}


def _integer(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{name} must be an integer between {low} and {high}.')
    return value


def validate_desktop_action(action, width, height):
    """Validate fixed action data; no paths, code, arbitrary keys or extra fields."""
    _integer(width, 1, 16384, 'Frame width'); _integer(height, 1, 16384, 'Frame height')
    if not isinstance(action, dict) or not isinstance(action.get('type'), str):
        raise ValueError('Desktop action must contain a fixed type.')
    kind = action['type']
    fields = {'move': {'type', 'x', 'y'}, 'click': {'type', 'x', 'y', 'button', 'count'},
              'scroll': {'type', 'x', 'y', 'delta'}, 'key': {'type', 'keys'},
              'type': {'type', 'text'}, 'open_url': {'type', 'url'}}
    if kind not in fields or set(action) != fields[kind]:
        raise ValueError('Unsupported desktop action or unexpected fields.')
    clean = dict(action)
    if kind in {'move', 'click', 'scroll'}:
        _integer(action['x'], 0, width - 1, 'x'); _integer(action['y'], 0, height - 1, 'y')
    if kind == 'click':
        if not isinstance(action['button'], str) or action['button'] not in {'left', 'right'}:
            raise ValueError('Mouse button must be left or right.')
        _integer(action['count'], 1, 2, 'Click count')
    if kind == 'scroll':
        _integer(action['delta'], -1200, 1200, 'Scroll delta')
        if not action['delta'] or action['delta'] % 120:
            raise ValueError('Scroll delta must be a nonzero multiple of 120.')
    if kind == 'key':
        keys = action['keys']
        if not isinstance(keys, list) or not 1 <= len(keys) <= 4 or any(not isinstance(k, str) for k in keys):
            raise ValueError('Key action requires one bounded key chord.')
        keys = [_ALIASES.get(key.lower(), key.lower()) for key in keys]
        chord = frozenset(keys)
        if len(chord) != len(keys) or not chord <= ALLOWED_KEYS or len(chord - _MODIFIERS) != 1:
            raise ValueError('Key chord contains an unsupported or repeated key.')
        if any(blocked <= chord for blocked in _BLOCKED_CHORDS):
            raise ValueError('System, console and emergency key chords are unavailable to the model.')
        clean['keys'] = [k for k in ('ctrl', 'alt', 'shift') if k in chord] + [k for k in keys if k not in _MODIFIERS]
    if kind == 'type':
        text = action['text']
        if not isinstance(text, str) or not 1 <= len(text) <= 2000 or any(unicodedata.category(c) in {'Cc', 'Cs', 'Zl', 'Zp'} for c in text):
            raise ValueError('Typed text must contain 1–2000 characters without control characters or newlines.')
        try:
            text.encode('utf-16-le')
        except UnicodeError as exc:
            raise ValueError('Typed text contains invalid Unicode.') from exc
        if re.search(r'(?i)(?:^|\s)(?:[a-z]:[\\/]|\\\\|file:|javascript:|data:|chrome:|edge:|about:|view-source:)', text):
            raise ValueError('Local paths and executable/internal URL schemes are not typed by browser control.')
        if re.match(r'(?i)\s*(?:cmd(?:\.exe)?\s+/|powershell(?:\.exe)?\b|pwsh\b|python(?:\d+(?:\.\d+)?)?(?:\.exe)?\s+(?:-|[\w.-]+\.py)|wscript\b|cscript\b)', text):
            raise ValueError('Shell and host-language commands are not desktop primitives.')
    if kind == 'open_url':
        url = action['url']
        if not isinstance(url, str) or not 1 <= len(url) <= 2048 or any(c.isspace() or ord(c) < 32 for c in url):
            raise ValueError('URL must be bounded HTTP(S) text.')
        try:
            parsed = urlsplit(url)
            valid = parsed.scheme.lower() in {'http', 'https'} and bool(parsed.hostname) and not parsed.username and not parsed.password
            parsed.port
        except ValueError:
            valid = False
        if not valid:
            raise ValueError('Only HTTP(S) URLs without credentials are allowed.')
    return clean


@dataclass(frozen=True)
class DesktopMonitor:
    name: str
    x: int
    y: int
    width: int
    height: int


def _qt_screen_for_monitor(screens, monitor):
    """Match Windows native pixels to Qt logical size without guessing positions.

    Windows Qt screen names may be EDID labels rather than GDI device names.
    Qt retains Windows desktop screen origins, but scales each screen's size by
    its own DPR. Do not scale the origin: mixed-DPI desktops can contain gaps.
    """
    matches = []
    for screen in screens:
        geometry = screen.geometry()
        ratio = float(screen.devicePixelRatio())
        if not math.isfinite(ratio) or ratio <= 0:
            continue
        if ((geometry.x(), geometry.y()) == (monitor.x, monitor.y)
                and abs(geometry.width() * ratio - monitor.width) <= 2
                and abs(geometry.height() * ratio - monitor.height) <= 2):
            matches.append(screen)
    if len(matches) != 1:
        raise DesktopControlError('The selected browser monitor could not be mapped safely.')
    return matches[0]


@dataclass(frozen=True)
class BrowserTarget:
    id: int
    pid: int
    executable: str
    browser: str
    title: str


@dataclass(frozen=True)
class DesktopFrame:
    session_id: str
    capture_id: str
    png_bytes: bytes = field(repr=False)
    width: int
    height: int
    origin_x: int
    origin_y: int
    target_id: int
    captured_at: float
    input_serial: int
    client_rect: tuple[int, int, int, int]
    browser_rect: tuple[int, int, int, int]


class WindowsEmergencyHotkey(QAbstractNativeEventFilter):
    """Global Shift+Esc; RegisterHotKey does not hook or suppress ordinary input."""
    HOTKEY_ID = 0x5044

    def __init__(self):
        super().__init__()
        self._registered = False
        self._callback = None

    def start(self, callback):
        if os.name != 'nt':
            raise DesktopControlError('Desktop control is available on Windows only.')
        app = QApplication.instance()
        if app is None:
            raise DesktopControlError('A Qt application is required for the emergency stop.')
        user32 = ctypes.WinDLL('user32', use_last_error=True)
        user32.RegisterHotKey.argtypes = [wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT]
        user32.RegisterHotKey.restype = wintypes.BOOL
        if not user32.RegisterHotKey(None, self.HOTKEY_ID, 0x0004 | 0x4000, 0x1B):
            raise DesktopControlError('Shift+Esc could not be registered. Desktop control remains off.')
        self._callback, self._registered = callback, True
        app.installNativeEventFilter(self)

    def nativeEventFilter(self, event_type, message):
        if self._registered and bytes(event_type) in {b'windows_generic_MSG', b'windows_dispatcher_MSG'}:
            native = wintypes.MSG.from_address(int(message))
            if native.message == 0x0312 and native.wParam == self.HOTKEY_ID:
                self._callback()
                return True, 0
        return False, 0

    def close(self):
        if not self._registered:
            return
        self._registered = False
        ctypes.WinDLL('user32').UnregisterHotKey(None, self.HOTKEY_ID)
        app = QApplication.instance()
        if app is not None:
            app.removeNativeEventFilter(self)
        self._callback = None


class _ControlBorder(QWidget):
    def __init__(self, geometry):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowTransparentForInput |
                         Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setGeometry(geometry)

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setPen(QPen(QColor('#4AA3FF'), 3))
        painter.drawRect(self.rect().adjusted(1, 1, -2, -2))


class _ControlStop(QWidget):
    def __init__(self, geometry, callback):
        super().__init__(None, Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint |
                         Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setStyleSheet('QWidget { background:#11243b; color:white; } QPushButton { border:1px solid #4AA3FF; border-radius:6px; padding:8px 14px; }')
        layout = QHBoxLayout(self); layout.setContentsMargins(0, 0, 0, 0)
        self.button = QPushButton('Stop · Shift+Esc')
        self.button.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.button.clicked.connect(callback)
        layout.addWidget(self.button)
        self.adjustSize()
        self.move(geometry.right() - self.width() - 18, geometry.top() + 14)


class DesktopControl(QObject):
    statusChanged = pyqtSignal(str)
    activeChanged = pyqtSignal(bool)
    stopped = pyqtSignal(str)
    frameReady = pyqtSignal(object)
    _stop_ui = pyqtSignal()

    def __init__(self, parent=None, *, backend=None, hotkey=None, show_overlay=True,
                 max_actions=60, max_seconds=300, max_capture_side=1280, max_frame_age=120):
        super().__init__(parent)
        self.backend = backend if backend is not None else WindowsDesktopBackend()
        self.hotkey = hotkey if hotkey is not None else WindowsEmergencyHotkey()
        self.show_overlay = bool(show_overlay)
        self.max_actions = _integer(max_actions, 1, 200, 'Action budget')
        self.max_seconds = _integer(max_seconds, 1, 1800, 'Session duration')
        self.max_capture_side = _integer(max_capture_side, 256, 2048, 'Capture dimension')
        self.max_frame_age = _integer(max_frame_age, 1, 300, 'Frame lifetime')
        self.cancel_event = threading.Event(); self.cancel_event.set()
        self._lock = threading.RLock()
        self._operation = threading.Lock()
        self._session_id = ''
        self.goal = ''
        self._target = self._monitor = self._last_frame = None
        self._held_keys = set(); self._held_unicode = set(); self._held_buttons = set()
        self._actions = 0; self._started = 0.
        self._focus_paused = False
        self._border = self._stop_button = None
        self._stop_ui.connect(self._close_ui)
        self._watch = QTimer(self); self._watch.setInterval(100)
        self._watch.timeout.connect(self._check_focus)

    @property
    def active(self):
        return bool(self._session_id) and not self.cancel_event.is_set()

    @property
    def session_id(self):
        return self._session_id

    @property
    def target_id(self):
        return self._target.id if self._target is not None else None

    def list_targets(self):
        return [{'id': target.id, 'title': target.title, 'browser': target.browser}
                for target in self.backend.list_targets()]

    def start(self, goal, target_id=None, screen=None):
        if QThread.currentThread() != self.thread():
            raise DesktopControlError('Start desktop control on the UI thread.')
        if not isinstance(goal, str) or not 1 <= len(goal.strip()) <= 2000:
            raise ValueError('Provide a concrete desktop goal of 1–2000 characters.')
        self.stop('Previous desktop session ended')
        targets = self.backend.list_targets()
        if not targets:
            raise DesktopControlError('Open Chrome, Edge, or Firefox, then try again.')
        selected = self.backend.foreground_id() if target_id is None else target_id
        target = next((target for target in targets if target.id == selected), None)
        if target is None:
            raise DesktopControlError('Select an open Chrome, Edge, or Firefox window.')
        if target_id is not None and self.backend.foreground_id() != target.id:
            self.backend.activate(target)
        self.backend.validate_target(target)
        monitor = self.backend.monitor_for(target, screen)
        qt_screen = None
        if self.show_overlay:
            app = QApplication.instance()
            if app is None:
                raise DesktopControlError('Desktop control needs the visible Qt application.')
            qt_screen = _qt_screen_for_monitor(app.screens(), monitor)
        self.hotkey.start(lambda: self.stop('Stopped by Shift+Esc'))
        try:
            with self._lock:
                self._target, self._monitor = target, monitor
                self._session_id = uuid.uuid4().hex
                self.goal = goal.strip()
                self._actions, self._started, self._last_frame = 0, time.monotonic(), None
                self._focus_paused = False
                self.cancel_event.clear()
            if qt_screen is not None:
                self._border = _ControlBorder(qt_screen.geometry())
                self._stop_button = _ControlStop(qt_screen.geometry(), lambda: self.stop('Stopped by user'))
                self._border.show(); self._stop_button.show()
            self._watch.start()
        except Exception:
            self.stop('Desktop control could not start')
            raise
        self.activeChanged.emit(True)
        self.statusChanged.emit('Controlling ' + target.browser + ' · Shift+Esc stops')
        return self._session_id

    def focus_target(self):
        """UI-only response to a new user task; never called by model iterations."""
        if QThread.currentThread() != self.thread():
            raise DesktopControlError('Focus the selected browser on the UI thread.')
        with self._lock:
            if not self.active:
                raise DesktopControlStopped('Desktop control is off; start a new session explicitly.')
            try:
                self.backend.activate(self._target)
                self._guard()
            except Exception as exc:
                self.stop('Selected browser could not be focused: ' + str(exc))
                raise
            self._last_frame = None
            self._focus_paused = False
        self.statusChanged.emit('Controlling ' + self._target.browser + ' · Shift+Esc stops')
        return True

    def _guard(self, point=None):
        if not self.active:
            raise DesktopControlStopped('Desktop control is off.')
        if time.monotonic() - self._started >= self.max_seconds or self._actions >= self.max_actions:
            self.stop('Desktop control limit reached')
            raise DesktopControlStopped('Desktop control limit reached.')
        try:
            return self.backend.validate_target(self._target, point=point)
        except DesktopControlPaused:
            raise
        except Exception as exc:
            self.stop('Desktop control stopped: ' + str(exc))
            raise DesktopControlStopped(str(exc)) from exc

    def _check_focus(self):
        if self.active:
            try:
                with self._lock:
                    self._guard()
                if self._focus_paused:
                    self._focus_paused = False
                    self.statusChanged.emit('Browser ready · waiting for a user task')
            except DesktopControlPaused:
                if not self._focus_paused:
                    self._focus_paused = True
                    self.statusChanged.emit('Paused · selected browser is not active')
            except DesktopControlStopped:
                pass

    def capture(self):
        with self._lock:
            client_rect = self._guard()
            session, monitor, target = self._session_id, self._monitor, self._target
            serial = self.backend.input_serial()
        png, width, height = self.backend.capture_png(monitor, self.max_capture_side)
        if not isinstance(png, bytes) or len(png) > 8 * 1024 * 1024:
            raise DesktopControlError('Desktop screenshot exceeded the 8 MiB memory bound.')
        _integer(width, 1, self.max_capture_side, 'Capture width')
        _integer(height, 1, self.max_capture_side, 'Capture height')
        with self._lock:
            self._guard()
            if session != self._session_id or serial != self.backend.input_serial():
                raise DesktopFrameStale('The desktop changed during capture; observe again.')
            clipped = (max(monitor.x, client_rect[0]), max(monitor.y, client_rect[1]),
                       min(monitor.x + monitor.width, client_rect[2]), min(monitor.y + monitor.height, client_rect[3]))
            if clipped[2] <= clipped[0] or clipped[3] <= clipped[1]:
                raise DesktopControlPaused('The browser is outside the selected monitor.')
            browser_rect = (round((clipped[0] - monitor.x) * width / monitor.width),
                            round((clipped[1] - monitor.y) * height / monitor.height),
                            round((clipped[2] - monitor.x) * width / monitor.width),
                            round((clipped[3] - monitor.y) * height / monitor.height))
            frame = DesktopFrame(session, uuid.uuid4().hex, png, width, height, monitor.x, monitor.y,
                                 target.id, time.monotonic(), serial, tuple(client_rect), browser_rect)
            self._last_frame = frame
        self.frameReady.emit(frame)
        return frame

    def _native(self, callback, *, point=None, session_id):
        # Stop sets its latch before taking this lock. A native send is bounded
        # and synchronous; no new key/button-down can follow stop's release pass.
        with self._lock:
            if session_id != self._session_id:
                raise DesktopControlStopped('The desktop permission session changed.')
            self._guard(point)
            callback()

    def _key_chord(self, keys, session_id):
        try:
            for key in keys:
                def down(key=key):
                    self._held_keys.add(key); self.backend.key(key, True)
                self._native(down, session_id=session_id)
        finally:
            with self._lock:
                for key in reversed(keys):
                    if key in self._held_keys:
                        self.backend.key(key, False); self._held_keys.discard(key)

    def _type_text(self, text, session_id):
        encoded = text.encode('utf-16-le')
        for index in range(0, len(encoded), 2):
            unit = int.from_bytes(encoded[index:index + 2], 'little')
            try:
                def down():
                    self._held_unicode.add(unit); self.backend.unicode(unit, True)
                self._native(down, session_id=session_id)
            finally:
                with self._lock:
                    if unit in self._held_unicode:
                        self.backend.unicode(unit, False); self._held_unicode.discard(unit)

    def execute(self, action, frame):
        if not self._operation.acquire(blocking=False):
            raise DesktopControlError('A desktop action is already running.')
        try:
            return self._execute(action, frame)
        finally:
            self._operation.release()

    def _execute(self, action, frame):
        if not isinstance(frame, DesktopFrame):
            raise ValueError('Use a frame captured by this desktop session.')
        clean = validate_desktop_action(action, frame.width, frame.height)
        with self._lock:
            current_rect = self._guard()
            if frame is not self._last_frame or frame.session_id != self._session_id:
                raise DesktopFrameStale('This frame is no longer the current desktop observation.')
            if (time.monotonic() - frame.captured_at > self.max_frame_age or
                    frame.input_serial != self.backend.input_serial() or tuple(current_rect) != frame.client_rect):
                raise DesktopFrameStale('The user or browser changed; capture a new frame before acting.')
            self._last_frame = None  # One action per observation.
            monitor = self._monitor
        kind = clean['type']
        point = None
        if kind in {'move', 'click', 'scroll'}:
            point = (monitor.x + round(clean['x'] * (monitor.width - 1) / max(1, frame.width - 1)),
                     monitor.y + round(clean['y'] * (monitor.height - 1) / max(1, frame.height - 1)))
        try:
            if point is not None:
                self._native(lambda: self.backend.move(*point), point=point, session_id=frame.session_id)
            if kind == 'click':
                for _ in range(clean['count']):
                    button = clean['button']
                    try:
                        def down():
                            self._held_buttons.add(button); self.backend.button(button, True)
                        self._native(down, point=point, session_id=frame.session_id)
                    finally:
                        with self._lock:
                            if button in self._held_buttons:
                                self.backend.button(button, False); self._held_buttons.discard(button)
            elif kind == 'scroll':
                self._native(lambda: self.backend.scroll(clean['delta']), point=point, session_id=frame.session_id)
            elif kind == 'key':
                self._key_chord(clean['keys'], frame.session_id)
            elif kind == 'type':
                self._type_text(clean['text'], frame.session_id)
            elif kind == 'open_url':
                # Navigate only the approved browser. No default-browser launch,
                # shell command, executable path, or foreign URI handler.
                self._key_chord(['ctrl', 'l'], frame.session_id)
                self._type_text(clean['url'], frame.session_id)
                self._key_chord(['enter'], frame.session_id)
            with self._lock:
                if self.cancel_event.is_set() or frame.session_id != self._session_id:
                    raise DesktopControlStopped('Desktop control stopped during the action.')
                self._actions += 1
            self.statusChanged.emit('Browser action complete · ' + kind)
            return {'executed': kind, 'session_id': frame.session_id, 'capture_id': frame.capture_id}
        except (DesktopFrameStale, DesktopControlPaused):
            raise
        except Exception as exc:
            if frame.session_id == self._session_id:
                self.stop('Desktop action stopped: ' + str(exc))
            raise

    def stop(self, reason='Stopped'):
        was_active = self.active
        self.cancel_event.set()
        with self._lock:
            for collection, callback in ((self._held_buttons, self.backend.button),
                                         (self._held_unicode, self.backend.unicode),
                                         (self._held_keys, self.backend.key)):
                for value in tuple(collection):
                    try:
                        callback(value, False)
                    except Exception:
                        pass
                    finally:
                        collection.discard(value)
            self._last_frame = None
        self._stop_ui.emit()
        if was_active:
            self.activeChanged.emit(False)
            self.statusChanged.emit(str(reason)[:300])
            self.stopped.emit(str(reason)[:300])

    def _close_ui(self):
        # A queued stop from an old worker must not unregister a newly started
        # session's emergency key or remove its visible control indicator.
        if self.active:
            return
        self._watch.stop()
        self.hotkey.close()
        for name in ('_border', '_stop_button'):
            widget = getattr(self, name)
            if widget is not None:
                widget.close(); widget.deleteLater(); setattr(self, name, None)


class _MouseInput(ctypes.Structure):
    _fields_ = [('dx', wintypes.LONG), ('dy', wintypes.LONG), ('mouseData', wintypes.DWORD),
                ('dwFlags', wintypes.DWORD), ('time', wintypes.DWORD), ('dwExtraInfo', ctypes.c_size_t)]


class _KeyboardInput(ctypes.Structure):
    _fields_ = [('wVk', wintypes.WORD), ('wScan', wintypes.WORD), ('dwFlags', wintypes.DWORD),
                ('time', wintypes.DWORD), ('dwExtraInfo', ctypes.c_size_t)]


class _InputUnion(ctypes.Union):
    _fields_ = [('mi', _MouseInput), ('ki', _KeyboardInput)]


class _Input(ctypes.Structure):
    _anonymous_ = ('value',)
    _fields_ = [('type', wintypes.DWORD), ('value', _InputUnion)]


class WindowsDesktopBackend:
    """Fixed Win32 bridge. This class never executes a shell or model code."""
    def __init__(self):
        if os.name != 'nt':
            raise DesktopControlError('Desktop control is available on Windows only.')
        self.user32 = ctypes.WinDLL('user32', use_last_error=True)
        self.kernel32 = ctypes.WinDLL('kernel32', use_last_error=True)
        self.user32.SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(_Input), ctypes.c_int]
        self.user32.SendInput.restype = wintypes.UINT
        self.user32.GetForegroundWindow.restype = wintypes.HWND
        self.user32.IsWindowVisible.argtypes = [wintypes.HWND]
        self.user32.IsWindowVisible.restype = wintypes.BOOL
        self.user32.GetAncestor.argtypes = [wintypes.HWND, wintypes.UINT]
        self.user32.GetAncestor.restype = wintypes.HWND
        self.user32.WindowFromPoint.argtypes = [wintypes.POINT]
        self.user32.WindowFromPoint.restype = wintypes.HWND
        self.user32.MonitorFromWindow.argtypes = [wintypes.HWND, wintypes.DWORD]
        self.user32.MonitorFromWindow.restype = wintypes.HANDLE
        self.kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        self.kernel32.OpenProcess.restype = wintypes.HANDLE
        self.kernel32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
        self.kernel32.CloseHandle.argtypes = [wintypes.HANDLE]

    @contextmanager
    def _physical(self):
        switch = getattr(self.user32, 'SetThreadDpiAwarenessContext', None)
        previous = None
        if switch is not None:
            switch.argtypes = [ctypes.c_void_p]; switch.restype = ctypes.c_void_p
            previous = switch(ctypes.c_void_p(-4))
        try:
            yield
        finally:
            if previous is not None:
                switch(previous)

    def _identity(self, hwnd):
        if not self.user32.IsWindow(wintypes.HWND(hwnd)):
            raise DesktopControlError('The selected browser window has closed.')
        pid = wintypes.DWORD()
        self.user32.GetWindowThreadProcessId(wintypes.HWND(hwnd), ctypes.byref(pid))
        handle = self.kernel32.OpenProcess(0x1000, False, pid.value)
        if not handle:
            raise DesktopControlError('The browser process cannot be inspected.')
        try:
            size = wintypes.DWORD(32768); path = ctypes.create_unicode_buffer(size.value)
            if not self.kernel32.QueryFullProcessImageNameW(handle, 0, path, ctypes.byref(size)):
                raise DesktopControlError('The browser executable cannot be identified.')
            executable = path.value
        finally:
            self.kernel32.CloseHandle(handle)
        browser = _BROWSERS.get(Path(executable).name.lower())
        if not browser:
            raise DesktopControlError('Only the selected Chrome, Edge, or Firefox window is supported.')
        text = ctypes.create_unicode_buffer(512)
        self.user32.GetWindowTextW(wintypes.HWND(hwnd), text, len(text))
        return BrowserTarget(int(hwnd), pid.value, executable, browser, text.value)

    def list_targets(self):
        found = []
        callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
        def visit(hwnd, _data):
            if self.user32.IsWindowVisible(hwnd):
                try:
                    target = self._identity(hwnd)
                    if target.title:
                        found.append(target)
                except DesktopControlError:
                    pass
            return True
        callback = callback_type(visit)
        self.user32.EnumWindows(callback, 0)
        return found[:30]

    def foreground_id(self):
        hwnd = self.user32.GetForegroundWindow()
        return int(self.user32.GetAncestor(hwnd, 2) or 0)

    def activate(self, target):
        current = self._identity(target.id)
        if current.pid != target.pid or current.executable.casefold() != target.executable.casefold():
            raise DesktopControlError('The selected browser identity changed.')
        hwnd = wintypes.HWND(target.id)
        if self.user32.IsIconic(hwnd):
            self.user32.ShowWindow(hwnd, 9)
        self.user32.SetForegroundWindow(hwnd)
        if self.foreground_id() != target.id:
            raise DesktopControlError('Bring the selected browser forward, then start control again.')

    def validate_target(self, target, *, point=None):
        current = self._identity(target.id)
        if current.pid != target.pid or current.executable.casefold() != target.executable.casefold():
            raise DesktopControlError('The selected browser identity changed.')
        if self.foreground_id() != target.id:
            raise DesktopControlPaused('Focus left the selected browser; submit a new task to resume.')
        with self._physical():
            rect = wintypes.RECT()
            if not self.user32.GetClientRect(wintypes.HWND(target.id), ctypes.byref(rect)):
                raise DesktopControlError('The browser client bounds are unavailable.')
            origin = wintypes.POINT(rect.left, rect.top)
            self.user32.ClientToScreen(wintypes.HWND(target.id), ctypes.byref(origin))
            bounds = (origin.x, origin.y, origin.x + rect.right - rect.left, origin.y + rect.bottom - rect.top)
            if point is not None:
                x, y = point
                if not bounds[0] <= x < bounds[2] or not bounds[1] <= y < bounds[3]:
                    raise DesktopControlError('The action lies outside the selected browser.')
                hit = self.user32.WindowFromPoint(wintypes.POINT(x, y))
                if not hit or int(self.user32.GetAncestor(hit, 2) or 0) != target.id:
                    raise DesktopControlError('Another window covers the requested browser point.')
        return bounds

    def monitor_for(self, target, screen=None):
        class MonitorInfo(ctypes.Structure):
            _fields_ = [('cbSize', wintypes.DWORD), ('rcMonitor', wintypes.RECT),
                        ('rcWork', wintypes.RECT), ('dwFlags', wintypes.DWORD), ('szDevice', wintypes.WCHAR * 32)]
        with self._physical():
            handle = self.user32.MonitorFromWindow(wintypes.HWND(target.id), 2)
            value = MonitorInfo(); value.cbSize = ctypes.sizeof(value)
            self.user32.GetMonitorInfoW.argtypes = [wintypes.HANDLE, ctypes.POINTER(MonitorInfo)]
            if not self.user32.GetMonitorInfoW(handle, ctypes.byref(value)):
                raise DesktopControlError('The browser monitor is unavailable.')
            name = value.szDevice
            if screen is not None:
                requested = screen.name() if callable(getattr(screen, 'name', None)) else str(screen)
                if requested.casefold() != name.casefold():
                    raise DesktopControlError('Move the selected browser onto the requested monitor first.')
            box = value.rcMonitor
            return DesktopMonitor(name, box.left, box.top, box.right - box.left, box.bottom - box.top)

    def input_serial(self):
        class LastInput(ctypes.Structure):
            _fields_ = [('cbSize', wintypes.UINT), ('dwTime', wintypes.DWORD)]
        value = LastInput(); value.cbSize = ctypes.sizeof(value)
        if not self.user32.GetLastInputInfo(ctypes.byref(value)):
            raise DesktopControlError('User input timing is unavailable.')
        return value.dwTime

    def capture_png(self, monitor, maximum):
        from PIL import Image, ImageGrab
        with self._physical():
            source = ImageGrab.grab(bbox=(monitor.x, monitor.y, monitor.x + monitor.width,
                                         monitor.y + monitor.height), all_screens=True)
        source = source.convert('RGB')
        source.thumbnail((maximum, maximum), Image.Resampling.LANCZOS)
        stream = io.BytesIO(); source.save(stream, format='PNG')
        return stream.getvalue(), source.width, source.height

    def _send(self, value):
        if self.user32.SendInput(1, ctypes.byref(value), ctypes.sizeof(_Input)) != 1:
            raise DesktopControlError('Windows refused browser input; elevated windows are not bypassed.')

    def move(self, x, y):
        with self._physical():
            left, top, width, height = (self.user32.GetSystemMetrics(index) for index in (76, 77, 78, 79))
            if width <= 1 or height <= 1:
                raise DesktopControlError('Virtual desktop bounds are unavailable.')
            native_x = round((x - left) * 65535 / (width - 1))
            native_y = round((y - top) * 65535 / (height - 1))
            self._send(_Input(type=0, mi=_MouseInput(native_x, native_y, 0, 0x0001 | 0x8000 | 0x4000, 0, 0)))

    def button(self, button, down):
        flags = {'left': (0x0002, 0x0004), 'right': (0x0008, 0x0010)}[button]
        self._send(_Input(type=0, mi=_MouseInput(0, 0, 0, flags[0 if down else 1], 0, 0)))

    def scroll(self, delta):
        self._send(_Input(type=0, mi=_MouseInput(0, 0, delta & 0xffffffff, 0x0800, 0, 0)))

    def key(self, key, down):
        values = {'ctrl': 0x11, 'alt': 0x12, 'shift': 0x10, 'enter': 0x0D, 'escape': 0x1B,
                  'tab': 0x09, 'space': 0x20, 'backspace': 0x08, 'delete': 0x2E, 'home': 0x24,
                  'end': 0x23, 'pageup': 0x21, 'pagedown': 0x22, 'left': 0x25, 'right': 0x27, 'up': 0x26, 'down': 0x28}
        vk = values.get(key)
        if vk is None:
            vk = 0x6F + int(key[1:]) if key.startswith('f') and len(key) > 1 else ord(key.upper())
        extended = key in {'delete', 'home', 'end', 'pageup', 'pagedown', 'left', 'right', 'up', 'down'}
        self._send(_Input(type=1, ki=_KeyboardInput(vk, 0, (0 if down else 2) | int(extended), 0, 0)))

    def unicode(self, unit, down):
        self._send(_Input(type=1, ki=_KeyboardInput(0, unit, 4 | (0 if down else 2), 0, 0)))
