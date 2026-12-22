"""Short native interactions on the private 1280x800 Xvfb inside project_runner.

Only the namespace-local X socket is reachable. A small, fixed X11/XTEST
client avoids a subprocess per frame and Xlib's process-fatal I/O handler
if the display exits. No VNC connection or host window is required.
"""
from __future__ import annotations

import base64
from contextlib import contextmanager
import hashlib
import socket
import struct
import threading
import time
import zlib


WIDTH, HEIGHT = 1280, 800
MAX_ACTIONS, MAX_DURATION_MS = 32, 6000
_BUSY = threading.Lock()
_FIELDS = {
    'key': {'key', 'duration_ms'}, 'wait': {'duration_ms'}, 'move': {'x', 'y'},
    'click': {'x', 'y', 'button', 'duration_ms'}, 'scroll': {'delta', 'x', 'y'},
    'drag': {'x', 'y', 'to_x', 'to_y', 'button', 'duration_ms'},
}
_DEFAULT_MS = {'key': 80, 'click': 60, 'drag': 250}
_KEYSYMS = {
    'space': 32, 'tab': 0xff09, 'backspace': 0xff08, 'enter': 0xff0d, 'return': 0xff0d,
    'esc': 0xff1b, 'escape': 0xff1b, 'delete': 0xffff, 'insert': 0xff63, 'shift': 0xffe1,
    'ctrl': 0xffe3, 'control': 0xffe3, 'alt': 0xffe9, 'super': 0xffeb,
    **{name: 0xff50 + i for i, name in enumerate(
        ('home', 'left', 'up', 'right', 'down', 'pageup', 'pagedown', 'end'))},
    **{'f' + str(i): 0xffbd + i for i in range(1, 13)},
    **{s: ord(s) for s in "abcdefghijklmnopqrstuvwxyz0123456789-=[]\\;',./`"},
}


def _chord(key):
    names = key.lower().split('+') if isinstance(key, str) and key.isascii() and len(key) <= 48 else []
    if not 1 <= len(names) <= 4 or any(name not in _KEYSYMS for name in names):
        raise ValueError('Use a named key or chord of up to four keys, e.g. left, space or ctrl+s.')
    values = [_KEYSYMS[name] for name in names]
    if len(set(values)) != len(values):
        raise ValueError('A chord must use distinct keys.')
    return values


def validate_actions(actions):
    """Validate the entire batch before any interaction, including all timing."""
    if not isinstance(actions, list) or len(actions) > MAX_ACTIONS:
        raise ValueError(f'Provide a list of at most {MAX_ACTIONS} display actions.')
    total = 0
    result = []
    for index, item in enumerate(actions):
        kind = item.get('type') if isinstance(item, dict) else None
        if not isinstance(kind, str) or kind not in _FIELDS or set(item) - _FIELDS[kind] - {'type'}:
            raise ValueError(f'Invalid action type or unexpected field at actions[{index}].')
        action = dict(item)

        def integer(name, low, high):
            value = action.get(name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f'actions[{index}].{name} must be an integer in {low}..{high}.')
            return value

        if kind == 'key':
            _chord(action.get('key'))
        if kind in ('click', 'drag', 'move') or 'x' in action or 'y' in action:
            integer('x', 0, WIDTH - 1)
            integer('y', 0, HEIGHT - 1)
        if kind == 'drag':
            integer('to_x', 0, WIDTH - 1)
            integer('to_y', 0, HEIGHT - 1)
        if kind in ('click', 'drag'):
            action.setdefault('button', 1)
            integer('button', 1, 3)
        if kind == 'scroll' and not integer('delta', -10, 10):
            raise ValueError('Scroll delta must be nonzero. Positive scrolls up.')
        if kind in _DEFAULT_MS:
            action.setdefault('duration_ms', _DEFAULT_MS[kind])
        if 'duration_ms' in _FIELDS[kind]:
            total += integer('duration_ms', 0, MAX_DURATION_MS)
        result.append(action)
    if total > MAX_DURATION_MS:
        raise ValueError(f'Use a checkpoint after at most {MAX_DURATION_MS} ms of scripted input.')
    return result


def _png(width, height, bgrx):
    def chunk(tag, payload):
        return struct.pack('!I', len(payload)) + tag + payload + struct.pack('!I', zlib.crc32(tag + payload))

    rgb = bytearray(width * height * 3)
    for channel in range(3):
        rgb[channel::3] = bgrx[2 - channel::4]
    stride = width * 3
    rows = b''.join(b'\0' + rgb[i:i + stride] for i in range(0, len(rgb), stride))
    header = struct.pack('!IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', header)
            + chunk(b'IDAT', zlib.compress(rows, 1)) + chunk(b'IEND', b''))


class _Display:
    """Fixed little-endian X11 requests. Xvfb uses depth 24 with 32-bit BGRX storage."""

    def __init__(self, sock):
        self.sock = sock
        self.send = sock.sendall
        self.send(struct.pack('<BxHHHHH', ord('l'), 11, 0, 0, 0, 0))
        status, _, _, units = struct.unpack('<BxHHH', self.read(8))
        if status != 1:
            raise OSError('Private display rejected the X11 handshake.')
        setup = self.read(units * 4)
        vendor_len = struct.unpack_from('<H', setup, 16)[0]
        screen = 32 + ((vendor_len + 3) & ~3) + 8 * setup[21]
        self.root, width, height = struct.unpack_from('<I16xHH', setup, screen)
        if setup[22] or (width, height, setup[screen + 38]) != (WIDTH, HEIGHT, 24):
            raise OSError('Unexpected private display geometry or pixel format.')
        self.key_min, self.key_max = setup[26:28]

    def read(self, size):
        data = bytearray(size)
        remaining = memoryview(data)
        while remaining:
            count = self.sock.recv_into(remaining)
            if not count:
                raise OSError('Private display disconnected.')
            remaining = remaining[count:]
        return data

    def query(self, packet):
        self.send(packet)
        # Xvfb can broadcast MappingNotify when the first key is pressed.
        # It precedes the actual reply and is delivered even without subscriptions.
        for _ in range(32):
            header = self.read(32)
            if header[0] != 34:
                break
        if header[0] != 1:
            raise OSError(f'Unexpected X11 response ({header[0]}, {header[1]}).')
        size = struct.unpack_from('<I', header, 4)[0] * 4
        if size > WIDTH * HEIGHT * 4:
            raise OSError('Oversized private display reply.')
        return header, self.read(size)

    def has_window(self):
        # QueryTree returns siblings in stacking order. Ignore tiny clipboard
        # helper windows, hidden windows and invisible InputOnly event targets.
        header, children = self.query(struct.pack('<BxHI', 15, 2, self.root))
        count = struct.unpack_from('<H', header, 16)[0]
        if len(children) != 4 * count:
            return False
        for (window,) in reversed(list(struct.iter_unpack('<I', children[-64 * 4:]))):
            attrs, _ = self.query(struct.pack('<BxHI', 3, 2, window))  # GetWindowAttributes
            if attrs[26] != 2 or struct.unpack_from('<H', attrs, 12)[0] != 1:
                continue
            geometry, _ = self.query(struct.pack('<BxHI', 14, 2, window))  # GetGeometry
            x, y, width, height = struct.unpack_from('<hhHH', geometry, 12)
            if (width >= 16 and height >= 16 and x < WIDTH and y < HEIGHT
                    and x + width > 0 and y + height > 0):
                return True
        return False

    def pixels(self):
        # GetImage, ZPixmap, all planes. The root includes the app's visible children.
        header, pixels = self.query(struct.pack('<BBHIhhHHI', 73, 2, 5, self.root, 0, 0, WIDTH, HEIGHT, 0xffffffff))
        if header[1] != 24 or len(pixels) != WIDTH * HEIGHT * 4:
            raise OSError('Incomplete or invalid private display frame.')
        return pixels

    def image(self):
        return _png(WIDTH, HEIGHT, self.pixels())

    def prepare(self, actions):
        if not any(a['type'] != 'wait' for a in actions):
            return
        # QueryExtension, then resolve every requested key against the current display layout.
        reply, _ = self.query(struct.pack('<BxHHxx5sxxx', 98, 4, 5, b'XTEST'))
        if not reply[8]:
            raise OSError('XTEST input unavailable on private display.')
        self.xtest = reply[9]
        needed = {symbol for a in actions if a['type'] == 'key' for symbol in _chord(a['key'])}
        if needed:
            count = self.key_max - self.key_min + 1
            reply, mapping = self.query(struct.pack('<BxHBBxx', 101, 2, self.key_min, count))
            stride = reply[1] * 4
            if not stride or len(mapping) != stride * count:
                raise OSError('Invalid private keyboard map.')
            self.codes = {struct.unpack_from('<I', mapping, i * stride)[0]: self.key_min + i
                          for i in reversed(range(count))}
            if needed.difference(self.codes):
                raise ValueError('Key unavailable on the private keyboard layout.')

    def event(self, event_type, detail=0, x=0, y=0):
        # XTEST FakeInput accepts core events 2/3 (key), 4/5 (button), 6 (absolute motion).
        self.send(struct.pack('<BBHBB6xI8xhh8x', self.xtest, 2, 9, event_type, detail, self.root, x, y))

    def sync(self):
        self.query(struct.pack('<BxH', 43, 1))  # GetInputFocus round trip catches asynchronous input errors.


@contextmanager
def _connect():
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
        sock.settimeout(2)
        sock.connect('/tmp/.X11-unix/X99')
        yield _Display(sock)


def display_ready():
    try:
        with _connect():
            return True
    except (OSError, IndexError, struct.error):
        return False


def display_window_ready():
    """True only if the private display has a visible application-sized window."""
    try:
        with _connect() as display:
            return display.has_window()
    except (OSError, IndexError, struct.error):
        return False


def _check(cancelled):
    if cancelled is not None and cancelled():
        raise InterruptedError('Display interaction interrupted.')


def _perform(display, action, cancelled):
    kind = action['type']
    duration = action.get('duration_ms', 0) / 1000
    if 'x' in action:
        display.event(6, 0, action['x'], action['y'])
    if kind == 'scroll':
        button = 4 if action['delta'] > 0 else 5
        for _ in range(abs(action['delta'])):
            _check(cancelled)
            display.event(4, button)
            display.event(5, button)
        return
    pressed = []
    try:
        if kind == 'key':
            for symbol in _chord(action['key']):
                code = display.codes[symbol]
                display.event(2, code)
                pressed.append((3, code))
        if kind in ('click', 'drag'):
            display.event(4, action['button'])
            pressed.append((5, action['button']))
        start = time.monotonic()
        while True:
            _check(cancelled)
            elapsed = time.monotonic() - start
            if kind == 'drag':
                fraction = min(elapsed / duration, 1) if duration else 1
                display.event(6, 0, *(round(action[k] + (action['to_' + k] - action[k]) * fraction)
                                      for k in ('x', 'y')))
            if elapsed >= duration:
                break
            time.sleep(min(.02, duration - elapsed))
    finally:
        for event in reversed(pressed):
            display.event(*event)


def display_request(request, cancelled=None, *, raw=False):
    """Return a receipt for a whole batch, including its executed prefix on interruption."""
    result = {'ok': False, 'executed': 0, 'width': WIDTH, 'height': HEIGHT}
    if not _BUSY.acquire(blocking=False):
        return dict(result, error='Another display interaction is active.')
    started = False
    try:
        if not isinstance(request, dict) or set(request) - {'actions', 'capture'}:
            raise ValueError('Expected actions and/or capture.')
        capture = request.get('capture', True)
        actions = validate_actions(request.get('actions', []))
        if type(capture) is not bool or not (capture or actions):
            raise ValueError('Use capture=true or supply actions.')
        with _connect() as display:
            display.prepare(actions)
            for action in actions:
                _check(cancelled)
                started |= action['type'] != 'wait'
                try:
                    _perform(display, action, cancelled)
                finally:
                    # On takeover, flush the corresponding key/button releases
                    # before the client disconnects and another batch starts.
                    display.sync()
                result['executed'] += 1
            _check(cancelled)
            if capture and raw:
                result['pixels'] = display.pixels()
            elif capture:
                png = display.image()
                result.update(png_base64=base64.b64encode(png).decode('ascii'),
                              sha256=hashlib.sha256(png).hexdigest())
        result['ok'] = True
    except (ValueError, OSError, struct.error, IndexError) as exc:
        result.update(error=str(exc)[:240], uncertain=started)
    finally:
        _BUSY.release()
    return result
