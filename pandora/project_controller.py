"""Single-script Python visual session. Executed only in a separate guest sandbox.

Provide step(bgr, state) -> dict, or run(session) -> dict. All output remains
untrusted. Only the outer broker has access to the target display and controls.
"""
import json
import struct
import sys


def _read(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise EOFError('Preview session ended.')
    return data


class Session:
    """Local BGR frames and short, self-releasing input batches."""

    def __init__(self, reader, writer):
        self._reader, self._writer = reader, writer
        self.state = {}
        self._frame = None

    def _receive(self):
        import numpy as np
        length, = struct.unpack('!I', _read(self._reader, 4))
        meta = json.loads(_read(self._reader, length))
        png_size = meta.pop('png_size', None)
        self.state.update(meta)
        if png_size is not None:
            import cv2
            data = np.frombuffer(_read(self._reader, png_size), np.uint8)
            self._frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
            if self._frame is None:
                raise ValueError('Invalid browser frame.')
            return
        pixels = _read(self._reader, 1280 * 800 * 4)
        self._frame = np.frombuffer(pixels, np.uint8).reshape(800, 1280, 4)[:, :, :3].copy()

    def capture(self):
        """Latest frame. Advance with act([]) to sample again without input."""
        return self._frame.copy()

    def _send(self, value):
        encoded = json.dumps(value, allow_nan=False, separators=(',', ':')).encode()
        if len(encoded) > 16384:
            raise ValueError('Use small command records, without frame data.')
        self._writer.write(struct.pack('!I', len(encoded)) + encoded)
        self._writer.flush()

    def act(self, actions, **annotations):
        """Apply a validated batch, then return the next frame."""
        self._send(dict(annotations, actions=actions))
        self._receive()
        return self._frame

    def press(self, key, duration_ms=80):
        return self.act([dict(type='key', key=key, duration_ms=duration_ms)])

    def move(self, x, y):
        return self.act([dict(type='move', x=x, y=y)])

    def click(self, x, y, button=1):
        return self.act([dict(type='click', x=x, y=y, button=button)])

    def wait(self, duration_ms=0):
        return self.act([dict(type='wait', duration_ms=duration_ms)])

    def release_all(self):
        """No held state exists between calls. The display releases every action."""
        return self.capture()

    def drive(self, program):
        if callable(program.get('step')):
            while True:
                answer = program['step'](self._frame, self.state)
                if not isinstance(answer, dict):
                    raise TypeError('step must return a command dict.')
                self._send(answer)
                if answer.get('stop'):
                    return
                self._receive()
        elif callable(program.get('run')):
            result = program['run'](self)
            if result is None:
                result = {'stop': 'uncertain'}
            if not isinstance(result, dict) or not result.get('stop'):
                raise ValueError('run must return a dict with stop.')
            self._send(result)
        else:
            raise ValueError('Provide step(frame, state) or run(session).')


def _main():
    # -I, read-only trusted imports, private namespace. No control socket,
    # app filesystem, VM credentials or inherited display in this process.
    sys.path[:0] = ['/', '/skills']
    import project_runner
    project_runner.restrict_syscalls()
    import random
    import runpy
    import numpy as np
    writer = sys.stdout.buffer
    sys.stdout = sys.stderr
    session = Session(sys.stdin.buffer, writer)
    seed = int(sys.argv[1])
    random.seed(seed)
    np.random.seed(seed)
    import cv2
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed & 0x7fffffff)
    try:
        program = runpy.run_path('/controller.py', run_name='__controller__')
        session._send({'ready': True})
        session._receive()
        session.drive(program)
    except (BrokenPipeError, EOFError):
        return
    except BaseException as exc:
        # Line number and a short reason only. Never send a script or traceback.
        tb = exc.__traceback__
        line = getattr(exc, 'lineno', None)
        while tb:
            if tb.tb_frame.f_code.co_filename == '/controller.py':
                line = tb.tb_lineno
            tb = tb.tb_next
        location = f' line {line}' if line else ''
        session._send({'error': f'{type(exc).__name__}{location}: {str(exc)[:220]}'})


if __name__ == '__main__':
    _main()
