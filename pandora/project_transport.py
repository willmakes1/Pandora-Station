"""Duplex preview relay over the existing authenticated guest transport."""
from __future__ import annotations

import socket
import threading


def relay_preview(connection, incoming, outgoing):
    """A caller-validated socket; never interpret a client-supplied path or URL.

    The bootstrap is one JSON line, followed only by HTTP/WebSocket bytes.
    read1 preserves bytes already buffered after the request line. The upload
    thread is daemonized because each worker invocation owns one connection.
    """
    outgoing.write(b'{"ok":true}\n')
    outgoing.flush()

    def upload():
        try:
            read = getattr(incoming, 'read1', incoming.read)
            while chunk := read(65536):
                connection.sendall(chunk)
        except (OSError, ValueError):
            pass
        finally:
            try:
                connection.shutdown(socket.SHUT_WR)
            except OSError:
                pass

    thread = threading.Thread(target=upload, name='project-preview-upload', daemon=True)
    thread.start()
    try:
        while chunk := connection.recv(65536):
            outgoing.write(chunk)
            outgoing.flush()
    except (OSError, ValueError):
        # Once streaming starts, JSON error text would corrupt HTTP or a frame.
        pass
    finally:
        try:
            connection.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        connection.close()

