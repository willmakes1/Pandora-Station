"""Inference workers are offline even when a backend ignores HF settings."""
from __future__ import annotations

import ipaddress
import os
import socket


def offline_environment() -> dict[str, str]:
    from .config import profile_environment
    env = profile_environment()
    env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", DO_NOT_TRACK="1")
    return env


def enforce_offline() -> None:
    """Install before importing ML libraries. Permit only numeric loopback sockets.

    This is a fail-closed Python networking guard, not an OS security sandbox.
    It also prevents DNS, so model code cannot resolve a download endpoint.
    """
    os.environ.update({key: value for key, value in offline_environment().items()
                       if key.startswith(("HF_", "TRANSFORMERS_")) or key == "DO_NOT_TRACK"})
    if getattr(socket, "_pandora_offline", False):
        return
    connect = socket.socket.connect
    connect_ex = socket.socket.connect_ex
    getaddrinfo = socket.getaddrinfo

    def allowed(address):
        if not isinstance(address, tuple):
            raise OSError("Pandora inference permits loopback networking only.")
        host = address[0]
        if host == "localhost":
            return
        try:
            if ipaddress.ip_address(host).is_loopback:
                return
        except ValueError:
            pass
        raise OSError("Offline inference blocked external network access: " + str(host))

    def guarded_connect(sock, address):
        allowed(address)
        return connect(sock, address)

    def guarded_connect_ex(sock, address):
        allowed(address)
        return connect_ex(sock, address)

    def guarded_getaddrinfo(host, *args, **kwargs):
        allowed((host, 0))
        return getaddrinfo(host, *args, **kwargs)

    socket.socket.connect = guarded_connect
    socket.socket.connect_ex = guarded_connect_ex
    socket.getaddrinfo = guarded_getaddrinfo
    socket._pandora_offline = True
