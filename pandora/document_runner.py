"""Fixed document launcher; never imports or executes workspace Python."""
from __future__ import annotations

import ctypes
import json
import os
from pathlib import Path
import shutil
import sys


def restrict():
    """Permit local office IPC/processes while denying all network sockets."""
    seccomp = ctypes.CDLL('libseccomp.so.2', use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]

    class Comparison(ctypes.Structure):
        _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_uint),
                    ('mask', ctypes.c_uint64), ('value', ctypes.c_uint64)]

    seccomp.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                              ctypes.c_uint, ctypes.POINTER(Comparison)]
    context = seccomp.seccomp_init(0x7FFF0000)
    if not context:
        raise RuntimeError('Cannot initialize document syscall policy')
    try:
        for name in ('socket', 'socketpair'):
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            # SCMP_CMP_NE: only AF_UNIX (1), needed by UNO's private pipe.
            comparison = Comparison(0, 1, 1, 0)
            if number < 0 or seccomp.seccomp_rule_add_array(context, 0x00050001, number, 1, ctypes.byref(comparison)):
                raise RuntimeError('Cannot restrict document IPC to local sockets')
        for name in ('mount', 'umount2', 'pivot_root', 'unshare', 'setns', 'ptrace',
                     'process_vm_readv', 'process_vm_writev', 'bpf', 'perf_event_open',
                     'keyctl', 'add_key', 'request_key', 'reboot', 'kexec_load',
                     'open_by_handle_at', 'userfaultfd'):
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(context, 0x00050001, number, 0):
                raise RuntimeError('Cannot constrain document syscall ' + name)
        if seccomp.seccomp_load(context):
            raise RuntimeError('Cannot activate document syscall policy')
    finally:
        seccomp.seccomp_release(context)


def main():
    # -I and this fixed search path keep /work out of trusted module resolution.
    sys.path.insert(0, '/skills')
    from harley_documents import PREFIX, invoke
    descriptor = int(sys.argv[1])
    os.write(descriptor, b'{"files":{}}')
    os.close(descriptor)
    try:
        for item in Path('/input').iterdir():
            destination = Path('/work') / item.name
            if item.is_dir():
                shutil.copytree(item, destination)
            else:
                shutil.copyfile(item, destination)
        restrict()
        value = invoke(json.loads(sys.argv[2]))
    except Exception as exc:
        value = {'ok': False, 'source': 'pandora.documents', 'error': str(exc)[:1500],
                 'correctness_verified': False}
    print(PREFIX + json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')), flush=True)
    return 0 if value.get('ok') is True else 1


if __name__ == '__main__':
    raise SystemExit(main())
