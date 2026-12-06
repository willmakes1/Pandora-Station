"""Fixed slicer launcher. No user Python is executed through this entrypoint."""
import ctypes
import json
import os
import sys

sys.path.insert(0, '/skills')
from slicer_backend import execute, PREFIX


def restrict():
    # Native slicer startup needs exec/thread/process creation. Retain bwrap's
    # isolated network and filesystem; deny network sockets and kernel controls.
    seccomp = ctypes.CDLL('libseccomp.so.2')
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x7FFF0000)
    if not context:
        raise RuntimeError('Cannot initialize slicer syscall policy')
    try:
        for name in ('socket', 'socketpair', 'mount', 'umount2', 'pivot_root', 'unshare', 'setns', 'ptrace',
                     'process_vm_readv', 'process_vm_writev', 'bpf', 'perf_event_open', 'keyctl', 'add_key',
                     'request_key', 'reboot', 'kexec_load', 'open_by_handle_at', 'userfaultfd'):
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(context, 0x00050001, number, 0):
                raise RuntimeError('Cannot constrain slicer syscall ' + name)
        if seccomp.seccomp_load(context):
            raise RuntimeError('Cannot activate slicer syscall policy')
    finally:
        seccomp.seccomp_release(context)


if __name__ == '__main__':
    descriptor = int(sys.argv[1])
    os.write(descriptor, b'{"files":{}}')
    os.close(descriptor)
    try:
        restrict()
        value = execute(json.loads(sys.argv[2]))
    except Exception as exc:
        value = {'ok': False, 'error': str(exc), 'physical_print_verified': False, 'printer_dispatched': False}
    print(PREFIX + json.dumps(value, separators=(',', ':')), flush=True)
