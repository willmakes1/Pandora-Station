"""Owned child lifetime containment, not an OS permissions sandbox.

POSIX callers must launch with start_new_session=True. Process groups provide
explicit shutdown, not Windows job-handle cleanup on an abrupt parent crash.
"""
import ctypes
from ctypes import wintypes
import os
import time
import signal


class OwnedProcessJob:
    """Closing this non-inherited handle kills only the assigned child tree."""
    def __init__(self, process, *, memory_bytes=None):
        self.handle = None
        self.process_group = None
        self.process = process
        if memory_bytes is not None and (type(memory_bytes) is not int or memory_bytes <= 0):
            raise ValueError('memory_bytes must be a positive integer or None.')
        if os.name != 'nt':
            if memory_bytes is not None:
                raise RuntimeError('A POSIX process group cannot enforce a job-wide memory limit.')
            try:
                group = os.getpgid(process.pid)
            except ProcessLookupError:
                return  # Child already exited; never target a reused or unrelated group.
            if group != process.pid or group == os.getpgrp():
                raise RuntimeError('Owned POSIX workers must be launched in a new session.')
            self.process_group = group
            return
        class Basic(ctypes.Structure):
            _fields_ = [('process_time', ctypes.c_longlong), ('job_time', ctypes.c_longlong),
                ('flags', wintypes.DWORD), ('min_working', ctypes.c_size_t), ('max_working', ctypes.c_size_t),
                ('active_processes', wintypes.DWORD), ('affinity', ctypes.c_size_t),
                ('priority', wintypes.DWORD), ('scheduling', wintypes.DWORD)]
        class IO(ctypes.Structure):
            _fields_ = [(name, ctypes.c_ulonglong) for name in ('read_ops','write_ops','other_ops','read_bytes','write_bytes','other_bytes')]
        class Extended(ctypes.Structure):
            _fields_ = [('basic', Basic), ('io', IO), ('process_memory', ctypes.c_size_t),
                ('job_memory', ctypes.c_size_t), ('peak_process_memory', ctypes.c_size_t), ('peak_job_memory', ctypes.c_size_t)]
        api = ctypes.WinDLL('kernel32', use_last_error=True)
        api.CreateJobObjectW.argtypes, api.CreateJobObjectW.restype = [ctypes.c_void_p, wintypes.LPCWSTR], wintypes.HANDLE
        api.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        api.SetInformationJobObject.restype = wintypes.BOOL
        api.AssignProcessToJobObject.argtypes, api.AssignProcessToJobObject.restype = [wintypes.HANDLE, wintypes.HANDLE], wintypes.BOOL
        api.CloseHandle.argtypes, api.CloseHandle.restype = [wintypes.HANDLE], wintypes.BOOL
        self.api = api
        handle = api.CreateJobObjectW(None, None)
        if not handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limits = Extended(); limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            if memory_bytes is not None:
                limits.basic.flags |= 0x300  # process and whole-job committed memory
                limits.process_memory = limits.job_memory = memory_bytes
            if not api.SetInformationJobObject(handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
                raise ctypes.WinError(ctypes.get_last_error())
            if not api.AssignProcessToJobObject(handle, wintypes.HANDLE(int(process._handle))):
                raise ctypes.WinError(ctypes.get_last_error())
            self.handle = handle
        finally:
            if self.handle is None:
                api.CloseHandle(handle)

    def close(self, *, wait_timeout=None):
        """Kill the owned tree; optionally wait for every descendant to exit.

        Closing a Windows job requests termination asynchronously. A caller
        deleting native logs/configuration must wait for the tree, not merely
        wait for the Python front-end process, before removing those files.
        """
        if wait_timeout is not None and (isinstance(wait_timeout, bool) or not isinstance(wait_timeout, (int, float)) or wait_timeout <= 0):
            raise ValueError('wait_timeout must be a positive number or None.')
        group, self.process_group = self.process_group, None
        if group is not None:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass
            if wait_timeout is not None:
                self.process.wait(timeout=wait_timeout)
            return
        handle, self.handle = self.handle, None
        if handle is not None:
            try:
                if wait_timeout is not None:
                    class Accounting(ctypes.Structure):
                        _fields_ = [(name, ctypes.c_longlong) for name in
                            ('user_time', 'kernel_time', 'period_user', 'period_kernel')] + [
                            (name, wintypes.DWORD) for name in
                            ('faults', 'total_processes', 'active_processes', 'terminated_processes')]
                    self.api.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
                    self.api.TerminateJobObject.restype = wintypes.BOOL
                    self.api.QueryInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int,
                        ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p]
                    self.api.QueryInformationJobObject.restype = wintypes.BOOL
                    if not self.api.TerminateJobObject(handle, 0):
                        raise ctypes.WinError(ctypes.get_last_error())
                    deadline = time.monotonic() + wait_timeout
                    while True:
                        accounting = Accounting()
                        if not self.api.QueryInformationJobObject(handle, 1, ctypes.byref(accounting),
                                ctypes.sizeof(accounting), None):
                            raise ctypes.WinError(ctypes.get_last_error())
                        if accounting.active_processes == 0:
                            break
                        if time.monotonic() >= deadline:
                            raise TimeoutError('Owned native process tree did not finish shutting down.')
                        time.sleep(.02)
            finally:
                self.api.CloseHandle(handle)

