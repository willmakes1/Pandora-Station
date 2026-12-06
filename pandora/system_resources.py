"""Small read-only Windows resource snapshot, without optional packages."""
from __future__ import annotations

import ctypes
import os
import struct


def _physical_cores(data):
    """Count PROCESSOR_RELATIONSHIP records; never guess from SMT ratios."""
    offset, count = 0, 0
    while offset < len(data):
        if len(data) - offset < 8:
            raise ValueError('Incomplete processor topology header.')
        relationship, size = struct.unpack_from('<II', data, offset)
        if size < 8 or offset + size > len(data):
            raise ValueError('Invalid processor topology size.')
        count += relationship == 0  # RelationProcessorCore
        offset += size
    return count or None


def windows_resources():
    """Unavailable fields remain None. No subprocess, WMI or GPU initialization."""
    result = {'physical_cores': None, 'total_bytes': None,
              'available_bytes_at_capture': None, 'host_process_cpu_affinity': None}
    if os.name != 'nt':
        return result
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)

    class MemoryStatus(ctypes.Structure):
        _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32)] + [
            (name, ctypes.c_uint64) for name in ('total', 'available', 'page_total', 'page_available',
                                               'virtual_total', 'virtual_available', 'extended')]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    memory = kernel.GlobalMemoryStatusEx
    memory.argtypes = [ctypes.POINTER(MemoryStatus)]
    memory.restype = ctypes.c_int
    if memory(ctypes.byref(status)):
        result.update(total_bytes=status.total, available_bytes_at_capture=status.available)

    topology = kernel.GetLogicalProcessorInformationEx
    topology.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
    topology.restype = ctypes.c_int
    length = ctypes.c_uint32()
    topology(0, None, ctypes.byref(length))
    if 8 <= length.value <= 1024 * 1024:
        buffer = ctypes.create_string_buffer(length.value)
        if topology(0, buffer, ctypes.byref(length)):
            try:
                result['physical_cores'] = _physical_cores(buffer.raw[:length.value])
            except ValueError:
                pass

    current = kernel.GetCurrentProcess
    current.argtypes = []
    current.restype = ctypes.c_void_p
    affinity = kernel.GetProcessAffinityMask
    affinity.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    affinity.restype = ctypes.c_int
    process_mask, system_mask = ctypes.c_size_t(), ctypes.c_size_t()
    if affinity(current(), ctypes.byref(process_mask), ctypes.byref(system_mask)):
        result['host_process_cpu_affinity'] = [i for i in range(ctypes.sizeof(process_mask) * 8)
                                              if process_mask.value & (1 << i)]
    return result
