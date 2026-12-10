"""Select the secondary Windows GPU for the avatar, with a software fallback.

DXGI adapter numbers are deliberately enumerated here, never confused with CUDA
device numbers. No registry or driver settings are changed.
"""
import os
import sys


def windows_adapters():
    if sys.platform != 'win32':
        return []
    import ctypes as C
    from ctypes import wintypes as W
    from uuid import UUID

    class LUID(C.Structure):
        _fields_ = [('low', W.DWORD), ('high', W.LONG)]

    class Desc(C.Structure):
        _fields_ = [('description', W.WCHAR * 128), ('vendor', W.UINT),
                    ('device', W.UINT), ('subsystem', W.UINT), ('revision', W.UINT),
                    ('video_memory', C.c_size_t), ('system_memory', C.c_size_t),
                    ('shared_memory', C.c_size_t), ('luid', LUID), ('flags', W.UINT)]

    def method(pointer, index, result, *args):
        table = C.cast(pointer, C.POINTER(C.POINTER(C.c_void_p))).contents
        return C.WINFUNCTYPE(result, C.c_void_p, *args)(table[index])

    factory = C.c_void_p()
    iid = (C.c_ubyte * 16).from_buffer_copy(UUID('770aae78-f26f-4dba-a829-253c83d1b387').bytes_le)
    create = C.WinDLL('dxgi').CreateDXGIFactory1
    create.argtypes = [C.c_void_p, C.POINTER(C.c_void_p)]
    create.restype = W.LONG
    if create(C.byref(iid), C.byref(factory)) < 0:
        return []
    rows = []
    try:
        for index in range(16):
            adapter = C.c_void_p()
            if method(factory, 12, W.LONG, W.UINT, C.POINTER(C.c_void_p))(factory, index, C.byref(adapter)) < 0:
                break
            try:
                desc = Desc()
                if method(adapter, 10, W.LONG, C.POINTER(Desc))(adapter, C.byref(desc)) >= 0:
                    rows.append(dict(index=index, name=desc.description, video_memory=desc.video_memory,
                                     software=bool(desc.flags & 2)))
            finally:
                method(adapter, 2, W.ULONG)(adapter)
    finally:
        method(factory, 2, W.ULONG)(factory)
    return rows


def configure_environment(env=None, adapters=None):
    env = os.environ if env is None else env
    mode = env.get('PANDORA_AVATAR_RENDERER', 'auto').casefold()
    if sys.platform != 'win32':
        # Let Qt/Chromium select Metal on macOS (or the native Linux backend).
        # Direct3D and Windows ANGLE flags prevent the avatar from rendering.
        # Headless QPA plugins cannot provide a native Metal window surface.
        # Configure BOTH compositors before QApplication/WebEngine starts;
        # Chromium's automatic GPU fallback can crash on offscreen Apple Silicon.
        headless = env.get('QT_QPA_PLATFORM', '').split(':', 1)[0].casefold() in {'offscreen', 'minimal'}
        software = mode == 'software' or headless
        if software:
            env.setdefault('QSG_RHI_PREFER_SOFTWARE_RENDERER', '1')
            env['QT_QUICK_BACKEND'] = 'software'
            flags = env.get('QTWEBENGINE_CHROMIUM_FLAGS', '').split()
            if '--disable-gpu' not in flags:
                flags.append('--disable-gpu')
            env['QTWEBENGINE_CHROMIUM_FLAGS'] = ' '.join(flags)
        return dict(mode='software' if software else 'native', adapter=None, name=None)
    rows = []
    if mode != 'software':
        try:
            rows = windows_adapters() if adapters is None else adapters
        except (OSError, ValueError, AttributeError):
            rows = []
    # The dedicated secondary card leaves the reasoner's RTX 3060 untouched.
    selected = next((row for row in rows if not row['software'] and '1660' in row['name']), None)
    software = (mode == 'software' or env.get('QSG_RHI_PREFER_SOFTWARE_RENDERER') == '1'
                or selected is None and 'QT_D3D_ADAPTER_INDEX' not in env)
    flags = env.get('QTWEBENGINE_CHROMIUM_FLAGS', '')
    for key, value in (('--use-gl=', 'angle'), ('--use-angle=', 'd3d11')):
        if key not in flags:
            flags += ' ' + key + value
    if software:
        env['QSG_RHI_PREFER_SOFTWARE_RENDERER'] = '1'
        for flag in ('--ignore-gpu-blocklist', '--disable-gpu-compositing'):
            if flag not in flags:
                flags += ' ' + flag
    else:
        env.setdefault('QSG_RHI_PREFER_SOFTWARE_RENDERER', '0')
        if selected is not None:
            env.setdefault('QT_D3D_ADAPTER_INDEX', str(selected['index']))
    env['QTWEBENGINE_CHROMIUM_FLAGS'] = flags.strip()
    env.setdefault('QSG_RHI_BACKEND', 'd3d11')
    if env.get('QT_QUICK_BACKEND') == 'software':
        env.pop('QT_QUICK_BACKEND')
    return dict(mode='software' if software else 'gpu', adapter=env.get('QT_D3D_ADAPTER_INDEX'),
                name=selected['name'] if selected and not software else None)
