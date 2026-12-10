"""Fixed in-namespace runner. Its artifact export remains untrusted input.

Only the outside executor may attest process exit, input hashes, or persistence.
This file must be installed root-owned; model-authored Python runs only /work.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import runpy
import shutil
import site
import stat
import sys
import traceback
import uuid

MAX_WORKSPACE_BYTES = 16 * 1024**2
MAX_FILE_BYTES = MAX_WORKSPACE_BYTES


def restrict_syscalls(*, blender=False):
    seccomp = ctypes.CDLL("libseccomp.so.2", use_errno=True)
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]
    context = seccomp.seccomp_init(0x7FFF0000)  # Allow; deny capability-bearing calls below.
    if not context:
        raise RuntimeError("Cannot initialize the syscall boundary")
    try:
        if blender:
            # Apply to native threads Blender started before our Python entry.
            seccomp.seccomp_attr_set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32]
            if seccomp.seccomp_attr_set(context, 4, 1):  # SCMP_FLTATR_CTL_TSYNC
                raise RuntimeError("Cannot synchronize the Blender syscall boundary")
            class Comparison(ctypes.Structure):
                _fields_ = [("arg",ctypes.c_uint),("op",ctypes.c_uint),("mask",ctypes.c_uint64),("value",ctypes.c_uint64)]
            seccomp.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int,
                                                        ctypes.c_uint, ctypes.POINTER(Comparison)]
            clone = seccomp.seccomp_syscall_resolve_name(b"clone")
            flags = Comparison(0, 7, 0x10000, 0)  # x86_64/aarch64: reject clone without CLONE_THREAD.
            if clone < 0 or seccomp.seccomp_rule_add_array(context, 0x00050001, clone, 1, ctypes.byref(flags)):
                raise RuntimeError("Cannot restrict Blender to threads")
            clone3 = seccomp.seccomp_syscall_resolve_name(b"clone3")
            if clone3 >= 0 and seccomp.seccomp_rule_add(context, 0x00050026, clone3, 0):  # ENOSYS: pthread fallback.
                raise RuntimeError("Cannot constrain native thread creation")
        for name in ("execve", "execveat", "fork", "vfork", *( () if blender else ("clone", "clone3")),
                     "socket", "socketpair",
                     "mount", "umount2", "pivot_root", "unshare", "setns", "ptrace", "process_vm_readv",
                     "process_vm_writev", "bpf", "perf_event_open", "keyctl", "add_key", "request_key",
                     "reboot", "kexec_load", "open_by_handle_at", "userfaultfd"):
            number = seccomp.seccomp_syscall_resolve_name(name.encode())
            if number >= 0 and seccomp.seccomp_rule_add(context, 0x00050001, number, 0):  # EPERM
                raise RuntimeError("Cannot configure the syscall boundary")
        if seccomp.seccomp_load(context):
            raise RuntimeError("Cannot activate the syscall boundary")
    finally:
        seccomp.seccomp_release(context)


def export_artifacts():
    files, size = {}, 0
    for directory, folders, names in os.walk("/work", followlinks=False):
        for name in folders:
            if (Path(directory)/name).is_symlink():
                raise ValueError("Symlink artifacts are forbidden")
        for name in names:
            path = Path(directory)/name
            if path.is_symlink() or not path.is_file():
                raise ValueError("Only regular text artifacts are supported")
            if path.stat().st_size > MAX_FILE_BYTES:
                raise ValueError("Artifact exceeds the file limit")
            raw = path.read_bytes()
            size += len(raw)
            if size > MAX_WORKSPACE_BYTES:
                raise ValueError("Artifact bundle exceeds workspace limits")
            files[path.relative_to("/work").as_posix()] = raw.decode("utf8")
    return files


def _scene_output_target(name):
    if (not isinstance(name, str) or not name.lower().endswith('.blend')
            or PurePosixPath(name).is_absolute() or '\\' in name or ':' in name
            or any(part in {'', '.', '..'} for part in name.split('/'))):
        raise ValueError('scene_output must be a new relative /data .blend path.')
    root = Path('/data').resolve()
    target = root / name
    if not target.resolve().is_relative_to(root):
        raise ValueError('scene_output escapes /data.')
    return target


def _scene_file_identity(target):
    """Identify one regular file, refusing links to any other saved artifact."""
    info = target.lstat()
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('scene_output must be an independent regular file, not a link.')
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


class SceneOutputObservation:
    """Observe this invocation's Blender saves; never attest untrusted code.

    The outside executor still independently reopens/hashes the final bytes.
    This observation only avoids treating the script's own fresh save as an
    older checkpoint, and avoids replacing another file created at that path.
    """
    def __init__(self, name):
        self.target = _scene_output_target(name)
        if self.target.exists() or self.target.is_symlink():
            raise FileExistsError('scene_output already exists before execution; choose a new revision path.')
        self.saved_identity = None
        self.handler = None

    def start(self):
        import bpy
        # Loading an input .blend clears ordinary handlers. Keep this fixed
        # observation alive across both scene_input and explicit script loads.
        def handler(*args):
            self.observe_save(*args)
        self.handler = bpy.app.handlers.persistent(handler)
        bpy.app.handlers.save_post.append(self.handler)

    def stop(self):
        import bpy
        if self.handler in bpy.app.handlers.save_post:
            bpy.app.handlers.save_post.remove(self.handler)

    def observe_save(self, *unused):
        import bpy
        try:
            if bpy.data.filepath and Path(bpy.data.filepath).resolve() == self.target.resolve():
                self.saved_identity = _scene_file_identity(self.target)
        except (OSError, ValueError):
            self.saved_identity = None


def save_scene_checkpoint(name, observation=None):
    """Save final state; never replace a file that predates this invocation.

    A successful script may already have saved the requested new path. Only a
    matching current-run Blender save observation permits refreshing that file,
    including edits made after its manual save. Separate readback is unchanged.
    """
    import bpy
    target = _scene_output_target(name)
    existing_identity = None
    if target.exists() or target.is_symlink():
        if (observation is None or observation.target != target or observation.saved_identity is None
                or _scene_file_identity(target) != observation.saved_identity):
            raise FileExistsError('scene_output exists without an unchanged save observed in this invocation; choose a new revision path.')
        existing_identity = observation.saved_identity
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name('.pandora-scene-' + uuid.uuid4().hex + '.blend')
    try:
        bpy.context.preferences.filepaths.save_version = 0
        saved = bpy.ops.wm.save_as_mainfile(filepath=str(temporary), check_existing=False, copy=True)
        if 'FINISHED' not in saved or not temporary.is_file() or temporary.stat().st_size < 12:
            raise RuntimeError('Blender did not save the final scene.')
        if existing_identity is None:
            # Same-directory atomic, exclusive publication of a new file.
            os.link(temporary, target)
        else:
            if _scene_file_identity(target) != existing_identity:
                raise FileExistsError('scene_output changed after this invocation saved it; refusing to replace it.')
            os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    blender = "bpy" in sys.modules
    scene_output = os.environ.get('PANDORA_SCENE_OUTPUT')
    scene_input = os.environ.get('PANDORA_SCENE_INPUT')
    scene_input_sha256 = os.environ.get('PANDORA_SCENE_INPUT_SHA256')
    args = sys.argv[sys.argv.index("--") + 1:] if blender else sys.argv[1:]
    path, export_fd = args[0], int(args[1])
    for item in Path("/input").iterdir():
        destination = Path("/work")/item.name
        if item.is_dir():
            shutil.copytree(item, destination)
        else:
            shutil.copyfile(item, destination)
    cad = Path('/skills/harley_cad.py').is_file()
    if cad:
        packages = f'/opt/mini-harley-cad/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
        # The isolated environment owns its compiled NumPy/OCCT dependencies.
        # System dist-packages can require different native library paths.
        sys.path.insert(0, packages)
        site.addsitedir(packages)
    documents = Path('/skills/harley_documents.py').is_file()
    if documents:
        # Keep the established CAD/system package precedence. Document helpers
        # add only their isolated dependencies; they retain this runner's
        # existing denial of exec/fork/network and cannot invoke LibreOffice.
        packages = f'/opt/pandora-documents/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages'
        sys.path.append(packages)
    if blender or cad or documents:
        sys.path.insert(0, "/skills")
    sys.path.insert(0, "/work")
    # Match normal `python folder/script.py` imports. Bytecode would be a
    # binary /work artifact and must not break a successful Blender export.
    sys.path.insert(0, str(Path(path).parent))
    sys.dont_write_bytecode = True
    # Saved scripts may expose normal CLI flags; none are interpreted by a shell.
    sys.argv = [path, *args[2:]]
    restrict_syscalls(blender=blender or cad)
    exit_code = 0
    scene_observation = None
    try:
        if scene_output:
            if not blender:
                raise ValueError('scene_output requires the Blender runtime.')
            import bpy
            scene_observation = SceneOutputObservation(scene_output)
            scene_observation.start()
        if scene_input:
            if not blender:
                raise ValueError('scene_input requires Blender.')
            load_scene_input(scene_input, scene_input_sha256)
        runpy.run_path(path, run_name="__main__")
    except SystemExit as exc:
        if exc.code is None:
            exit_code = 0
        elif isinstance(exc.code, int):
            exit_code = exc.code
        else:
            # Match Python's sys.exit(message), preserving actionable diagnostics
            # while still exporting the workspace through the normal path below.
            print(exc.code, file=sys.stderr)
            exit_code = 1
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        if scene_observation is not None:
            # Remove before our own temporary save: it is not a script-created
            # checkpoint and must not refresh the observed file identity.
            scene_observation.stop()
    if scene_output and exit_code == 0:
        try:
            if not blender:
                raise ValueError('scene_output requires the Blender runtime.')
            save_scene_checkpoint(scene_output, scene_observation)
        except BaseException:
            traceback.print_exc()
            exit_code = 1
    try:
        # Model code can tamper with this process: parent treats every byte as data.
        raw = json.dumps({"files": export_artifacts()}, ensure_ascii=False, separators=(",", ":")).encode()
        view = memoryview(raw)
        while view:
            count = os.write(export_fd, view)
            view = view[count:]
    except BaseException:
        traceback.print_exc()
        exit_code = 70
    finally:
        os.close(export_fd)
    return exit_code


def load_scene_input(name, expected_sha256):
    """Open the exact owner-adapter selected scene with embedded scripts off."""
    import bpy
    if (not isinstance(name, str) or not name.lower().endswith('.blend')
            or PurePosixPath(name).is_absolute() or '\\' in name or ':' in name
            or any(p in {'', '.', '..'} for p in name.split('/'))):
        raise ValueError('scene_input must be a relative /data .blend path.')
    root = Path('/data').resolve()
    target = root / name
    if target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError('scene_input escapes /data.')
    digest = hashlib.sha256()
    with target.open('rb') as stream:
        while chunk := stream.read(1024 * 1024): digest.update(chunk)
    if digest.hexdigest() != expected_sha256:
        raise ValueError('Scene changed since inspection; inspect the current revision before editing.')
    opened = bpy.ops.wm.open_mainfile(filepath=str(target), load_ui=False, use_scripts=False)
    if 'FINISHED' not in opened:
        raise RuntimeError('The requested input scene could not be opened.')


if __name__ == "__main__":
    raise SystemExit(main())
