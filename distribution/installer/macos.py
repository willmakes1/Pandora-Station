"""Native Mac setup/launch; software consent never authorizes model downloads.

This file uses the standard library so first-run diagnostics work before pip.
Agent data uses its selected profile. Existing installations retain user_data;
model/runtime caches can be shared without transferring private agent state.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parents[2]
SUPPORTED_PYTHON = {(3, 11), (3, 12)}
MIN_MACOS = (13, 0)


def run(args, *, capture=False, env=None):
    return subprocess.run([str(x) for x in args], cwd=ROOT, check=True,
                          text=True, capture_output=capture, env=env)


def host_error(system=None, version=None, machine=None, python_version=None,
               translated=False):
    system = platform.system() if system is None else system
    version = platform.mac_ver()[0] if version is None else version
    machine = platform.machine() if machine is None else machine
    python_version = sys.version_info[:2] if python_version is None else python_version
    if system != 'Darwin':
        return 'The Mac launcher requires macOS. On Windows use Pandora.cmd.'
    try:
        mac = tuple(int(part) for part in version.split('.')[:2])
    except ValueError:
        mac = ()
    if mac < MIN_MACOS:
        return 'Pandora Station requires macOS 13 Ventura or newer (Qt 6.10).'
    if machine not in {'arm64', 'x86_64'}:
        return f'Unsupported Mac architecture: {machine}.'
    if translated:
        return ('Use native Apple Silicon Python and Terminal, not Rosetta. '
                'Install arm64/universal2 Python 3.12; do not reuse an Intel .venv.')
    if tuple(python_version) not in SUPPORTED_PYTHON:
        return 'Install native Python 3.11 or 3.12; Python 3.12 is recommended.'
    return ''


def is_translated():
    try:
        return run(['/usr/sbin/sysctl', '-in', 'sysctl.proc_translated'],
                   capture=True).stdout.strip() == '1'
    except (OSError, subprocess.CalledProcessError):
        return False


def confirm(message, accepted=False):
    if accepted:
        return
    if not sys.stdin.isatty() or input(message + ' [y/N] ').strip().lower() not in {'y', 'yes'}:
        raise RuntimeError('Cancelled. Use --yes only after reviewing the requested software installation.')


def python_path():
    return ROOT / '.venv/bin/python'


def validate_environment():
    python = python_path()
    if not python.is_file():
        raise RuntimeError('Core environment missing. Run: bash Pandora.command setup')
    code = ('import json,platform,sys; print(json.dumps({'
            '"version":list(sys.version_info[:2]),"machine":platform.machine(),'
            '"prefix":sys.prefix,"base":sys.base_prefix}))')
    info = json.loads(run([python, '-c', code], capture=True).stdout)
    if tuple(info['version']) not in SUPPORTED_PYTHON or info['machine'] != platform.machine():
        raise RuntimeError('Existing .venv uses a different Python/architecture. Keep user_data; '
                           'rename .venv yourself, then run setup with native Python 3.12.')
    if Path(info['prefix']).resolve() != (ROOT / '.venv').resolve() or info['prefix'] == info['base']:
        raise RuntimeError('Refusing to install into an environment outside this checkout .venv.')
    return python


def setup(args):
    print('Install core desktop Python packages in .venv. No model weights, speech runtime or VM is downloaded here.')
    print('Source: PyPI; dependency list: requirements.txt. Existing settings and work are retained.')
    if platform.machine() == 'x86_64' and not shutil.which('clang'):
        raise RuntimeError('Intel Macs build quickjs-ng from source. Run xcode-select --install, then retry.')
    if platform.machine() == 'x86_64':
        try:
            run(['/usr/bin/xcode-select', '-p'], capture=True)
        except (OSError, subprocess.CalledProcessError) as exc:
            raise RuntimeError('Intel Macs need Apple Command Line Tools for quickjs-ng. '
                               'Run xcode-select --install, finish installation, then retry.') from exc
    confirm('Install these core packages?', args.yes)
    env_dir = ROOT / '.venv'
    if env_dir.exists() and not python_path().is_file():
        raise RuntimeError('Existing .venv is incomplete or from another OS. Rename it yourself and retry; '
                           'setup never deletes an existing environment or user_data.')
    if not env_dir.exists():
        venv.EnvBuilder(with_pip=True).create(env_dir)
    python = validate_environment()
    run([python, '-m', 'pip', '--isolated', 'install', '--upgrade', 'pip'])
    run([python, '-m', 'pip', '--isolated', 'install', '--prefer-binary', '-r', ROOT / 'requirements.txt'])
    # Imports exercise binary compatibility without starting models, a microphone or agent activity.
    run([python, '-c', 'from PyQt6 import QtCore, QtWebEngineWidgets; '
         'import kuzu, quickjs, numpy, sounddevice, soundfile; from pandora.app import Controller; '
         'print("Core imports passed.")'])
    run([python, ROOT / 'distribution/installer/initialize_install.py', '--app-root', ROOT,
         '--work-disk-gib', args.work_disk_gib])
    print('Core setup complete. Next: bash Pandora.command runtime; optionally bash Pandora.command workspace.')
    print('Launch: bash Pandora.command launch. Models → Setup asks for download approval and exact model sizes.')


def runtime(args):
    brew = shutil.which('brew')
    if not brew:
        raise RuntimeError('Install Homebrew from https://brew.sh, then run this command again. '
                           'Alternatively install llama.cpp yourself and put llama-server on PATH.')
    print('Install llama.cpp through Homebrew (Metal on Apple Silicon, CPU fallback on Intel). No models are downloaded.')
    confirm('Install llama.cpp and its software dependencies?', args.yes)
    run([brew, 'install', 'llama.cpp'])
    print('llama.cpp installed. Open Pandora, then Models → Setup to choose and approve model weights.')


def workspace(args):
    try:
        from profile_paths import workspace_setup_scope
    except ImportError:
        from distribution.installer.profile_paths import workspace_setup_scope
    python = validate_environment()
    entry = ROOT / 'distribution/installer/setup_workspace_macos.py'
    if not entry.is_file():
        raise RuntimeError('Workspace installer is missing. Extract the complete Mac/source package.')
    print(f'Create/repair a Lima Linux sandbox: {args.work_disk_gib} GiB artifact disk '
          'plus VM OS/software space. Existing disks are not resized; no models are downloaded.')
    components = []
    if args.project_editor or args.project_runtimes:
        components.append('--project-editor' if args.project_editor else '--project-runtimes')
        print('Includes optional Godot, Python, web, C++ and graphical preview tools.')
        if args.project_editor:
            print('Also installs the optional code-server editor inside the VM.')
    confirm('Install the sandbox with Python, Blender, OpenCV, document tools and any selected extras?', args.yes)
    with workspace_setup_scope(ROOT) as environment:
        run([python, entry, '--app-root', ROOT, '--work-disk-gib', args.work_disk_gib, '--yes', *components],
            env=environment)


def arc(args):
    python = validate_environment()
    print('Install the optional official ARC SDK and sample games inside the configured Linux workspace.')
    print('This downloads software/game assets, not models. Create the workspace first; online Competition still needs your API key.')
    confirm('Download the ARC environment and install its offline/competition workers?', args.yes)
    run([python, ROOT / 'scripts/setup_arc_environment.py'])
    run([python, ROOT / 'scripts/setup_arc_competition.py'])
    print('ARC environment installed. Read docs/guide/ARC-Benchmarks.md before comparing results.')


def creative(args):
    python = validate_environment()
    print('Install native image CPU/Metal software.' if args.action == 'images' else
          'Install CPU Whisper/Kokoro software, including the 12.806 MB English NLP support package.')
    print('Reasoning, image and speech inference weights remain separate, approved downloads in Models.')
    confirm('Install this optional software?', args.yes)
    run([python, ROOT / 'distribution/installer/setup_macos_creative.py', args.action,
         '--app-root', ROOT, '--yes'])


def doctor(args):
    print(json.dumps({'platform': platform.platform(), 'architecture': platform.machine(),
                      'python': platform.python_version(), 'app_root': str(ROOT),
                      'llama_server': shutil.which('llama-server'),
                      'ollama': shutil.which('ollama'), 'limactl': shutil.which('limactl'),
                      'models_downloaded_by_doctor': False}, indent=2))
    python = validate_environment()
    run([python, '-c', 'from PyQt6 import QtCore, QtWebEngineWidgets; '
         'import kuzu, quickjs, sounddevice; from pandora.app import Controller; '
         'print("Core imports passed; models and sandbox execution were not tested.")'])
    if not shutil.which('llama-server') and not shutil.which('ollama'):
        print('Reasoning runtime missing: run bash Pandora.command runtime, or install/start Ollama separately.')
    print('For a visible UI check, run: bash Pandora.command launch')


def launch(args):
    python = validate_environment()
    os.chdir(ROOT)
    os.execv(str(python), [str(python), str(ROOT / 'main.py')])


def profiles(args):
    python = validate_environment()
    os.chdir(ROOT)
    os.execv(str(python), [str(python), '-m', 'pandora.agent_profiles_ui'])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description='Pandora Station for macOS; setup never downloads model weights.')
    parser.add_argument('action', nargs='?', default='menu',
                        choices=('menu', 'setup', 'launch', 'profiles', 'doctor', 'runtime', 'workspace', 'arc', 'images', 'speech'))
    parser.add_argument('--yes', action='store_true', help='Approve only the selected software installation.')
    parser.add_argument('--work-disk-gib', type=int, default=32,
                        help='Fresh VM artifact disk capacity; does not resize existing disks (default:32).')
    extras = parser.add_mutually_exclusive_group()
    extras.add_argument('--project-runtimes', action='store_true',
                        help='With workspace, include Godot, Python, web, C++ and preview tools.')
    extras.add_argument('--project-editor', action='store_true',
                        help='With workspace, include coding runtimes and the optional code-server editor.')
    args = parser.parse_args(argv)
    if args.action != 'workspace' and (args.project_runtimes or args.project_editor):
        parser.error('Choose workspace to install optional coding tools.')
    if not 1 <= args.work_disk_gib <= 372:
        parser.error('--work-disk-gib must be between 1 and 372 (separate 400GB app storage cap).')
    return args


def main(argv=None):
    args = parse_args(argv)
    problem = host_error(translated=is_translated() if platform.system() == 'Darwin' else False)
    if problem:
        print(problem, file=sys.stderr)
        return 1
    if hasattr(os, 'geteuid') and os.geteuid() == 0:
        print('Run Pandora Station as your regular user, not with sudo.', file=sys.stderr)
        return 1
    if args.action == 'menu':
        print('Pandora Station\n1  Open\n2  Set up desktop\n3  Set up llama.cpp runtime\n'
              '4  Set up Linux workspace\n5  Diagnose setup\n6  Set up optional ARC environment\n'
              '7  Set up image generation\n8  Set up CPU speech\n9  Manage agents\n0  Exit')
        if not sys.stdin.isatty():
            print('Choose an explicit action: setup, runtime, workspace, arc, images, speech, profiles, doctor or launch.', file=sys.stderr)
            return 1
        action = input('Choose: ').strip()
        if action == '0':
            return 0
        args.action = {'1':'launch', '2':'setup', '3':'runtime', '4':'workspace', '5':'doctor', '6':'arc',
                       '7':'images', '8':'speech', '9':'profiles'}.get(action, '')
        if not args.action:
            print('Choose one of the listed numbers.', file=sys.stderr)
            return 1
    try:
        {'setup':setup, 'launch':launch, 'profiles':profiles, 'doctor':doctor, 'runtime':runtime, 'workspace':workspace, 'arc':arc,
         'images':creative, 'speech':creative}[args.action](args)
    except (RuntimeError, OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f'Pandora Station: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
