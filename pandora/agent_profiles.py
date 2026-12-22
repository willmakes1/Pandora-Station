"""Operator-owned profiles selected before application modules are imported.

Existing data is never moved. Selection applies only to the next process launch.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import uuid

FORMAT = 'pandora-agent-profile'
VERSION = 1
IMPORT_ACTIVITY_HOLD = 'Imported agent: review connections and resume work when ready.'
_ID = re.compile(r'(?:legacy|default|[a-f0-9]{32})\Z')


def activity_hold_label(hold, *, detailed=False):
    """Operator-facing pause reason; never classify every pause as a trial."""
    if hold == 'visual_trials':
        return 'Projects paused for trials' + (' · use Resume projects in Trials' if detailed else '')
    if hold == IMPORT_ACTIVITY_HOLD:
        return 'Imported agent paused · review in Settings → Activity'
    return 'Projects paused by operator'


def application_root():
    return Path(__file__).resolve().parents[1]


def station_home():
    override = os.environ.get('PANDORA_STATION_HOME')
    if override:
        return Path(override).expanduser().absolute()
    if sys.platform == 'win32':
        base = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData/Local'))
    elif sys.platform == 'darwin':
        base = Path.home() / 'Library/Application Support'
    else:
        base = Path(os.environ.get('XDG_DATA_HOME', Path.home() / '.local/share'))
    return base / 'PandoraStation'


def _unlinked(path):
    path = Path(path).absolute()
    for part in (path, *path.parents):
        if part.is_symlink() or getattr(part, 'is_junction', lambda: False)():
            raise ValueError('Agent profile paths cannot contain links or junctions.')
    return path


def _read(path, default):
    path = _unlinked(path)
    if not path.exists():
        return default
    if path.stat().st_size > 1024 * 1024:
        raise ValueError('Profile metadata is unexpectedly large.')
    return json.loads(path.read_text(encoding='utf8'))


def _write(path, value):
    path = _unlinked(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        with temporary.open('x', encoding='utf8') as output:
            json.dump(value, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _name(value):
    if not isinstance(value, str) or not value.strip() or len(value) > 100 or any(ord(c) < 32 for c in value):
        raise ValueError('Choose a profile name of 1–100 printable characters.')
    return value.strip()


class ProfileLease:
    """Process-held lock covering all profile writers, not only the graph."""
    def __init__(self, data_root):
        root = _unlinked(data_root)
        root.mkdir(parents=True, exist_ok=True)
        path = _unlinked(root / '.profile.lock')
        stream = path.open('a+b')
        try:
            if stream.seek(0, os.SEEK_END) == 0:
                stream.write(b'\0'); stream.flush()
            stream.seek(0)
            if os.name == 'nt':
                import msvcrt
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            stream.close()
            raise RuntimeError('This agent profile is in use. Close its application before backup or restore.') from exc
        self.stream = stream

    def close(self):
        if self.stream is not None:
            self.stream.close()
            self.stream = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ProfileStore:
    def __init__(self, app_root=None, home=None):
        self.app_root = _unlinked(app_root or application_root())
        self.home = _unlinked(home or station_home())
        install_path = str(self.app_root.resolve())
        # Only Windows guarantees case-insensitive application paths. Distinct
        # Unix installations must not share their next-launch selection file.
        installation = hashlib.sha256((install_path.casefold() if os.name == 'nt' else install_path).encode()).hexdigest()[:20]
        self.selection_path = self.home / 'installations' / (installation + '.json')

    def selected_id(self):
        value = _read(self.selection_path, {})
        identifier = os.environ.get('PANDORA_AGENT_PROFILE') or value.get('profile_id')
        if identifier is None:
            identifier = 'legacy' if (self.app_root / 'user_data').exists() else 'default'
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            raise ValueError('Invalid agent profile selection; no other profile was opened.')
        return identifier

    def get(self, identifier):
        if not isinstance(identifier, str) or not _ID.fullmatch(identifier):
            raise ValueError('Invalid agent profile ID.')
        if identifier == 'legacy':
            return {'id': identifier, 'name': 'My agent (existing installation)',
                    'data_root': str(_unlinked(self.app_root / 'user_data')), 'legacy': True,
                    'sandbox_state': 'existing'}
        folder = _unlinked(self.home / 'profiles' / identifier)
        meta = _read(folder / 'profile.json', None)
        if meta is None and identifier == 'default':
            return {'id': identifier, 'name': 'Default agent', 'data_root': str(folder / 'data'),
                    'legacy': False, 'sandbox_state': 'not_configured'}
        if not isinstance(meta, dict) or meta.get('format') != FORMAT or meta.get('version') != VERSION or meta.get('id') != identifier:
            raise ValueError('Agent metadata is missing or incompatible; no fallback was used.')
        return {**meta, 'name': _name(meta.get('name')), 'data_root': str(folder / 'data'), 'legacy': False}

    def active(self):
        return self.get(self.selected_id())

    def list_profiles(self):
        rows = []
        if (self.app_root / 'user_data').exists():
            rows.append(self.get('legacy'))
        rows.append(self.get('default'))
        directory = _unlinked(self.home / 'profiles')
        if directory.exists():
            for folder in sorted(directory.iterdir()):
                if folder.name not in {'default', 'legacy'} and _ID.fullmatch(folder.name):
                    rows.append(self.get(folder.name))
        return rows

    def create(self, name):
        name = _name(name)
        identifier = uuid.uuid4().hex
        folder = _unlinked(self.home / 'profiles' / identifier)
        folder.mkdir(parents=True, exist_ok=False)
        (folder / 'data').mkdir()
        _write(folder / 'profile.json', {'format': FORMAT, 'version': VERSION, 'id': identifier,
                                       'name': name, 'sandbox_state': 'not_configured'})
        return self.get(identifier)

    def rename(self, identifier, name):
        current = self.get(identifier)
        if current['legacy']:
            raise ValueError('The existing installation label is fixed; its persona name remains editable.')
        _write(self.home / 'profiles' / identifier / 'profile.json',
               {**current, 'format': FORMAT, 'version': VERSION, 'name': _name(name)})
        return self.get(identifier)

    def select_next(self, identifier):
        profile = self.get(identifier)
        if profile.get('sandbox_state') in {'restore_pending', 'setup_incomplete'}:
            raise ValueError('Finish sandbox setup before selecting this profile.')
        _write(self.selection_path, {'version': VERSION, 'profile_id': identifier})
        return profile

    def restore_review_state(self, identifier, hold=''):
        """Read operator review readiness without starting a VM or opening memory."""
        profile = self.get(identifier)
        # Fresh sandbox setup also records a general review flag. Do not label
        # that clean profile as imported unless it has an actual import marker.
        imported = (hold == IMPORT_ACTIVITY_HOLD or profile.get('imported_application_version') is not None
                    or (not profile.get('legacy') and _unlinked(self.home / 'profiles' / identifier / 'restore_manifest.json').is_file()))
        required = not profile.get('legacy') and bool((profile.get('restore_review_required') and imported) or hold == IMPORT_ACTIVITY_HOLD)
        state = {'required': required, 'can_resume': False, 'message': '',
                 'imported': bool(imported), 'sandbox_state': profile.get('sandbox_state', 'not_configured'),
                 'sandbox_verified': False}
        if not required:
            return state
        if hold not in ('', IMPORT_ACTIVITY_HOLD):
            state['message'] = 'Another activity owns the project pause. Finish or release that pause before reviewing this import.'
            return state
        sandbox = profile.get('sandbox_state', 'not_configured')
        if sandbox in {'restore_pending', 'setup_incomplete'}:
            state['message'] = 'Sandbox restore is pending. Close Pandora and use its launcher → Manage agents → Set up sandbox first.'
            return state
        if sandbox == 'ready':
            try:
                from .profile_workspace import _owned_config
                config, _ = _owned_config(self, identifier)
                if config.get('executor_available') is not True:
                    raise ValueError('Sandbox execution is not enabled after restore.')
                state['sandbox_verified'] = True
            except (OSError, ValueError, TypeError, AttributeError) as exc:
                state['message'] = 'Sandbox needs attention before resuming: ' + str(exc)
                return state
        elif sandbox != 'not_configured':
            state['message'] = 'Review this profile’s sandbox configuration before resuming.'
            return state
        state.update(can_resume=True, message=(
            'Review models and connections, then release the import pause. Current Activity and permission settings stay unchanged.'
            if sandbox == 'ready' else
            'This backup has no restored sandbox. Review models and connections before continuing; sandbox tools need separate setup.'))
        return state

    def complete_restore_review(self, identifier, hold=''):
        """Record explicit operator review only; caller owns the activity hold."""
        state = self.restore_review_state(identifier, hold)
        if not state['required'] or not state['can_resume']:
            raise ValueError(state['message'] or 'This profile has no import awaiting review.')
        path = self.home / 'profiles' / identifier / 'profile.json'
        metadata = _read(path, None)
        if not isinstance(metadata, dict):
            raise ValueError('Imported profile metadata is missing.')
        _write(path, metadata | {'restore_review_required': False})
        return self.get(identifier)

    def shared_data_root(self):
        old = self.app_root / 'user_data'
        return _unlinked(old if old.exists() else self.home / 'shared')


def startup_paths(app_root=None):
    store = ProfileStore(app_root)
    active = store.active()
    return Path(active['data_root']), store.shared_data_root(), active['id']
