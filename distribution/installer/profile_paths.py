"""Resolve installation/profile paths without importing or starting the app."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path


def _profile_module(app_root):
    root = Path(app_root).resolve(strict=True)
    path = root / 'pandora/agent_profiles.py'
    if not path.is_file() or path.is_symlink():
        raise ValueError('This installer requires the matching profile-aware application.')
    spec = importlib.util.spec_from_file_location('_pandora_install_profiles', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return root, module


def resolve_paths(app_root):
    root, module = _profile_module(app_root)
    data, shared, identifier = module.startup_paths(root)
    data, shared = module._unlinked(data), module._unlinked(shared)
    return {'app_root': str(root), 'data_root': str(data), 'shared_root': str(shared),
            'profile_id': identifier}


@contextmanager
def workspace_setup_scope(app_root):
    """Keep an offline profile exclusive and pin its child installer selection."""
    root, module = _profile_module(app_root)
    store = module.ProfileStore(root)
    profile = store.active()
    environment = dict(os.environ, PANDORA_AGENT_PROFILE=profile['id'],
                       PANDORA_STATION_HOME=str(store.home))
    with module.ProfileLease(profile['data_root']):
        yield environment


def verify_workspace_owner(app_root, paths, backend, instance):
    """Reject copied/cross-profile bindings before any guest runtime mutation."""
    root, module = _profile_module(app_root)
    store = module.ProfileStore(root)
    selected = store.get(paths['profile_id'])
    if module._unlinked(selected['data_root']) != module._unlinked(paths['data_root']):
        raise ValueError('Workspace setup profile location changed; no VM was modified.')
    for other in store.list_profiles():
        if other['id'] == paths['profile_id']:
            continue
        config_path = module._unlinked(Path(other['data_root']) / 'local_vm/config.json')
        if not config_path.is_file():
            continue
        config = module._read(config_path, {})
        if config.get('backend') == backend and config.get('distro') == instance:
            raise ValueError('This VM belongs to another agent profile; no VM was modified.')


def record_workspace_ready(app_root, paths, instance_id):
    """Materialize fresh default metadata; imported data waits for restoration."""
    root, module = _profile_module(app_root)
    store = module.ProfileStore(root)
    profile = store.get(paths['profile_id'])
    if module._unlinked(profile['data_root']) != module._unlinked(paths['data_root']):
        raise ValueError('Workspace setup profile location changed.')
    if profile.get('legacy') or profile.get('sandbox_state') == 'restore_pending':
        return
    value = {**profile, 'format': module.FORMAT, 'version': module.VERSION,
             'sandbox_state': 'ready', 'sandbox_instance': instance_id}
    value.pop('legacy', None); value.pop('data_root', None)
    module._write(Path(paths['data_root']).parent / 'profile.json', value)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--app-root', type=Path, required=True)
    print(json.dumps(resolve_paths(parser.parse_args().app_root)))
