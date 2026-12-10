"""Create recipient-owned defaults only; never copy the developer's state."""
import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--app-root', required=True, type=Path)
    parser.add_argument('--work-disk-gib', type=int, default=32)
    args = parser.parse_args()
    root = args.app_root.resolve()
    if not (root / 'pandora/config.py').is_file():
        raise ValueError('Not an installed Pandora application.')
    sys.path.insert(0, str(root))
    from pandora.config import DATA, load_settings, save_settings
    if DATA.resolve() != root / 'user_data':
        raise ValueError('Imported another installation; refusing to write settings.')
    path = DATA / 'settings.json'
    if path.exists():
        print('Existing user settings retained.')
        return
    settings = load_settings()
    settings.update(tts_model='kokoro', live_tts_model='kokoro', kokoro_voice='af_heart',
                    speech_models_enabled=False, reference_path='', reference_text='',
                    owner_email_enabled=False, trained_voice_id='', studio_use_adapter=False)
    settings['installation_setup'] = {'version':1, 'reviewed':False,
        'vm_disk_gib':args.work_disk_gib, 'workspace_quota_bytes':400_000_000_000}
    save_settings(settings)
    print('Fresh hardware-aware settings saved. No model downloads requested.')


if __name__ == '__main__':
    main()
